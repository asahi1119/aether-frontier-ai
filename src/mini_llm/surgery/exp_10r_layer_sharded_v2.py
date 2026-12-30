"""Phase 1 Breakthrough: Layer-Sharded S^2-AdaptiveOrthoSlot v2 (10-Round Zero-Replay Endurance)

Goal: Push 10-round continual memory from 34/50 (v1: 6 fixed layers, 70% slot occupancy) to 40+/50
      while keeping OOD KL ultra-low and General Knowledge / Coding intact!

Idea:
  Interleaved Layer Sharding across middle-to-late MLP down_proj layers:
    - Shard-2 (12 layers [16..27], 2 interleaved shards of 6 layers each -> 5 updates/layer over 10R!)
    - Shard-3 (15 layers [13..27], 3 interleaved shards of 5 layers each -> 3-4 updates/layer over 10R!)
  Each layer receives far fewer sequential writes, slashing both slot occupancy AND residual drift!
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "colab") not in sys.path:
    sys.path.insert(0, str(ROOT / "colab"))

from mini_llm.frontier.cartridge import ContinualOrthoSlotSession, update_orthonormal_basis  # noqa: E402
from mini_llm.surgery.exp_10round_long_continual import ROUNDS_10, collect_anchors, eval_10r  # noqa: E402
from mini_llm.surgery.exp_continual_s2_ternary import apply_cum_delta, reset_to_base  # noqa: E402
from mini_llm.surgery.exp_s2_orthoslot import collect_train_round_activations, train_round_projected  # noqa: E402
from paper_sign_magnitude_job import compute_base_ood_logprobs  # noqa: E402

OUT_DIR = ROOT / "checkpoints" / "Continual-10R-LayerSharded-v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "layer_sharded_v2_report.json"

T0 = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:6.1f}s] {msg}", flush=True)


def run_sharded_arm(
    arm_name: str,
    model,
    tokenizer,
    base_kl_cache,
    *,
    n_total_layers: int,
    shard_groups: int,
    keep_frac: float = 0.08,
    iso_gain: float = 0.85,
) -> list[dict[str, Any]]:
    log("\n" + "-" * 72)
    log(f"ARM: {arm_name} (layers={n_total_layers}, shard_groups={shard_groups}, keep={keep_frac}, gain={iso_gain})")
    log("-" * 72)

    total_l = len(model.model.layers)
    layer_ids = list(range(total_l - n_total_layers, total_l))
    all_mods = [(f"layers.{li}.mlp.down_proj", model.model.layers[li].mlp.down_proj) for li in layer_ids]
    mod_map = dict(all_mods)
    base_snap = {name: m.weight.detach().cpu().clone() for name, m in all_mods}
    ood_bases = collect_anchors(model, tokenizer, all_mods, rank=48)

    sess = ContinualOrthoSlotSession.from_layers(
        all_mods,
        drop_top_svd=2,
        keep_frac=keep_frac,
        iso_gain=iso_gain,
        rank_per_round=32,
        max_basis_rank=256,
        adaptive_spectral_gate=True,
        gate_tau_low=0.16,
        gate_tau_high=0.28,
        gate_max_alpha=1.0,
        layer_shard_groups=shard_groups,
    )
    sess.ood_anchor_bases = ood_bases
    cum_delta = {name: torch.zeros_like(t, dtype=torch.float32) for name, t in base_snap.items()}
    hist: list[dict[str, Any]] = []

    for r_idx, r_facts in enumerate(ROUNDS_10):
        r_num = r_idx + 1
        apply_cum_delta(all_mods, base_snap, cum_delta)

        # Pick ONLY this round's active layer shard!
        active_names = sess.active_layer_names_for_next_round()
        active_mods = [(n, mod_map[n]) for n in active_names]
        active_frozen = {n: sess.frozen_masks[n] for n in active_names}
        active_null = {n: sess.null_bases[n] for n in active_names}

        raw_d, _ = train_round_projected(
            model, tokenizer, active_mods, r_facts, frozen_masks=active_frozen, null_bases=active_null
        )
        step_d, info = sess.commit_round_delta(raw_d, round_label=f"R{r_num}")
        for n in active_names:
            cum_delta[n] = cum_delta[n] + step_d[n]

        apply_cum_delta(all_mods, base_snap, cum_delta)
        acts = collect_train_round_activations(model, tokenizer, active_mods, r_facts)
        for n, a in acts.items():
            sess.null_bases[n] = update_orthonormal_basis(sess.null_bases[n], a, rank_per_round=32, max_rank=256)

        if r_num in (1, 3, 5, 7, 10):
            ev = eval_10r(model, tokenizer, base_kl_cache, rounds_seen=r_num, tag=f"{arm_name}@R{r_num}", run_coding=(r_num == 10))
            ev["cum_slot_occupancy"] = info["cum_slot_occupancy"]
            ev["active_layers"] = active_names
            hist.append(ev)

    sess.save_state(OUT_DIR / f"{arm_name}_session.pt")
    reset_to_base(all_mods, base_snap)
    return hist


def main() -> None:
    model_id = "Qwen/Qwen3-1.7B"
    log("=" * 72)
    log(f"PHASE 1: LAYER-SHARDED S^2-ADAPTIVE-ORTHOSLOT v2 (10 ROUNDS x 5 FACTS): {model_id}")
    log("=" * 72)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="cuda", use_kernels=False)
    model.eval()
    base_kl_cache = compute_base_ood_logprobs(model, tokenizer)

    configs = [
        ("v2_Shard2_12L", dict(n_total_layers=12, shard_groups=2, keep_frac=0.08, iso_gain=0.85)),
        ("v2_Shard3_15L", dict(n_total_layers=15, shard_groups=3, keep_frac=0.09, iso_gain=0.85)),
    ]

    report: dict[str, Any] = {"model_id": model_id, "arms": {}}
    for name, kw in configs:
        report["arms"][name] = run_sharded_arm(name, model, tokenizer, base_kl_cache, **kw)
        OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    log("\n" + "=" * 72)
    log("PHASE 1 FINAL SUMMARY AT ROUND 10 (vs v1 34/50, AdamW 20/50, LoRA 4/50)")
    log("=" * 72)
    for name, hist in report["arms"].items():
        r10 = hist[-1]
        early = sum(r10["per_round_hits"][:5])
        late = sum(r10["per_round_hits"][5:])
        log(
            f"  {name:18s} | Total={r10['total_seen_hits']:2d}/50 (R1-5:{early:2d}/25, R6-10:{late:2d}/25) | "
            f"GK={r10['gk_hits']:2d}/30 | OOD_KL={r10['ood_kl_mean']:.5f} | Code={r10['coding_passed']}/6 | occ={r10['cum_slot_occupancy']:.3f}"
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
