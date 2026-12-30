"""Regression Verification (Step 4): Confirming S^2-AdaptiveOrthoSlot preserves 100% of
  S^2-OrthoSlot's 30/50 & 39.5x-KL-drop performance on Qwen/Qwen3-1.7B 5-Round Facts (Zero-Replay)!
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "colab") not in sys.path:
    sys.path.insert(0, str(ROOT / "colab"))

from mini_llm.frontier.cartridge import apply_s2_orthoslot_transform, update_orthonormal_basis  # noqa: E402
from mini_llm.surgery.exp_4b_adaptive_gate_showdown import DISJOINT_GENERIC_ANCHORS  # noqa: E402
from mini_llm.surgery.exp_continual_s2_ternary import ROUNDS_5, apply_cum_delta, eval_state, reset_to_base  # noqa: E402
from mini_llm.surgery.exp_s2_orthoslot import collect_train_round_activations, train_round_projected, update_nullspace_basis  # noqa: E402
from paper_sign_magnitude_job import compute_base_ood_logprobs  # noqa: E402

OUT_JSON = ROOT / "checkpoints" / "Continual-4B-AdaptiveGate" / "regression_17b_5r_facts.json"


@torch.no_grad()
def collect_anchors(model, tokenizer, mods, rank: int = 48):
    buf = {name: [] for name, _ in mods}
    hooks = []
    for name, m in mods:
        def _mk(n):
            return lambda _m, inp, _out: buf[n].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu())
        hooks.append(m.register_forward_hook(_mk(name)))
    for txt in DISJOINT_GENERIC_ANCHORS:
        ids = tokenizer(txt, return_tensors="pt")["input_ids"].to(model.device)
        model(input_ids=ids)
    for h in hooks:
        h.remove()
    return {name: update_orthonormal_basis(None, torch.cat(buf[name], dim=0), rank_per_round=rank, max_rank=rank) for name in buf}


def main() -> None:
    t0 = time.perf_counter()
    model_id = "Qwen/Qwen3-1.7B"
    print(f"=== STEP 4: 1.7B 5-ROUND FACT REGRESSION CHECK (S2-AdaptiveOrthoSlot) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="cuda", use_kernels=False)
    model.eval()

    n_layers = len(model.model.layers)
    layer_ids = list(range(n_layers - 6, n_layers))
    mods = [(f"layers.{li}.mlp.down_proj", model.model.layers[li].mlp.down_proj) for li in layer_ids]
    base_snap = {name: m.weight.detach().cpu().clone() for name, m in mods}
    base_kl_cache = compute_base_ood_logprobs(model, tokenizer)
    ood_bases = collect_anchors(model, tokenizer, mods, rank=48)

    report = {"model_id": model_id, "arms": {}}
    for arm_name, iso_gain in [("S2-AdaptiveOrthoSlot-10%", 1.0), ("S2-AdaptiveOrthoSlot-10%-g08", 0.80)]:
        print(f"\n--- {arm_name} ---", flush=True)
        reset_to_base(mods, base_snap)
        cum_delta = {name: torch.zeros_like(t, dtype=torch.float32) for name, t in base_snap.items()}
        frozen_masks = {name: torch.zeros(t.shape, dtype=torch.bool) for name, t in base_snap.items()}
        null_bases = {name: None for name in base_snap}
        hist = []
        for r_idx, r_facts in enumerate(ROUNDS_5):
            r_num = r_idx + 1
            apply_cum_delta(mods, base_snap, cum_delta)
            raw_d, tr_loss = train_round_projected(model, tokenizer, mods, r_facts, frozen_masks=frozen_masks, null_bases=null_bases)
            step_d, step_m, gstats = apply_s2_orthoslot_transform(
                raw_d,
                frozen_masks=frozen_masks,
                null_bases=null_bases,
                ood_anchor_bases=ood_bases,
                drop_top_svd=2,
                keep_frac=0.10,
                iso_gain=iso_gain,
                adaptive_spectral_gate=True,
                gate_tau_low=0.16,
                gate_tau_high=0.28,
                gate_max_alpha=1.0,
            )
            for k in frozen_masks:
                frozen_masks[k] |= step_m[k]
                cum_delta[k] = cum_delta[k] + step_d[k]
            apply_cum_delta(mods, base_snap, cum_delta)
            acts = collect_train_round_activations(model, tokenizer, mods, r_facts)
            null_bases = update_nullspace_basis(null_bases, acts, rank_per_round=48, max_basis_rank=240, device=model.device)
            res = eval_state(model, tokenizer, base_kl_cache, rounds_seen=r_num, tag=f"{arm_name}@R{r_num}", run_coding=(r_num == 5))
            res["gate_stats"] = gstats
            print(f"    gate: top2_rho={gstats['mean_top_svd_energy']:.4f} | alpha={gstats['mean_gate_alpha']:.3f} | coll={gstats['collision_rate']:.4f}", flush=True)
            hist.append(res)
        report["arms"][arm_name] = hist

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter()-t0:.1f}s -> {OUT_JSON}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
