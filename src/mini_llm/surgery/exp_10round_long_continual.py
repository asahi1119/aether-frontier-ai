"""Long-Horizon 10-Round Zero-Replay Continual Endurance Test (Qwen/Qwen3-1.7B, 10 Rounds x 5 Facts = 50 Facts)

Stress-tests continual learning over DOUBLE the horizon (10 sequential rounds, ZERO replay):
  1. LoRA-r16-Seq                : Standard LoRA merged each round
  2. AdamW-Seq                   : Standard dense continual fine-tuning
  3. S2-AdaptiveOrthoSlot-7%-g08 : Unified Adaptive Spectral Gate + 7% disjoint slots per round
                                   (10 rounds x 7% = 70% total slot occupancy, 0.0% physical collision!)

Also persists the final ContinualOrthoSlotSession to disk (`session_10r.pt`) and exports a
compressed `.aether1b` cartridge so it can be inspected via `cartridge_cli session-status`!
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

from mini_llm.frontier.cartridge import (  # noqa: E402
    ContinualOrthoSlotSession,
    apply_s2_orthoslot_transform,
    update_orthonormal_basis,
)
from mini_llm.surgery.exp_4b_adaptive_gate_showdown import DISJOINT_GENERIC_ANCHORS  # noqa: E402
from mini_llm.surgery.exp_continual_s2_ternary import (  # noqa: E402
    ALL_FACTS_50,
    SYS_QA,
    apply_cum_delta,
    eval_facts_subset,
    reset_to_base,
    train_round_adamw,
    train_round_lora,
)
from mini_llm.surgery.exp_s2_orthoslot import (  # noqa: E402
    collect_train_round_activations,
    train_round_projected,
    update_nullspace_basis,
)
from paper_sign_magnitude_job import (  # noqa: E402
    CODING_SANITY_6,
    GENERAL_KNOWLEDGE_30,
    compute_base_ood_logprobs,
    extract_python_code,
    generate_batch_greedy,
    measure_ood_kl,
)
import ast, re, subprocess

ROUNDS_10 = [ALL_FACTS_50[i * 5 : (i + 1) * 5] for i in range(10)]
OUT_DIR = ROOT / "checkpoints" / "Continual-10R-Endurance"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "endurance_10r_report.json"

T0 = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:6.1f}s] {msg}", flush=True)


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


@torch.no_grad()
def eval_10r(model, tokenizer, base_kl_cache, rounds_seen: int, tag: str, run_coding: bool = False) -> dict[str, Any]:
    seen_facts = [f for r in ROUNDS_10[:rounds_seen] for f in r]
    outs = generate_batch_greedy(model, tokenizer, SYS_QA, [f["test_q"] for f in seen_facts], max_new_tokens=22, batch_size=10)
    flags = [bool(re.search(f["regex"], ans, flags=re.IGNORECASE)) for f, ans in zip(seen_facts, outs)]
    per_r = [sum(flags[i * 5 : (i + 1) * 5]) for i in range(rounds_seen)]
    total_hits = sum(flags)

    gk_outs = generate_batch_greedy(model, tokenizer, SYS_QA, [g["q"] for g in GENERAL_KNOWLEDGE_30], max_new_tokens=20, batch_size=10)
    gk_hits = sum(bool(re.search(g["regex"], ans, flags=re.IGNORECASE)) for g, ans in zip(GENERAL_KNOWLEDGE_30, gk_outs))
    kl = measure_ood_kl(model, base_kl_cache)["mean_kl_nats"]

    code_pass = None
    if run_coding:
        sys_code = "Write clean, correct Python 3 code inside a ```python``` block. Output only the code."
        c_outs = generate_batch_greedy(model, tokenizer, sys_code, [c["prompt"] for c in CODING_SANITY_6], max_new_tokens=200, batch_size=6)
        code_pass = 0
        for c, raw in zip(CODING_SANITY_6, c_outs):
            code = extract_python_code(raw)
            try:
                ast.parse(code)
            except SyntaxError:
                continue
            try:
                p = subprocess.run([sys.executable, "-c", code + "\n" + c["tests"]], capture_output=True, timeout=2.0)
                if p.returncode == 0:
                    code_pass += 1
            except Exception:
                pass

    log(
        f"  [{tag:28s}] Seen={total_hits:2d}/{rounds_seen*5:2d} perR={per_r} | "
        f"GK={gk_hits:2d}/30 | OOD_KL={kl:.5f}" + (f" | Code={code_pass}/6" if run_coding else "")
    )
    return {
        "round": rounds_seen,
        "total_seen_hits": total_hits,
        "total_seen_possible": rounds_seen * 5,
        "per_round_hits": per_r,
        "gk_hits": gk_hits,
        "ood_kl_mean": kl,
        "coding_passed": code_pass,
    }


def main() -> None:
    model_id = "Qwen/Qwen3-1.7B"
    log("=" * 72)
    log(f"10-ROUND ZERO-REPLAY ENDURANCE TEST (10R x 5 FACTS = 50 FACTS): {model_id}")
    log("=" * 72)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="cuda", use_kernels=False)
    model.eval()

    n_layers = len(model.model.layers)
    layer_ids = list(range(n_layers - 6, n_layers))
    mods = [(f"layers.{li}.mlp.down_proj", model.model.layers[li].mlp.down_proj) for li in layer_ids]
    base_snap = {name: m.weight.detach().cpu().clone() for name, m in mods}
    base_kl_cache = compute_base_ood_logprobs(model, tokenizer)
    ood_bases = collect_anchors(model, tokenizer, mods, rank=48)

    report: dict[str, Any] = {"model_id": model_id, "rounds": 10, "arms": {}}

    for arm in ["LoRA-r16-Seq", "AdamW-Seq", "S2-AdaptiveOrthoSlot-7%-g08"]:
        log("\n" + "-" * 72)
        log(f"ARM: {arm}")
        log("-" * 72)
        reset_to_base(mods, base_snap)
        cum_delta = {name: torch.zeros_like(t, dtype=torch.float32) for name, t in base_snap.items()}
        sess = ContinualOrthoSlotSession.from_layers(
            mods,
            drop_top_svd=2,
            keep_frac=0.07,
            iso_gain=0.80,
            rank_per_round=28,
            max_basis_rank=280,
            adaptive_spectral_gate=True,
            gate_tau_low=0.16,
            gate_tau_high=0.28,
            gate_max_alpha=1.0,
        )
        sess.ood_anchor_bases = ood_bases
        hist = []

        for r_idx, r_facts in enumerate(ROUNDS_10):
            r_num = r_idx + 1
            apply_cum_delta(mods, base_snap, cum_delta)

            if arm == "LoRA-r16-Seq":
                step_d, _ = train_round_lora(model, tokenizer, layer_ids, r_facts, rank=16, seed=100 + r_idx)
            elif arm == "AdamW-Seq":
                step_d, _ = train_round_adamw(model, tokenizer, mods, r_facts)
            else:
                raw_d, _ = train_round_projected(
                    model, tokenizer, mods, r_facts, frozen_masks=sess.frozen_masks, null_bases=sess.null_bases
                )
                step_d, info = sess.commit_round_delta(raw_d, round_label=f"R{r_num}")

            for k in cum_delta:
                cum_delta[k] = cum_delta[k] + step_d[k]
            apply_cum_delta(mods, base_snap, cum_delta)

            if arm.startswith("S2-"):
                acts = collect_train_round_activations(model, tokenizer, mods, r_facts)
                for k, a in acts.items():
                    sess.null_bases[k] = update_orthonormal_basis(
                        sess.null_bases[k], a, rank_per_round=28, max_rank=280
                    )

            # Evaluate at checkpoints R1, R3, R5, R7, R10 to keep runtime super crisp!
            if r_num in (1, 3, 5, 7, 10):
                ev = eval_10r(model, tokenizer, base_kl_cache, rounds_seen=r_num, tag=f"{arm}@R{r_num}", run_coding=(r_num == 10))
                if arm.startswith("S2-"):
                    ev["slot_occupancy"] = info["cum_slot_occupancy"]
                    ev["gate_alpha"] = info["mean_gate_alpha"]
                hist.append(ev)

        if arm.startswith("S2-"):
            sess.save_state(OUT_DIR / "session_10r.pt")
            sess.export_cartridge(
                OUT_DIR / "continual_10r.aether1b",
                cartridge_id="continual_10r_qwen3_17b",
                title="10-Round Continual S2-AdaptiveOrthoSlot (50 Facts)",
                model_id=model_id,
            )
            log(f"  Saved persistent session -> {OUT_DIR / 'session_10r.pt'}")

        report["arms"][arm] = hist
        OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    log("\n" + "=" * 72)
    log("FINAL SUMMARY AT ROUND 10 (50 FACTS OVER 10 ZERO-REPLAY ROUNDS)")
    log("=" * 72)
    for arm, hist in report["arms"].items():
        r10 = hist[-1]
        early = sum(r10["per_round_hits"][:5])
        late = sum(r10["per_round_hits"][5:])
        log(
            f"  {arm:28s} | Total={r10['total_seen_hits']:2d}/50 (R1-5:{early:2d}/25, R6-10:{late:2d}/25) | "
            f"GK={r10['gk_hits']:2d}/30 | OOD_KL={r10['ood_kl_mean']:.5f} | Code={r10['coding_passed']}/6"
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
