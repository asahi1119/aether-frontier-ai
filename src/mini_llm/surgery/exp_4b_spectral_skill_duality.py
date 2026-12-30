"""Laser Ablation (Experiment 4-B): Proving the Dual Spectral-Coordinate Law on Qwen3.5-4B!
  Hypothesis:
    - Factual Memory (R4: distinct facts) lives in HIGH-RANK SPARSE COORDINATES
      -> Top-2 SVD = 0/10; drop_top_svd=2 preserves facts & slashes OOD KL.
    - Protocol/Format Skills (R2: strict AETHER-IR JSON schema across all inputs) live in
      LOW-RANK TOP SINGULAR MODES (Top-2 SVD)!
      -> drop_top_svd=2 destroys the format skill (0/10), while drop_top_svd=0 (or Top-2 SVD)
         preserves BOTH the skill AND low OOD KL!
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "colab") not in sys.path:
    sys.path.insert(0, str(ROOT / "colab"))

from mini_llm.surgery.exp_4b_continual_skills import (  # noqa: E402
    ROUNDS_4,
    SYS_SKILL,
    apply_cum_delta,
    compute_base_ood_cache,
    reset_to_base,
    train_round_adamw,
)
from paper_sign_magnitude_job import (  # noqa: E402
    GENERAL_KNOWLEDGE_30,
    generate_batch_greedy,
    measure_ood_kl,
)
import re

OUT_JSON = ROOT / "checkpoints" / "Continual-4B-Skills" / "duality_ablation_4b.json"


def transform_variant(
    raw_delta: dict[str, torch.Tensor],
    mode: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    out = {}
    for name, d_cpu in raw_delta.items():
        d0 = d_cpu.to(device=device, dtype=torch.float32)
        orig_norm = d0.norm().clamp(min=1e-12)
        U, S, V = torch.svd_lowrank(d0, q=6, niter=3)
        top2 = (U[:, :2] * S[:2]) @ V[:, :2].T

        if mode == "full_fp32":
            t = d0
        elif mode == "top2_svd_only":
            t = top2 * (orig_norm / top2.norm().clamp(min=1e-12))
        elif mode == "despike_only":
            d = d0 - top2
            t = d * (orig_norm / d.norm().clamp(min=1e-12))
        elif mode == "s2_drop2_15pct":
            d = d0 - top2
            k = max(1, int(0.15 * d.numel()))
            th = torch.topk(d.abs().flatten(), k, sorted=False).values.min().clamp(min=1e-12)
            m = (d.abs() >= th).float()
            rms = ((d.pow(2) * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1.0)).sqrt()
            t = torch.where(d >= 0, 1.0, -1.0) * m * rms
            t = t * (orig_norm / t.norm().clamp(min=1e-12))
        elif mode == "s2_keep_svd_15pct":
            d = d0
            k = max(1, int(0.15 * d.numel()))
            th = torch.topk(d.abs().flatten(), k, sorted=False).values.min().clamp(min=1e-12)
            m = (d.abs() >= th).float()
            rms = ((d.pow(2) * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1.0)).sqrt()
            t = torch.where(d >= 0, 1.0, -1.0) * m * rms
            t = t * (orig_norm / t.norm().clamp(min=1e-12))
        elif mode == "s2_hybrid_top2_plus_sparse":
            # Keep soft top-2 spectral mode (scaled) + sparse ternary coordinates!
            d = d0 - top2
            k = max(1, int(0.15 * d.numel()))
            th = torch.topk(d.abs().flatten(), k, sorted=False).values.min().clamp(min=1e-12)
            m = (d.abs() >= th).float()
            rms = ((d.pow(2) * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1.0)).sqrt()
            t = top2 + torch.where(d >= 0, 1.0, -1.0) * m * rms
            t = t * (orig_norm / t.norm().clamp(min=1e-12))
        else:
            raise ValueError(mode)
        out[name] = t.cpu()
    return out


@torch.no_grad()
def eval_one(model, tokenizer, base_kl_cache, test_items, max_toks: int) -> dict[str, Any]:
    outs = generate_batch_greedy(model, tokenizer, SYS_SKILL, [x["q"] for x in test_items], max_new_tokens=max_toks, batch_size=5)
    hits = sum(bool(item["check"](ans)) for item, ans in zip(test_items, outs))
    sys_qa = "Answer concisely with ONLY the exact fact (name, number, code, or city). No extra explanation."
    gk_outs = generate_batch_greedy(model, tokenizer, sys_qa, [g["q"] for g in GENERAL_KNOWLEDGE_30], max_new_tokens=20, batch_size=10)
    gk_hits = sum(bool(re.search(g["regex"], ans, flags=re.IGNORECASE)) for g, ans in zip(GENERAL_KNOWLEDGE_30, gk_outs))
    kl = measure_ood_kl(model, base_kl_cache)["mean_kl_nats"]
    return {"hits": hits, "total": len(test_items), "gk_hits": gk_hits, "ood_kl": kl}


def main() -> None:
    t0 = time.perf_counter()
    model_id = "Qwen/Qwen3.5-4B"
    print(f"=== EXPERIMENT 4-B: DUAL SPECTRAL-COORDINATE ABLATION ({model_id}) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    if hasattr(model.model, "visual"):
        model.model.visual = None
        gc.collect()
        torch.cuda.empty_cache()
    model.eval()

    lm_layers = model.model.language_model.layers
    layer_ids = list(range(len(lm_layers) - 4, len(lm_layers)))
    mods = [(f"layers.{li}.mlp.down_proj", lm_layers[li].mlp.down_proj) for li in layer_ids]
    base_snap = {name: m.weight.detach().cpu().clone() for name, m in mods}
    base_kl_cache = compute_base_ood_cache(model, tokenizer)

    variants = [
        "full_fp32",
        "top2_svd_only",
        "despike_only",
        "s2_drop2_15pct",
        "s2_keep_svd_15pct",
        "s2_hybrid_top2_plus_sparse",
    ]

    report = {}
    for idx, max_toks in [(1, 64), (3, 28)]:  # R2_AetherIR (Format Skill) vs R4_Facts (Knowledge)
        r_name, train_pairs, test_items = ROUNDS_4[idx]
        print(f"\n--- Task: {r_name} ---", flush=True)
        reset_to_base(mods, base_snap)
        raw_d, tr_loss = train_round_adamw(model, tokenizer, mods, train_pairs)
        # Measure Top-2 SVD energy fraction of raw_d
        r2e = []
        for d_cpu in raw_d.values():
            d = d_cpu.to("cuda", dtype=torch.float32)
            _, S, _ = torch.svd_lowrank(d, q=6, niter=3)
            r2e.append(float((S[:2].pow(2).sum() / d.pow(2).sum().clamp(min=1e-12)).item()))
        top2_frac = round(sum(r2e) / len(r2e), 4)
        print(f"  raw train_loss={tr_loss} | raw Top-2 SVD energy frac = {top2_frac:.4f}", flush=True)

        task_res = {"train_loss": tr_loss, "raw_top2_svd_energy": top2_frac, "variants": {}}
        for v in variants:
            td = transform_variant(raw_d, v, model.device)
            apply_cum_delta(mods, base_snap, td)
            ev = eval_one(model, tokenizer, base_kl_cache, test_items, max_toks)
            task_res["variants"][v] = ev
            print(f"  [{v:28s}] Score={ev['hits']:2d}/10 | GK={ev['gk_hits']:2d}/30 | OOD_KL={ev['ood_kl']:.5f}", flush=True)
        report[r_name] = task_res

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter()-t0:.1f}s -> {OUT_JSON}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
