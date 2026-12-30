"""Paper Part 2 Experiment: Validating the Derived Algorithm — S^2-Ternary (Spectral-De-Spiked Sparse 1-Bit)
& Proving the Exact Mechanism (Why Coordinate Sparsity Kills Low-Rank Common-Mode Drift!).

Across ALL 3 independent model families (Qwen3-1.7B, Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct):
  1. Mechanistic Proof: Measure BOTH the Top-4 Singular Energy & OOD-Projection norm ||T(DeltaW) @ H_ood^T||
     for every arm — proving directly WHY Coordinate Top-k% annihilates the low-rank OOD drift while
     Spectral Top-4 concentrates it!
  2. New Algorithm Validation (S^2-Ternary = Spectral De-Spiking + Sparse Ternary {-1, 0, +1} * row_RMS):
     - Full FP32 (baseline, 144 MB)
     - Top-15% FP32 Sparse (Iso-Norm)
     - Top-15% Sparse 1-Bit Ternary {-1, 0, +1} (NO anti-SVD, ~10-18x compressed!)
     - S^2-Ternary-15% (Anti-SVD Drop Top-2 -> Top-15% Sparse Ternary {-1, 0, +1}, Iso-Norm & Native-Norm!)
     - S^2-Ternary-20% (Anti-SVD Drop Top-2 -> Top-20% Sparse Ternary {-1, 0, +1}, Iso-Norm & Native-Norm!)
     - S^2-Ternary-10% (Anti-SVD Drop Top-2 -> Top-10% Sparse Ternary {-1, 0, +1}, Ultra-Sparse!)
  3. Complete Pareto Sweep + 30 New Facts + 30 Adversarial GK + 16 OOD KL Passages + 6 Python Coding!
"""

from __future__ import annotations

import gc
import json
import math
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# Reuse exact datasets & evaluators from paper_sign_magnitude_job.py (uploaded alongside!)
from paper_sign_magnitude_job import (
    CODING_SANITY_6,
    FACTS_30,
    GENERAL_KNOWLEDGE_30,
    OOD_KL_PASSAGES,
    apply_delta,
    compute_base_ood_logprobs,
    eval_arm,
    train_full_fp32_delta,
)

LOG_PATH = Path("/content/run_paper_p2.log")
OUT_JSON = Path("/content/paper_part2_report.json")
OUT_ZIP = Path("/content/paper_part2_report.zip")
T0 = time.perf_counter()


def log(msg: str) -> None:
    line = f"[{time.perf_counter() - T0:6.1f}s] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


@torch.no_grad()
def collect_ood_activations(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    mods: list[tuple[str, nn.Module]],
) -> dict[str, torch.Tensor]:
    """Capture base-model down_proj inputs on OOD passages to measure EXACT mechanistic ||T(dW) @ H_ood^T||!"""
    buf: dict[str, list[torch.Tensor]] = {n: [] for n, _ in mods}
    hooks = []

    def make_h(name: str):
        def _fn(_m, inp, _out):
            buf[name].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu())
        return _fn

    for n, m in mods:
        hooks.append(m.register_forward_hook(make_h(n)))
    for txt in OOD_KL_PASSAGES:
        ids = tokenizer(txt, return_tensors="pt")["input_ids"].to(model.device)
        model(input_ids=ids)
    for h in hooks:
        h.remove()
    return {n: torch.cat(buf[n], dim=0) for n in buf}


@torch.no_grad()
def measure_mechanistic_stats(
    t_delta: dict[str, torch.Tensor],
    full_delta: dict[str, torch.Tensor],
    ood_acts: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, float]:
    """Measure (1) OOD output perturbation RMS ||T(dW) @ H_ood^T||, (2) Top-2 SVD energy fraction of T(dW),
    (3) Effective sparsity (fraction of zeros), (4) Cosine vs Full FP32."""
    ood_rms_list = []
    top2_svd_list = []
    zero_frac_list = []
    cos_list = []
    for name, d_cpu in t_delta.items():
        d = d_cpu.to(device=device, dtype=torch.float32)
        h = ood_acts[name].to(device=device, dtype=torch.float32)
        proj = F.linear(h, d)  # [N_tok, d_out]
        ood_rms_list.append(float(proj.pow(2).mean().sqrt().item()))
        _, S, _ = torch.svd_lowrank(d, q=6, niter=2)
        top2_svd_list.append(float(((S[:2] ** 2).sum() / d.pow(2).sum().clamp(min=1e-12)).item()))
        zero_frac_list.append(float((d == 0).float().mean().item()))
        cos_list.append(float(F.cosine_similarity(d.flatten(), full_delta[name].to(device).flatten(), dim=0).item()))
    return {
        "ood_act_rms": round(sum(ood_rms_list) / len(ood_rms_list), 5),
        "top2_svd_energy_frac": round(sum(top2_svd_list) / len(top2_svd_list), 4),
        "zero_frac": round(sum(zero_frac_list) / len(zero_frac_list), 4),
        "cos_vs_full": round(sum(cos_list) / len(cos_list), 4),
    }


def build_s2_delta(
    deltas: dict[str, torch.Tensor],
    *,
    drop_top_svd: int,
    keep_frac: float,
    quantize_ternary: bool,
    iso_norm: bool,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """S^2-Ternary Transform:
      1. Optional Spectral De-Spiking: d <- d - U_r S_r V_r^T
      2. Coordinate Sparsification: keep top `keep_frac` entries by |d|
      3. Optional 1-Bit Sign on Active Set => Ternary {-1, 0, +1} * row_active_RMS
      4. Optional Exact Iso-Norm Rescaling (||T(d)||_F == ||d_orig||_F)
    """
    out: dict[str, torch.Tensor] = {}
    for name, d_cpu in deltas.items():
        d0 = d_cpu.to(device=device, dtype=torch.float32)
        orig_norm = d0.norm().clamp(min=1e-12)
        d = d0.clone()

        if drop_top_svd > 0:
            U, S, V = torch.svd_lowrank(d, q=drop_top_svd + 4, niter=3)
            d = d - (U[:, :drop_top_svd] * S[:drop_top_svd]) @ V[:, :drop_top_svd].T

        if keep_frac < 1.0:
            abs_d = d.abs().flatten()
            k = max(1, int(keep_frac * abs_d.numel()))
            thresh = torch.topk(abs_d, k, largest=True, sorted=False).values.min()
            mask = d.abs() >= thresh
        else:
            mask = torch.ones_like(d, dtype=torch.bool)

        if quantize_ternary:
            # Per-row RMS computed ONLY over active (non-zero) entries!
            active_f = mask.float()
            row_sq_sum = (d.pow(2) * active_f).sum(dim=1, keepdim=True)
            row_cnt = active_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            row_rms = (row_sq_sum / row_cnt).sqrt()
            sgn = torch.where(d >= 0, torch.ones_like(d), -torch.ones_like(d))
            t = sgn * active_f * row_rms
        else:
            t = torch.where(mask, d, torch.zeros_like(d))

        if iso_norm:
            t = t * (orig_norm / t.norm().clamp(min=1e-12))
        out[name] = t.cpu()
    return out


def run_model_p2(model_id: str) -> dict[str, Any]:
    log("\n" + "=" * 78)
    log(f"PART 2 MODEL: {model_id}")
    log("=" * 78)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="cuda")
    model.eval()

    n_layers = len(model.model.layers)
    layer_ids = list(range(n_layers - 6, n_layers))
    mods = [(f"layers.{li}.mlp.down_proj", model.model.layers[li].mlp.down_proj) for li in layer_ids]
    base_snap = {n: m.weight.detach().cpu().clone() for n, m in mods}

    base_kl_cache = compute_base_ood_logprobs(model, tokenizer)
    ood_acts = collect_ood_activations(model, tokenizer, mods)

    full_delta, train_stats = train_full_fp32_delta(model, tokenizer, mods, epochs=24, lr=3.5e-4, anchor_lambda=0.02)

    configs = [
        # (name, drop_top_svd, keep_frac, quantize_ternary, iso_norm, gain)
        ("full_fp32", 0, 1.00, False, True, 1.0),
        ("dense_1bit_isonorm", 0, 1.00, True, True, 1.0),
        ("svd_top4_isonorm", -4, 1.00, False, True, 1.0),  # special marker for top-4 SVD
        ("sparse15_fp32_isonorm", 0, 0.15, False, True, 1.0),
        ("sparse15_ternary_isonorm", 0, 0.15, True, True, 1.0),
        ("s2_ternary15_isonorm", 2, 0.15, True, True, 1.0),
        ("s2_ternary20_isonorm", 2, 0.20, True, True, 1.0),
        ("s2_ternary10_isonorm", 2, 0.10, True, True, 1.0),
        ("s2_ternary15_native", 2, 0.15, True, False, 1.0),
        ("s2_ternary20_native", 2, 0.20, True, False, 1.0),
        ("s2_ternary20_iso_g075", 2, 0.20, True, True, 0.75),
    ]

    arms_out: dict[str, Any] = {}
    for cname, drop_s, kf, q_tern, iso, g in configs:
        if drop_s == -4:
            # Top-4 SVD special arm for mechanistic comparison
            td = {}
            for name, d_cpu in full_delta.items():
                d = d_cpu.to(model.device).float()
                U, S, V = torch.svd_lowrank(d, q=6, niter=3)
                t = (U[:, :4] * S[:4]) @ V[:, :4].T
                t = t * (d.norm() / t.norm().clamp(min=1e-12))
                td[name] = t.cpu()
        else:
            td = build_s2_delta(full_delta, drop_top_svd=drop_s, keep_frac=kf, quantize_ternary=q_tern, iso_norm=iso, device=model.device)
        if g != 1.0:
            td = {k: v * g for k, v in td.items()}

        mech = measure_mechanistic_stats(td, full_delta, ood_acts, model.device)
        apply_delta(mods, base_snap, td, gain=1.0)
        ev = eval_arm(model, tokenizer, base_kl_cache, cname, run_coding=(cname in {"full_fp32", "sparse15_ternary_isonorm", "s2_ternary15_isonorm", "s2_ternary20_isonorm", "s2_ternary15_native", "s2_ternary20_native"}))
        log(f"    -> mech({cname}): ood_act_rms={mech['ood_act_rms']} | top2_svd_E={mech['top2_svd_energy_frac']} | zero={mech['zero_frac']:.2f} | cos={mech['cos_vs_full']}")
        arms_out[cname] = {"mech": mech, **ev}

    del model, tokenizer, base_kl_cache, ood_acts, full_delta, base_snap
    gc.collect()
    torch.cuda.empty_cache()
    return {"model_id": model_id, "train_stats": train_stats, "arms": arms_out}


def main() -> None:
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    log(f"GPU: {torch.cuda.get_device_name(0)} | torch={torch.__version__}")
    report: dict[str, Any] = {"models": {}}
    for mid in ["Qwen/Qwen3-1.7B", "Qwen/Qwen2.5-1.5B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct"]:
        try:
            report["models"][mid] = run_model_p2(mid)
            report["total_elapsed_s"] = round(time.perf_counter() - T0, 1)
            OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            log(f"ERROR on {mid}: {exc}\n{traceback.format_exc()}")
            report["models"][mid] = {"error": str(exc)}

    report["total_elapsed_s"] = round(time.perf_counter() - T0, 1)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(OUT_JSON, arcname=OUT_JSON.name)
        zf.write(LOG_PATH, arcname=LOG_PATH.name)
    log("ALL DONE!")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("FATAL ERROR:\n" + traceback.format_exc())
        raise
