"""Paper Part 3 Experiment (Main-Track Conference Closure):
  3-A. Optimizer Causal Proof & LoRA Baseline Showdown (Qwen3-1.7B & Qwen2.5-1.5B-Instruct):
       - AdamW Full FP32 (baseline, expected platykurtic kappa ~ 2.1)
       - AdamW + S^2-Ternary-15% & 20% (Iso-Norm)
       - SGD+Momentum Full FP32 (tests whether removing AdamW's coordinate normalization
         produces naturally leptokurtic DeltaW & lower OOD KL forgetting!)
       - SGD+Momentum + S^2-Ternary-15% (Iso-Norm)
       - Standard LoRA (rank=16, AdamW on same 6 down_proj layers — direct baseline comparison!)
  3-B. Larger-Scale Replication (Clean FP16, ZERO quantization artifacts):
       - If VRAM >= 20 GiB (L4 / A100): Qwen/Qwen2.5-7B-Instruct (7.6B, 28 layers)
       - Else (T4 14.56 GiB):           Qwen/Qwen3-4B (4.0B, 36 layers)
       Tests Full FP32, Top-4 SVD, Sparse-15% FP32, S^2-Ternary-15%, S^2-Ternary-20%,
       and Standard LoRA (r=16) at exact Iso-Norm!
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

from paper_sign_magnitude_job import (
    FACTS_30,
    apply_delta,
    compute_base_ood_logprobs,
    eval_arm,
    format_chat,
)
from paper_part2_s2ternary_job import (
    build_s2_delta,
    collect_ood_activations,
    measure_mechanistic_stats,
)

LOG_PATH = Path("/content/run_paper_p3.log")
OUT_JSON = Path("/content/paper_part3_report.json")
OUT_ZIP = Path("/content/paper_part3_report.zip")
T0 = time.perf_counter()


def log(msg: str) -> None:
    line = f"[{time.perf_counter() - T0:6.1f}s] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _prepare_fact_tensors(tokenizer: AutoTokenizer, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sys_qa = "Answer concisely with ONLY the exact fact (name, number, code, or city). No extra explanation."
    batches = []
    for f in FACTS_30:
        p_str = format_chat(tokenizer, sys_qa, f["train_q"])
        full_str = p_str + f["train_a"] + (tokenizer.eos_token or "")
        p_ids = tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
        lbs = f_ids.clone()
        lbs[:, : min(p_ids.shape[1], f_ids.shape[1] - 1)] = -100
        batches.append((f_ids, lbs))
    max_len = max(x.shape[1] for x, _ in batches)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    in_all = torch.full((len(batches), max_len), pad_id, dtype=torch.long, device=device)
    am_all = torch.zeros((len(batches), max_len), dtype=torch.long, device=device)
    lb_all = torch.full((len(batches), max_len), -100, dtype=torch.long, device=device)
    for i, (ids, lbs) in enumerate(batches):
        L = ids.shape[1]
        in_all[i, :L] = ids[0].to(device)
        am_all[i, :L] = 1
        lb_all[i, :L] = lbs[0].to(device)
    return in_all, am_all, lb_all


def _delta_distribution_stats(deltas: dict[str, torch.Tensor], device: torch.device) -> dict[str, float]:
    kurts, top5s, r1s, norms = [], [], [], []
    for d_cpu in deltas.values():
        d = d_cpu.to(device=device, dtype=torch.float32)
        flat = d.flatten()
        std = flat.std().clamp(min=1e-9)
        kurts.append(float(((flat - flat.mean()) / std).pow(4).mean().item()))
        sq = flat.pow(2)
        k5 = max(1, int(0.05 * sq.numel()))
        top5s.append(float(torch.topk(sq, k5).values.sum().item() / sq.sum().clamp(min=1e-12).item()))
        _, S, _ = torch.svd_lowrank(d, q=6, niter=2)
        r1s.append(float((S[0] ** 2 / sq.sum().clamp(min=1e-12)).item()))
        norms.append(float(d.norm().item()))
    return {
        "mean_kurtosis": round(sum(kurts) / len(kurts), 2),
        "mean_top5pct_energy": round(sum(top5s) / len(top5s), 4),
        "mean_rank1_energy": round(sum(r1s) / len(r1s), 4),
        "mean_frob_norm": round(sum(norms) / len(norms), 4),
    }


def train_downproj_optimizer(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    mods: list[tuple[str, nn.Module]],
    base_snap: dict[str, torch.Tensor],
    *,
    optimizer_kind: str,  # "adamw" | "sgd"
    epochs: int,
    lr: float,
    anchor_lambda: float = 0.02,
    mb: int = 10,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    apply_delta(mods, base_snap, None)
    for p in model.parameters():
        p.requires_grad_(False)
    anchors: dict[str, torch.Tensor] = {}
    params: list[nn.Parameter] = []
    for name, m in mods:
        m.weight.data = m.weight.data.float()
        m.weight.requires_grad_(True)
        anchors[name] = m.weight.detach().clone()
        params.append(m.weight)

    in_all, am_all, lb_all = _prepare_fact_tensors(tokenizer, model.device)
    if optimizer_kind == "adamw":
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    elif optimizer_kind == "sgd":
        opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=0.0)
    else:
        raise ValueError(optimizer_kind)

    model.train()
    t0 = time.perf_counter()
    losses = []
    n_items = in_all.shape[0]
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        ep_ce = 0.0
        for s in range(0, n_items, mb):
            e = min(s + mb, n_items)
            sc = (e - s) / n_items
            with torch.amp.autocast("cuda", dtype=torch.float16):
                ce = model(input_ids=in_all[s:e], attention_mask=am_all[s:e], labels=lb_all[s:e]).loss
            (ce * sc).backward()
            ep_ce += float(ce.item()) * sc
        if anchor_lambda > 0:
            anc = sum(((m.weight - anchors[name]) ** 2).mean() for name, m in mods) / len(mods)
            (anchor_lambda * anc).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(round(ep_ce, 4))
        # Early stop SGD/AdamW once converged tightly so both reach comparable training loss!
        if ep_ce < 0.002 and len(losses) >= 20:
            break
    dt = round(time.perf_counter() - t0, 2)

    deltas: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, m in mods:
            deltas[name] = (m.weight.detach() - anchors[name]).cpu().float()
            m.weight.requires_grad_(False)
            m.weight.data = anchors[name].to(dtype=torch.float16)
    model.eval()
    dstats = _delta_distribution_stats(deltas, model.device)
    stats = {"optimizer": optimizer_kind, "epochs_run": len(losses), "lr": lr, "train_s": dt, "loss_start": losses[0], "loss_end": losses[-1], **dstats}
    log(
        f"  [Train {optimizer_kind.upper():5s}] {len(losses)}ep in {dt}s | loss {losses[0]}->{losses[-1]} | "
        f"kurtosis={dstats['mean_kurtosis']} | top5E={dstats['mean_top5pct_energy']} | r1E={dstats['mean_rank1_energy']} | ||dW||_F={dstats['mean_frob_norm']}"
    )
    return deltas, stats


class TempLoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        self.scale = alpha / rank
        in_f, out_f = base_linear.in_features, base_linear.out_features
        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.randn(rank, in_f, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(in_f)))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta_out = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta_out.to(out.dtype)

    def effective_delta(self) -> torch.Tensor:
        return ((self.lora_B @ self.lora_A) * self.scale).detach().cpu().float()


def train_standard_lora_delta(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    layer_ids: list[int],
    *,
    rank: int = 16,
    epochs: int = 36,
    lr: float = 1.5e-3,
    mb: int = 10,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Train standard LoRA (rank=16, AdamW) on the EXACT SAME 6 down_proj layers and extract effective DeltaW = (B @ A) * scale."""
    torch.manual_seed(42)
    for p in model.parameters():
        p.requires_grad_(False)

    wrappers: dict[str, TempLoRALinear] = {}
    params: list[nn.Parameter] = []
    for li in layer_ids:
        mlp = model.model.layers[li].mlp
        w = TempLoRALinear(mlp.down_proj, rank=rank, alpha=float(rank * 2))
        mlp.down_proj = w
        wrappers[f"layers.{li}.mlp.down_proj"] = w
        params.extend([w.lora_A, w.lora_B])

    in_all, am_all, lb_all = _prepare_fact_tensors(tokenizer, model.device)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    t0 = time.perf_counter()
    losses = []
    n_items = in_all.shape[0]
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        ep_ce = 0.0
        for s in range(0, n_items, mb):
            e = min(s + mb, n_items)
            sc = (e - s) / n_items
            with torch.amp.autocast("cuda", dtype=torch.float16):
                ce = model(input_ids=in_all[s:e], attention_mask=am_all[s:e], labels=lb_all[s:e]).loss
            (ce * sc).backward()
            ep_ce += float(ce.item()) * sc
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(round(ep_ce, 4))
        if ep_ce < 0.002 and len(losses) >= 20:
            break
    dt = round(time.perf_counter() - t0, 2)

    deltas = {name: w.effective_delta() for name, w in wrappers.items()}
    # Detach LoRA wrappers cleanly
    for li in layer_ids:
        mlp = model.model.layers[li].mlp
        mlp.down_proj = mlp.down_proj.base
    model.eval()
    dstats = _delta_distribution_stats(deltas, model.device)
    stats = {"optimizer": f"lora_r{rank}_adamw", "epochs_run": len(losses), "lr": lr, "train_s": dt, "loss_start": losses[0], "loss_end": losses[-1], **dstats}
    log(
        f"  [Train LoRA r={rank}] {len(losses)}ep in {dt}s | loss {losses[0]}->{losses[-1]} | "
        f"kurtosis={dstats['mean_kurtosis']} | top5E={dstats['mean_top5pct_energy']} | r1E={dstats['mean_rank1_energy']} | ||dW||_F={dstats['mean_frob_norm']}"
    )
    return deltas, stats


def run_optimizer_lora_study(model_id: str) -> dict[str, Any]:
    log("\n" + "=" * 78)
    log(f"PART 3-A (OPTIMIZER CAUSAL PROOF & LORA SHOWDOWN): {model_id}")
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
    res_base = eval_arm(model, tokenizer, base_kl_cache, "Base", run_coding=True)

    # 1. AdamW Full FP32 + S^2-Ternary-15% / 20%
    adam_delta, adam_stats = train_downproj_optimizer(model, tokenizer, mods, base_snap, optimizer_kind="adamw", epochs=24, lr=3.5e-4)
    apply_delta(mods, base_snap, adam_delta)
    ev_adam_full = {"mech": measure_mechanistic_stats(adam_delta, adam_delta, ood_acts, model.device), **eval_arm(model, tokenizer, base_kl_cache, "AdamW_Full_FP32", run_coding=True)}

    adam_s2_15 = build_s2_delta(adam_delta, drop_top_svd=2, keep_frac=0.15, quantize_ternary=True, iso_norm=True, device=model.device)
    apply_delta(mods, base_snap, adam_s2_15)
    ev_adam_s2_15 = {"mech": measure_mechanistic_stats(adam_s2_15, adam_delta, ood_acts, model.device), **eval_arm(model, tokenizer, base_kl_cache, "AdamW_S2_Ternary15", run_coding=True)}

    adam_s2_20 = build_s2_delta(adam_delta, drop_top_svd=2, keep_frac=0.20, quantize_ternary=True, iso_norm=True, device=model.device)
    apply_delta(mods, base_snap, adam_s2_20)
    ev_adam_s2_20 = {"mech": measure_mechanistic_stats(adam_s2_20, adam_delta, ood_acts, model.device), **eval_arm(model, tokenizer, base_kl_cache, "AdamW_S2_Ternary20", run_coding=True)}

    # 2. SGD+Momentum (NO coordinate normalization — tests causal origin of platykurtic drift!)
    sgd_delta, sgd_stats = train_downproj_optimizer(model, tokenizer, mods, base_snap, optimizer_kind="sgd", epochs=70, lr=0.12)
    apply_delta(mods, base_snap, sgd_delta)
    ev_sgd_full = {"mech": measure_mechanistic_stats(sgd_delta, sgd_delta, ood_acts, model.device), **eval_arm(model, tokenizer, base_kl_cache, "SGD_Mom_Full_FP32", run_coding=True)}

    # Also test SGD matched to AdamW's EXACT Frobenius norm!
    sgd_iso_adam = {n: sgd_delta[n] * (adam_delta[n].norm() / sgd_delta[n].norm().clamp(min=1e-12)) for n in sgd_delta}
    apply_delta(mods, base_snap, sgd_iso_adam)
    ev_sgd_iso = {"mech": measure_mechanistic_stats(sgd_iso_adam, sgd_delta, ood_acts, model.device), **eval_arm(model, tokenizer, base_kl_cache, "SGD_Mom_IsoAdamNorm", run_coding=False)}

    sgd_s2_15 = build_s2_delta(sgd_delta, drop_top_svd=2, keep_frac=0.15, quantize_ternary=True, iso_norm=True, device=model.device)
    apply_delta(mods, base_snap, sgd_s2_15)
    ev_sgd_s2_15 = {"mech": measure_mechanistic_stats(sgd_s2_15, sgd_delta, ood_acts, model.device), **eval_arm(model, tokenizer, base_kl_cache, "SGD_S2_Ternary15", run_coding=True)}

    # 3. Standard LoRA (rank=16, AdamW) Direct Baseline!
    apply_delta(mods, base_snap, None)
    lora_delta, lora_stats = train_standard_lora_delta(model, tokenizer, layer_ids, rank=16, epochs=40, lr=1.5e-3)
    apply_delta(mods, base_snap, lora_delta)
    ev_lora = {"mech": measure_mechanistic_stats(lora_delta, lora_delta, ood_acts, model.device), **eval_arm(model, tokenizer, base_kl_cache, "LoRA_r16_AdamW", run_coding=True)}

    # Also test LoRA + S^2-Ternary-15% (Iso-Norm)!
    lora_s2_15 = build_s2_delta(lora_delta, drop_top_svd=2, keep_frac=0.15, quantize_ternary=True, iso_norm=True, device=model.device)
    apply_delta(mods, base_snap, lora_s2_15)
    ev_lora_s2 = {"mech": measure_mechanistic_stats(lora_s2_15, lora_delta, ood_acts, model.device), **eval_arm(model, tokenizer, base_kl_cache, "LoRA_r16_S2_Tern15", run_coding=True)}

    del model, tokenizer, base_kl_cache, ood_acts, adam_delta, sgd_delta, lora_delta, base_snap
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "train_stats": {"adamw": adam_stats, "sgd": sgd_stats, "lora_r16": lora_stats},
        "arms": {
            "base": res_base,
            "adamw_full": ev_adam_full,
            "adamw_s2_15": ev_adam_s2_15,
            "adamw_s2_20": ev_adam_s2_20,
            "sgd_full": ev_sgd_full,
            "sgd_iso_adam": ev_sgd_iso,
            "sgd_s2_15": ev_sgd_s2_15,
            "lora_r16": ev_lora,
            "lora_r16_s2_15": ev_lora_s2,
        },
    }


def run_large_scale_study(vram_gb: float) -> dict[str, Any]:
    # Clean FP16 scaling test: 7B on L4/A100 (>= 20 GiB VRAM), 4B on T4 (14.56 GiB VRAM)
    model_id = "Qwen/Qwen2.5-7B-Instruct" if vram_gb >= 20.0 else "Qwen/Qwen3-4B"
    mb = 5 if vram_gb < 30.0 else 10
    log("\n" + "=" * 78)
    log(f"PART 3-B (LARGER-SCALE REPLICATION, Clean FP16): {model_id} (VRAM={vram_gb} GiB)")
    log("=" * 78)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="cuda")
    model.eval()

    n_layers = len(model.model.layers)
    layer_ids = list(range(n_layers - 6, n_layers))
    mods = [(f"layers.{li}.mlp.down_proj", model.model.layers[li].mlp.down_proj) for li in layer_ids]
    base_snap = {n: m.weight.detach().cpu().clone() for n, m in mods}
    log(f"Loaded {model_id}: {n_layers} layers -> targeting last 6 down_proj {layer_ids}")

    base_kl_cache = compute_base_ood_logprobs(model, tokenizer)
    ood_acts = collect_ood_activations(model, tokenizer, mods)
    res_base = eval_arm(model, tokenizer, base_kl_cache, "Scale_Base", run_coding=True)

    # Full AdamW FP32
    lr_scale = 2.0e-4 if "7B" in model_id else 2.5e-4
    full_delta, train_stats = train_downproj_optimizer(model, tokenizer, mods, base_snap, optimizer_kind="adamw", epochs=24, lr=lr_scale, mb=mb)

    arms_out: dict[str, Any] = {"base": res_base}

    # 1. Full FP32
    apply_delta(mods, base_snap, full_delta)
    arms_out["full_fp32"] = {"mech": measure_mechanistic_stats(full_delta, full_delta, ood_acts, model.device), **eval_arm(model, tokenizer, base_kl_cache, "Scale_Full_FP32", run_coding=True)}

    # 2. Top-4 SVD (Iso-Norm)
    svd4 = {}
    for name, d_cpu in full_delta.items():
        d = d_cpu.to(model.device).float()
        U, S, V = torch.svd_lowrank(d, q=6, niter=3)
        t = (U[:, :4] * S[:4]) @ V[:, :4].T
        svd4[name] = (t * (d.norm() / t.norm().clamp(min=1e-12))).cpu()
    apply_delta(mods, base_snap, svd4)
    arms_out["svd_top4"] = {"mech": measure_mechanistic_stats(svd4, full_delta, ood_acts, model.device), **eval_arm(model, tokenizer, base_kl_cache, "Scale_Top4_SVD", run_coding=False)}

    # 3. Sparse-15% FP32 (Iso-Norm)
    sp15 = build_s2_delta(full_delta, drop_top_svd=0, keep_frac=0.15, quantize_ternary=False, iso_norm=True, device=model.device)
    apply_delta(mods, base_snap, sp15)
    arms_out["sparse15_fp32"] = {"mech": measure_mechanistic_stats(sp15, full_delta, ood_acts, model.device), **eval_arm(model, tokenizer, base_kl_cache, "Scale_Sparse15_FP32", run_coding=False)}

    # 4. S^2-Ternary-20% & 15% (Iso-Norm)
    for kf, nm in [(0.20, "s2_ternary20"), (0.15, "s2_ternary15"), (0.10, "s2_ternary10")]:
        td = build_s2_delta(full_delta, drop_top_svd=2, keep_frac=kf, quantize_ternary=True, iso_norm=True, device=model.device)
        apply_delta(mods, base_snap, td)
        arms_out[nm] = {"mech": measure_mechanistic_stats(td, full_delta, ood_acts, model.device), **eval_arm(model, tokenizer, base_kl_cache, f"Scale_{nm}", run_coding=(kf >= 0.15))}

    # 5. Standard LoRA r=16 comparison at large scale!
    apply_delta(mods, base_snap, None)
    lora_delta, lora_stats = train_standard_lora_delta(model, tokenizer, layer_ids, rank=16, epochs=36, lr=1.0e-3, mb=mb)
    apply_delta(mods, base_snap, lora_delta)
    arms_out["lora_r16"] = {"mech": measure_mechanistic_stats(lora_delta, lora_delta, ood_acts, model.device), **eval_arm(model, tokenizer, base_kl_cache, "Scale_LoRA_r16", run_coding=True)}

    del model, tokenizer, base_kl_cache, ood_acts, full_delta, lora_delta, base_snap
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "num_layers": n_layers,
        "train_stats": {"adamw": train_stats, "lora_r16": lora_stats},
        "arms": arms_out,
    }


def main() -> None:
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    log(f"GPU: {gpu_name} ({vram_gb} GiB) | torch={torch.__version__}")

    report: dict[str, Any] = {
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "part3a_optimizer_lora": {},
        "part3b_large_scale": {},
    }

    for mid in ["Qwen/Qwen3-1.7B", "Qwen/Qwen2.5-1.5B-Instruct"]:
        try:
            report["part3a_optimizer_lora"][mid] = run_optimizer_lora_study(mid)
            report["total_elapsed_s"] = round(time.perf_counter() - T0, 1)
            OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            log(f"ERROR on {mid}: {exc}\n{traceback.format_exc()}")
            report["part3a_optimizer_lora"][mid] = {"error": str(exc)}

    try:
        report["part3b_large_scale"] = run_large_scale_study(vram_gb)
    except Exception as exc:
        log(f"ERROR on large scale: {exc}\n{traceback.format_exc()}")
        report["part3b_large_scale"] = {"error": str(exc)}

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
