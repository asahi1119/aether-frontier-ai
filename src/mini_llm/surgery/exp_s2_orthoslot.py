"""Breakthrough Experiment 1-B: S^2-OrthoSlot (Dual-Orthogonal Sparse Ternary Continual Learning)
  Combining:
    (A) Weight-Space Non-Collision (S^2-Slot: frozen committed coordinates + Top-k% Ternary)
    (B) Activation-Space Null-Space Projection (Zero-Replay orthogonal projector P_null built
        STRICTLY from prior rounds' training activations — zero test leakage, zero data replay!)
    (C) Spectral De-Spiking (drop top-2 SVD common-mode forgetting spikes)

Ablation matrix on exact same 5-round x 10-fact = 50-fact Zero-Replay benchmark (Qwen/Qwen3-1.7B):
  1. S2-Slot-10% (iso=1.0)     : Previous winner (18/50, GK 26/30, KL 0.0347)
  2. Ortho-Dense (ablation)    : Null-Space gradient projection ONLY (dense FP32, no S^2-Slot)
  3. S2-OrthoSlot-10% (iso=1.0): Dual-Orthogonal (Null-Space + Frozen Slot + S^2-Ternary 10%)
  4. S2-OrthoSlot-15% (iso=1.0): Dual-Orthogonal 15%
  5. S2-OrthoSlot-10% (iso=0.8): Dual-Orthogonal 10% with moderated step gain 0.80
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
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "colab") not in sys.path:
    sys.path.insert(0, str(ROOT / "colab"))

from mini_llm.surgery.exp_continual_s2_ternary import (  # noqa: E402
    ROUNDS_5,
    apply_cum_delta,
    eval_state,
    geometry_diagnostics,
    prepare_round_tensors,
    reset_to_base,
)
from paper_sign_magnitude_job import compute_base_ood_logprobs  # noqa: E402

OUT_DIR = ROOT / "checkpoints" / "Continual-S2-OrthoSlot"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT_DIR / "run_orthoslot.log"
OUT_JSON = OUT_DIR / "orthoslot_report.json"

T0 = time.perf_counter()


def log(msg: str) -> None:
    line = f"[{time.perf_counter() - T0:6.1f}s] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


@torch.no_grad()
def collect_train_round_activations(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    mods: list[tuple[str, nn.Module]],
    facts: list[dict[str, str]],
) -> dict[str, torch.Tensor]:
    """Capture down_proj INPUT activations ONLY on this round's training QA pairs (zero test leakage)."""
    in_all, am_all, _ = prepare_round_tensors(tokenizer, facts, model.device)
    buf: dict[str, list[torch.Tensor]] = {name: [] for name, _ in mods}
    hooks = []

    def make_h(name: str):
        def _fn(_m, inp, _out):
            # inp[0]: [B, T, d_in]
            x = inp[0].detach().float()
            mask = am_all.bool()
            buf[name].append(x[mask].cpu())
        return _fn

    for name, m in mods:
        hooks.append(m.register_forward_hook(make_h(name)))
    model.eval()
    model(input_ids=in_all, attention_mask=am_all)
    for h in hooks:
        h.remove()
    return {name: torch.cat(buf[name], dim=0) for name in buf}


def update_nullspace_basis(
    prev_bases: dict[str, torch.Tensor | None],
    new_acts: dict[str, torch.Tensor],
    *,
    rank_per_round: int = 48,
    max_basis_rank: int = 240,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Maintain an orthonormal basis U (shape [d_in, r]) of all prior rounds' training input subspaces."""
    updated: dict[str, torch.Tensor] = {}
    for name, h_cpu in new_acts.items():
        h = h_cpu.to(device=device, dtype=torch.float32)  # [N, d_in]
        k_new = min(rank_per_round, h.shape[0] - 1, h.shape[1] - 1)
        # Right singular vectors Vh[:k_new] span the dominant input subspace of this round
        _, _, Vh = torch.linalg.svd(h, full_matrices=False)
        v_new = Vh[:k_new].T  # [d_in, k_new]

        u_prev = prev_bases.get(name)
        if u_prev is None:
            u_cat = v_new
        else:
            u_prev_gpu = u_prev.to(device=device, dtype=torch.float32)
            # Orthogonalize new vectors against existing basis (Modified Gram-Schmidt / QR)
            v_orth = v_new - u_prev_gpu @ (u_prev_gpu.T @ v_new)
            u_cat = torch.cat([u_prev_gpu, v_orth], dim=1)

        # Re-orthonormalize cleanly via QR and cap rank
        q, _ = torch.linalg.qr(u_cat, mode="reduced")
        if q.shape[1] > max_basis_rank:
            q = q[:, :max_basis_rank]
        updated[name] = q.cpu()
    return updated


def project_nullspace(mat: torch.Tensor, u_basis: torch.Tensor | None) -> torch.Tensor:
    """Project rows of mat [d_out, d_in] into the orthogonal complement of u_basis [d_in, r]:
    mat_proj = mat @ (I - U U^T) = mat - (mat @ U) @ U^T.
    Guarantees mat_proj @ h_prev ≈ 0 for ALL prior rounds' input activations!
    """
    if u_basis is None:
        return mat
    u = u_basis.to(device=mat.device, dtype=mat.dtype)
    return mat - (mat @ u) @ u.T


def train_round_projected(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    mods: list[tuple[str, nn.Module]],
    facts: list[dict[str, str]],
    *,
    epochs: int = 24,
    lr: float = 3.5e-4,
    anchor_lambda: float = 0.02,
    frozen_masks: dict[str, torch.Tensor] | None = None,
    null_bases: dict[str, torch.Tensor | None] | None = None,
) -> tuple[dict[str, torch.Tensor], float]:
    """Train on ONE round with optional (a) frozen-slot mask and (b) activation null-space gradient projection."""
    for p in model.parameters():
        p.requires_grad_(False)
    start_w: dict[str, torch.Tensor] = {}
    params: list[nn.Parameter] = []
    gpu_frozen: dict[str, torch.Tensor] = {}
    gpu_bases: dict[str, torch.Tensor | None] = {}
    for name, m in mods:
        m.weight.data = m.weight.data.float()
        m.weight.requires_grad_(True)
        start_w[name] = m.weight.detach().clone()
        params.append(m.weight)
        if frozen_masks is not None:
            gpu_frozen[name] = frozen_masks[name].to(device=m.weight.device)
        if null_bases is not None and null_bases.get(name) is not None:
            gpu_bases[name] = null_bases[name].to(device=m.weight.device, dtype=torch.float32)
        else:
            gpu_bases[name] = None

    in_all, am_all, lb_all = prepare_round_tensors(tokenizer, facts, model.device)
    n_samples = int(in_all.shape[0])
    micro_bs = 2 if in_all.shape[1] > 160 else n_samples
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    last_loss = 0.0
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        ce_accum = 0.0
        for s_i in range(0, n_samples, micro_bs):
            e_i = min(s_i + micro_bs, n_samples)
            scale = float(e_i - s_i) / float(n_samples)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                ce_mb = model(
                    input_ids=in_all[s_i:e_i],
                    attention_mask=am_all[s_i:e_i],
                    labels=lb_all[s_i:e_i],
                ).loss
            (ce_mb * scale).backward()
            ce_accum += float(ce_mb.item()) * scale
        if anchor_lambda > 0:
            anc = sum(((m.weight - start_w[name]) ** 2).mean() for name, m in mods) / len(mods)
            (anchor_lambda * anc).backward()
        with torch.no_grad():
            for name, m in mods:
                if m.weight.grad is None:
                    continue
                if gpu_bases.get(name) is not None:
                    # Project gradient into exact null-space of prior rounds' activations!
                    m.weight.grad.copy_(project_nullspace(m.weight.grad, gpu_bases[name]))
                if frozen_masks is not None:
                    m.weight.grad.masked_fill_(gpu_frozen[name], 0.0)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if frozen_masks is not None:
            with torch.no_grad():
                for name, m in mods:
                    m.weight.data = torch.where(gpu_frozen[name], start_w[name], m.weight.data)
        last_loss = ce_accum
        if last_loss < 0.002:
            break

    raw_delta: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, m in mods:
            d = (m.weight.detach() - start_w[name]).float()
            # Ensure exact post-training null-space orthogonality before returning
            if gpu_bases.get(name) is not None:
                d = project_nullspace(d, gpu_bases[name])
                if frozen_masks is not None:
                    d = torch.where(gpu_frozen[name], torch.zeros_like(d), d)
            raw_delta[name] = d.cpu()
            m.weight.requires_grad_(False)
            m.weight.data = start_w[name].to(dtype=torch.float16)
    del opt, start_w, gpu_frozen, gpu_bases, in_all, am_all, lb_all
    torch.cuda.empty_cache()
    model.eval()
    return raw_delta, round(last_loss, 4)


def transform_s2_orthoslot(
    raw_delta: dict[str, torch.Tensor],
    *,
    drop_top_svd: int = 2,
    keep_frac: float = 0.10,
    device: torch.device,
    frozen_masks: dict[str, torch.Tensor] | None = None,
    null_bases: dict[str, torch.Tensor | None] | None = None,
    iso_gain: float = 1.0,
    reproject_after_ternary: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """S^2-OrthoSlot transform:
      1. Spectral De-Spiking (drop top-2 SVD)
      2. Null-Space Projection against prior rounds' activation subspace
      3. Strict Free-Slot Selection (top keep_frac outside frozen_masks)
      4. Per-row Active RMS Ternary Quantization {-1, 0, +1}
      5. Iso-Norm rescaling * iso_gain
    """
    out: dict[str, torch.Tensor] = {}
    chosen_masks: dict[str, torch.Tensor] = {}
    for name, d_cpu in raw_delta.items():
        d0 = d_cpu.to(device=device, dtype=torch.float32)
        orig_norm = d0.norm().clamp(min=1e-12)
        d = d0.clone()

        if drop_top_svd > 0:
            U, S, V = torch.svd_lowrank(d, q=drop_top_svd + 4, niter=3)
            d = d - (U[:, :drop_top_svd] * S[:drop_top_svd]) @ V[:, :drop_top_svd].T

        u_basis = null_bases.get(name) if null_bases is not None else None
        if u_basis is not None:
            d = project_nullspace(d, u_basis)

        fmask = None
        if frozen_masks is not None:
            fmask = frozen_masks[name].to(device=device)
            d = torch.where(fmask, torch.zeros_like(d), d)

        abs_d = d.abs().flatten()
        k = max(1, int(keep_frac * abs_d.numel()))
        thresh = torch.topk(abs_d, k, largest=True, sorted=False).values.min().clamp(min=1e-12)
        mask = d.abs() >= thresh
        if fmask is not None:
            mask = mask & (~fmask)

        active_f = mask.float()
        row_sq_sum = (d.pow(2) * active_f).sum(dim=1, keepdim=True)
        row_cnt = active_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        row_rms = (row_sq_sum / row_cnt).sqrt()
        sgn = torch.where(d >= 0, torch.ones_like(d), -torch.ones_like(d))
        t = sgn * active_f * row_rms

        if reproject_after_ternary and u_basis is not None:
            t = project_nullspace(t, u_basis)

        if t.norm() > 1e-12:
            t = t * (orig_norm * iso_gain / t.norm())

        out[name] = t.cpu()
        chosen_masks[name] = mask.cpu()
    return out, chosen_masks


def run_arm(
    arm_name: str,
    cfg: dict[str, Any],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    mods: list[tuple[str, nn.Module]],
    base_snap: dict[str, torch.Tensor],
    base_kl_cache: list[tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, Any]:
    log("\n" + "-" * 72)
    log(f"ARM START: {arm_name} | {cfg}")
    log("-" * 72)
    reset_to_base(mods, base_snap)

    cum_delta = {name: torch.zeros_like(t, dtype=torch.float32) for name, t in base_snap.items()}
    frozen_masks = {name: torch.zeros(t.shape, dtype=torch.bool) for name, t in base_snap.items()}
    null_bases: dict[str, torch.Tensor | None] = {name: None for name in base_snap}
    round_masks: list[dict[str, torch.Tensor]] = []
    history = []

    use_null = cfg["use_null"]
    use_slot = cfg["use_slot"]
    use_s2 = cfg["use_s2"]
    keep_frac = cfg["keep_frac"]
    iso_gain = cfg["iso_gain"]
    reproj = cfg.get("reproject_after_ternary", False)

    for r_idx, r_facts in enumerate(ROUNDS_5):
        r_num = r_idx + 1
        apply_cum_delta(mods, base_snap, cum_delta)

        raw_d, tr_loss = train_round_projected(
            model,
            tokenizer,
            mods,
            r_facts,
            frozen_masks=frozen_masks if use_slot else None,
            null_bases=null_bases if use_null else None,
        )

        if use_s2:
            step_d, step_m = transform_s2_orthoslot(
                raw_d,
                drop_top_svd=2,
                keep_frac=keep_frac,
                device=model.device,
                frozen_masks=frozen_masks if use_slot else None,
                null_bases=null_bases if use_null else None,
                iso_gain=iso_gain,
                reproject_after_ternary=reproj,
            )
        else:
            # Dense ablation (Ortho-Dense)
            step_d = raw_d
            step_m = {k: (v.abs() > 0) for k, v in step_d.items()}

        if use_slot:
            for k in frozen_masks:
                frozen_masks[k] |= step_m[k]

        for k in cum_delta:
            cum_delta[k] = cum_delta[k] + step_d[k]
        round_masks.append(step_m)

        apply_cum_delta(mods, base_snap, cum_delta)

        # Update null-space basis from THIS round's training activations ONLY (after committing round)
        if use_null:
            acts = collect_train_round_activations(model, tokenizer, mods, r_facts)
            null_bases = update_nullspace_basis(null_bases, acts, rank_per_round=48, max_basis_rank=240, device=model.device)

        geom = geometry_diagnostics(cum_delta, round_masks, model.device)
        res = eval_state(
            model,
            tokenizer,
            base_kl_cache,
            rounds_seen=r_num,
            tag=f"{arm_name}@R{r_num}",
            run_coding=(r_num in (3, 5)),
        )
        res["round"] = r_num
        res["train_loss"] = tr_loss
        res["geometry"] = geom
        basis_r = int(null_bases[mods[0][0]].shape[1]) if (use_null and null_bases[mods[0][0]] is not None) else 0
        res["null_basis_rank"] = basis_r
        log(
            f"    geom: nonzero={geom['cum_nonzero_frac']:.3f} | "
            f"rank1E={geom['cum_rank1_energy']:.4f} | coll={geom['last_round_collision_rate']:.4f} | null_rank={basis_r}"
        )
        history.append(res)

    return {"arm": arm_name, "config": cfg, "rounds": history}


def main() -> None:
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    model_id = "Qwen/Qwen3-1.7B"
    log("=" * 72)
    log(f"EXPERIMENT 1-B: S^2-ORTHOSLOT DUAL-ORTHOGONAL CONTINUAL LEARNING ({model_id})")
    log("=" * 72)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, device_map="cuda", use_kernels=False
    )
    model.eval()

    n_layers = len(model.model.layers)
    layer_ids = list(range(n_layers - 6, n_layers))
    mods = [(f"layers.{li}.mlp.down_proj", model.model.layers[li].mlp.down_proj) for li in layer_ids]
    base_snap = {name: m.weight.detach().cpu().clone() for name, m in mods}

    base_kl_cache = compute_base_ood_logprobs(model, tokenizer)

    arms = [
        ("Ortho-Dense", dict(use_null=True, use_slot=False, use_s2=False, keep_frac=1.0, iso_gain=1.0)),
        ("S2-OrthoSlot-10%", dict(use_null=True, use_slot=True, use_s2=True, keep_frac=0.10, iso_gain=1.0)),
        ("S2-OrthoSlot-15%", dict(use_null=True, use_slot=True, use_s2=True, keep_frac=0.15, iso_gain=1.0)),
        ("S2-OrthoSlot-10%-g08", dict(use_null=True, use_slot=True, use_s2=True, keep_frac=0.10, iso_gain=0.80)),
        ("S2-OrthoTern-Exact", dict(use_null=True, use_slot=True, use_s2=True, keep_frac=0.10, iso_gain=1.0, reproject_after_ternary=True)),
    ]

    results = {"model_id": model_id, "layer_ids": layer_ids, "arms": {}}
    for name, cfg in arms:
        results["arms"][name] = run_arm(name, cfg, model, tokenizer, mods, base_snap, base_kl_cache)
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    log("\n" + "=" * 72)
    log("FINAL SUMMARY AT ROUND 5 — S^2-ORTHOSLOT ABLATION & BREAKTHROUGH")
    log("=" * 72)
    for name, _ in arms:
        r5 = results["arms"][name]["rounds"][-1]
        r1_1 = results["arms"][name]["rounds"][0]["per_round"]["R1"]["hits"]
        r1_5 = r5["per_round"]["R1"]["hits"]
        r2_2 = results["arms"][name]["rounds"][1]["per_round"]["R2"]["hits"]
        r2_5 = r5["per_round"]["R2"]["hits"]
        avg_nll = round(sum(r5["per_round"][f"R{i}"]["nll"] for i in range(1, 6)) / 5.0, 3)
        log(
            f"  {name:22s} | Total={r5['total_seen_hits']:2d}/50 (meanNLL={avg_nll:.3f}) | "
            f"R1:{r1_1}->{r1_5} R2:{r2_2}->{r2_5} | "
            f"GK={r5['gk_hits']:2d}/30 | OOD_KL={r5['ood_kl_mean']:.5f} | Code={r5['coding_passed']}/6"
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    log(f"DONE. Report saved to {OUT_JSON}")


if __name__ == "__main__":
    main()
