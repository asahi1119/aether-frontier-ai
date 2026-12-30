"""Phase 3 Benchmark: Expert-OrthoSlot on Sparse Mixture-of-Experts (16 Experts, Top-2 Routing, 8 Continual Rounds)

Direct controlled comparison of Triple-Orthogonal MoE Continual Learning (Zero-Replay):
  1. All-Expert AdamW   : Updates all 16 experts densely each round
  2. Dense-OrthoSlot    : Updates all active experts with S^2-AdaptiveOrthoSlot (no expert isolation)
  3. Expert-OrthoSlot   : Router-guided selection of OOD-quiet + unused experts (2 experts/round x 8 = 16!)
                          + S^2-AdaptiveOrthoSlot + Null-Space Projection inside chosen experts!

Measures after 8 sequential rounds (Zero Replay, 3 random seeds):
  - Mean retention MSE across ALL 8 domains (including earliest Round 1)
  - Round-1 forgetting delta (R1 MSE at R8 minus R1 MSE at R1)
  - OOD output drift RMS ||MoE_8(x_ood) - MoE_0(x_ood)||_RMS (structural routing barrier!)
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from mini_llm.frontier.expert_orthoslot import ExpertOrthoSlotManager, SparseMoELayer

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "checkpoints" / "MoE-Expert-OrthoSlot"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "moe_expert_orthoslot_report.json"


def run_single_seed(seed: int) -> dict[str, dict[str, float]]:
    torch.manual_seed(seed)
    d_model, d_ff, n_exp, top_k = 128, 128, 16, 2
    n_rounds = 8

    base_moe = SparseMoELayer(d_model=d_model, d_ff=d_ff, num_experts=n_exp, top_k=top_k)
    # Realistic skewed router: OOD tokens concentrate on hot experts (0..3), while specialized domains
    # activate distinct subsets across all 16 experts.
    with torch.no_grad():
        base_moe.gate.weight[:4] *= 1.8

    # Build OOD distribution + 8 distinct sequential task distributions
    g = torch.Generator().manual_seed(500 + seed)
    ood_center = F.normalize(torch.randn(1, d_model, generator=g), dim=-1)
    x_ood = ood_center * 1.5 + torch.randn(96, d_model, generator=g) * 0.45
    with torch.no_grad():
        y_ood_base = base_moe(x_ood).clone()
        _, _, ood_load = base_moe.routing_probs(x_ood)

    rounds_data = []
    for r in range(n_rounds):
        # Align each domain direction moderately toward different expert groups + noise
        e_target = (r * 2 + 2) % n_exp
        dir_r = F.normalize(base_moe.gate.weight[e_target].detach().clone() + torch.randn(d_model, generator=g) * 0.35, dim=-1)
        xr = dir_r.unsqueeze(0) * 1.6 + torch.randn(32, d_model, generator=g) * 0.45
        with torch.no_grad():
            yr_base = base_moe(xr)
        # Task target: residual shift specific to round r
        shift = torch.randn(1, d_model, generator=g) * 0.35 + torch.randn(32, d_model, generator=g) * 0.15
        yr_target = yr_base + shift
        rounds_data.append((xr, yr_target))

    results: dict[str, dict[str, float]] = {}

    for arm in ["AllExpert-AdamW", "AllExpert-S2Ortho", "Expert-OrthoSlot"]:
        moe = copy.deepcopy(base_moe)
        # Freeze router & up_proj (standard value-only fast-weight memory); edit experts_down
        for p in moe.parameters():
            p.requires_grad_(False)

        mgr = ExpertOrthoSlotManager(
            num_experts=n_exp,
            expert_down_shape=(d_model, d_ff),
            experts_per_round=(2 if arm == "Expert-OrthoSlot" else n_exp),
            keep_frac=0.25,
            iso_gain=0.90,
            drop_top_svd=1,
            adaptive_spectral_gate=True,
        )

        # Capture OOD anchor activations per expert for Null-Space projection
        with torch.no_grad():
            _, ood_idx, _ = moe.routing_probs(x_ood)
            for e in range(n_exp):
                m = (ood_idx == e).any(dim=-1)
                if m.any():
                    h_e = F.silu(moe.experts_up[e](x_ood[m]))
                    mgr.ood_anchor_bases[e] = (
                        torch.linalg.svd(h_e.float(), full_matrices=False)[2][: min(16, h_e.shape[0])].T.cpu()
                    )

        r1_mse_after_r1 = 0.0
        selectivities = []

        for r_idx, (xr, yr) in enumerate(rounds_data):
            with torch.no_grad():
                _, _, task_load = moe.routing_probs(xr)

            if arm == "Expert-OrthoSlot":
                alloc = mgr.select_experts_for_round(task_load, ood_load, label=f"R{r_idx+1}")
                chosen = alloc.selected_experts
                selectivities.append(alloc.selectivity_ratio)
            else:
                chosen = list(range(n_exp))

            start_w = {e: moe.experts_down[e].weight.detach().clone() for e in chosen}
            params = []
            for e in chosen:
                moe.experts_down[e].weight.requires_grad_(True)
                params.append(moe.experts_down[e].weight)

            opt = torch.optim.AdamW(params, lr=8e-3, weight_decay=0.0)
            for _ in range(30):
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(moe(xr), yr)
                loss.backward()
                if arm != "AllExpert-AdamW":
                    with torch.no_grad():
                        for e in chosen:
                            if moe.experts_down[e].weight.grad is not None:
                                moe.experts_down[e].weight.grad.masked_fill_(mgr.frozen_masks[e], 0.0)
                opt.step()

            with torch.no_grad():
                raw_d = {e: (moe.experts_down[e].weight.detach() - start_w[e]).cpu().float() for e in chosen}
                for e in chosen:
                    moe.experts_down[e].weight.requires_grad_(False)

                if arm == "AllExpert-AdamW":
                    step_d = raw_d
                else:
                    # Capture task activations per chosen expert
                    _, t_idx, _ = moe.routing_probs(xr)
                    exp_acts = {}
                    for e in chosen:
                        m = (t_idx == e).any(dim=-1)
                        if m.any():
                            exp_acts[e] = F.silu(moe.experts_up[e](xr[m])).cpu()
                    step_d, _ = mgr.commit_expert_deltas(raw_d, expert_activations=exp_acts)

                for e in chosen:
                    moe.experts_down[e].weight.copy_(start_w[e] + step_d[e])

                if r_idx == 0:
                    r1_mse_after_r1 = float(F.mse_loss(moe(xr), yr).item())

        with torch.no_grad():
            mses = [float(F.mse_loss(moe(xr), yr).item()) for xr, yr in rounds_data]
            ood_drift = float((moe(x_ood) - y_ood_base).pow(2).mean().sqrt().item())
            # Also measure initial MSE before any learning for reference
            init_mses = [float(F.mse_loss(base_moe(xr), yr).item()) for xr, yr in rounds_data]

        results[arm] = {
            "init_mean_mse": round(sum(init_mses) / len(init_mses), 5),
            "final_mean_mse": round(sum(mses) / len(mses), 5),
            "r1_mse_after_r1": round(r1_mse_after_r1, 5),
            "r1_mse_final": round(mses[0], 5),
            "r1_forgetting": round(mses[0] - r1_mse_after_r1, 5),
            "ood_drift_rms": round(ood_drift, 5),
            "mean_selectivity": round(sum(selectivities) / len(selectivities), 2) if selectivities else 1.0,
        }
    return results


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 72)
    print("PHASE 3: MoE EXPERT-ORTHOSLOT 8-ROUND CONTINUAL BENCHMARK (16 EXPERTS, 3 SEEDS)")
    print("=" * 72)
    seeds = [0, 1, 2]
    per_seed = [run_single_seed(s) for s in seeds]
    summary: dict[str, dict[str, float]] = {}
    for arm in ["AllExpert-AdamW", "AllExpert-S2Ortho", "Expert-OrthoSlot"]:
        keys = per_seed[0][arm].keys()
        summary[arm] = {k: round(sum(r[arm][k] for r in per_seed) / len(seeds), 5) for k in keys}
        s = summary[arm]
        print(
            f"  {arm:18s} | MeanMSE={s['final_mean_mse']:.5f} (init {s['init_mean_mse']:.5f}) | "
            f"R1_forget={s['r1_forgetting']:+.5f} | OOD_drift={s['ood_drift_rms']:.5f} | sel={s['mean_selectivity']}x"
        )

    report = {"elapsed_s": round(time.perf_counter() - t0, 2), "seeds": seeds, "summary": summary}
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved MoE report -> {OUT_JSON} ({report['elapsed_s']}s)")


if __name__ == "__main__":
    main()
