"""Expert-OrthoSlot: Triple-Orthogonal Continual Learning for Sparse Mixture-of-Experts (MoE) LLMs.

Designed for Sparse MoE models such as Qwen4-35B-A3B (256 experts, top-k routing):
  1. Expert-Level Isolation (Router-Guided Expert Allocation):
       Scores every expert e by `selectivity(e) = (p_task(e) + eps) / (p_ood(e) + eps)`
       and prioritizes experts that are (a) active on the new task, (b) QUIET on OOD/general
       knowledge tokens, and (c) NOT yet locked by prior rounds!
  2. Weight-Space Slot Isolation (S^2-AdaptiveOrthoSlot inside chosen experts):
       Applies Adaptive Spectral Gate + coordinate slot locking inside each selected expert's
       `down_proj` matrix.
  3. Activation-Space Null-Space Projection:
       Projects updates orthogonal to prior-round + OOD anchor activations.

Because OOD/general-knowledge tokens rarely route through cold/task-selective experts,
Expert-OrthoSlot adds a structural routing barrier ON TOP of S^2-AdaptiveOrthoSlot!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.frontier.cartridge import (
    apply_s2_orthoslot_transform,
    project_to_nullspace,
    update_orthonormal_basis,
)


@dataclass
class ExpertAllocation:
    round_idx: int
    label: str
    selected_experts: list[int]
    mean_ood_routing_mass: float
    mean_task_routing_mass: float
    selectivity_ratio: float


class SparseMoELayer(nn.Module):
    """実測検証用の標準 Top-K Sparse MoE FFN 層（Qwen4-35B-A3B / Mixtral 互換構造）."""

    def __init__(
        self,
        d_model: int = 256,
        d_ff: int = 256,
        num_experts: int = 16,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.experts_up = nn.ModuleList([nn.Linear(d_model, d_ff, bias=False) for _ in range(num_experts)])
        self.experts_down = nn.ModuleList([nn.Linear(d_ff, d_model, bias=False) for _ in range(num_experts)])

    def routing_probs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (top_k_weights, top_k_indices, mean_expert_load [num_experts])."""
        flat = x.reshape(-1, self.d_model)
        logits = self.gate(flat)
        probs = F.softmax(logits.float(), dim=-1)
        top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        # Actual top-k routed mass per expert
        load = torch.zeros(self.num_experts, device=x.device, dtype=torch.float32)
        load.scatter_add_(0, top_idx.reshape(-1), top_w.reshape(-1))
        load = load / max(1, flat.shape[0])
        return top_w, top_idx, load

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat = x.reshape(-1, self.d_model)
        top_w, top_idx, _ = self.routing_probs(flat)
        out = torch.zeros_like(flat)
        for e in range(self.num_experts):
            mask = (top_idx == e)
            if not mask.any():
                continue
            tok_ids, k_pos = torch.where(mask)
            h = F.silu(self.experts_up[e](flat[tok_ids]))
            y = self.experts_down[e](h) * top_w[tok_ids, k_pos].unsqueeze(-1).to(flat.dtype)
            out.index_add_(0, tok_ids, y)
        return out.reshape(orig_shape)


class ExpertOrthoSlotManager:
    """Sparse MoE 向けの三重直交継続学習マネージャ（Expert 分離 × S^2-AdaptiveOrthoSlot × Null-Space）."""

    def __init__(
        self,
        num_experts: int,
        expert_down_shape: tuple[int, int],
        *,
        experts_per_round: int = 2,
        keep_frac: float = 0.20,
        iso_gain: float = 0.85,
        drop_top_svd: int = 1,
        adaptive_spectral_gate: bool = True,
        ood_penalty_power: float = 1.5,
    ) -> None:
        self.num_experts = num_experts
        self.expert_down_shape = expert_down_shape
        self.experts_per_round = max(1, experts_per_round)
        self.keep_frac = keep_frac
        self.iso_gain = iso_gain
        self.drop_top_svd = drop_top_svd
        self.adaptive_spectral_gate = adaptive_spectral_gate
        self.ood_penalty_power = ood_penalty_power

        self.round_count = 0
        self.expert_use_counts: list[int] = [0] * num_experts
        self.frozen_masks: dict[int, torch.Tensor] = {
            e: torch.zeros(expert_down_shape, dtype=torch.bool) for e in range(num_experts)
        }
        self.null_bases: dict[int, torch.Tensor | None] = {e: None for e in range(num_experts)}
        self.ood_anchor_bases: dict[int, torch.Tensor | None] = {e: None for e in range(num_experts)}
        self.allocations: list[ExpertAllocation] = []

    @classmethod
    def for_qwen4_35b_moe(cls, experts_per_round: int = 8) -> ExpertOrthoSlotManager:
        """Qwen4-35B-A3B（256 experts）向けの既定プリセット（最大32ラウンド完全非重複割当が可能）."""
        return cls(
            num_experts=256,
            expert_down_shape=(2048, 512),
            experts_per_round=experts_per_round,
            keep_frac=0.15,
            iso_gain=0.85,
            drop_top_svd=2,
            adaptive_spectral_gate=True,
        )

    def select_experts_for_round(
        self,
        task_load: torch.Tensor,
        ood_load: torch.Tensor,
        *,
        label: str = "",
        eps: float = 1e-4,
    ) -> ExpertAllocation:
        """タスク活性が高く・OOD 発火率が低く・過去ラウンド未使用のエキスパートを自動選定する."""
        t_l = task_load.detach().cpu().float()
        o_l = ood_load.detach().cpu().float()

        scored: list[tuple[float, int]] = []
        for e in range(self.num_experts):
            # Prefer unused experts strongly (disjoint expert sharding across rounds!)
            reuse_penalty = 1.0 / (1.0 + 10.0 * self.expert_use_counts[e])
            selectivity = (float(t_l[e].item()) + eps) / ((float(o_l[e].item()) + eps) ** self.ood_penalty_power)
            scored.append((selectivity * reuse_penalty, e))

        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = [e for _, e in scored[: self.experts_per_round]]
        for e in chosen:
            self.expert_use_counts[e] += 1

        self.round_count += 1
        mean_t = float(t_l[chosen].mean().item())
        mean_o = float(o_l[chosen].mean().item())
        alloc = ExpertAllocation(
            round_idx=self.round_count,
            label=label or f"R{self.round_count}",
            selected_experts=chosen,
            mean_ood_routing_mass=round(mean_o, 5),
            mean_task_routing_mass=round(mean_t, 5),
            selectivity_ratio=round((mean_t + eps) / (mean_o + eps), 2),
        )
        self.allocations.append(alloc)
        return alloc

    def commit_expert_deltas(
        self,
        raw_expert_deltas: dict[int, torch.Tensor],
        *,
        expert_activations: dict[int, torch.Tensor] | None = None,
    ) -> tuple[dict[int, torch.Tensor], dict[str, float]]:
        """選定エキスパートの生差分へ S^2-AdaptiveOrthoSlot を適用し、座標凍結＆Null-Space更新する."""
        str_deltas = {str(e): d for e, d in raw_expert_deltas.items()}
        str_frozen = {str(e): self.frozen_masks[e] for e in raw_expert_deltas}
        str_null = {str(e): self.null_bases[e] for e in raw_expert_deltas}
        str_ood = {str(e): self.ood_anchor_bases[e] for e in raw_expert_deltas}

        t_deltas, chosen_masks, stats = apply_s2_orthoslot_transform(
            str_deltas,
            frozen_masks=str_frozen,
            null_bases=str_null,
            ood_anchor_bases=str_ood,
            drop_top_svd=self.drop_top_svd,
            keep_frac=self.keep_frac,
            iso_gain=self.iso_gain,
            adaptive_spectral_gate=self.adaptive_spectral_gate,
            gate_tau_low=0.18,
            gate_tau_high=0.30,
            gate_max_alpha=0.90,
        )
        out: dict[int, torch.Tensor] = {}
        for e in raw_expert_deltas:
            se = str(e)
            out[e] = t_deltas[se]
            self.frozen_masks[e] |= chosen_masks[se]
            if expert_activations is not None and e in expert_activations and expert_activations[e].numel() > 0:
                self.null_bases[e] = update_orthonormal_basis(
                    self.null_bases[e], expert_activations[e], rank_per_round=16, max_rank=64
                )
        return out, stats
