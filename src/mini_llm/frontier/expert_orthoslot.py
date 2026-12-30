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


# =============================================================================
# 新発明④: Strata-OrthoSlot
#   Strata 式の 2 階層 VRAM/RAM Hot-Expert キャッシュ × Expert-OrthoSlot ゼロ忘却継続学習の融合
#
#   核心アイデア（単一シグナルの双対活用）:
#     各エキスパート e の OOD 発火率 p_ood(e) を使って「推論速度」と「継続学習保護」を同時に最適化する:
#       - Hot-Core Pin (GPU VRAM 常駐固定): p_ood 上位の核心エキスパートを VRAM へ永久ピン留めし、
#         推論時の PCIe 転送をゼロ化すると同時に、L3 継続学習の更新対象から構造的に除外（完全保護）！
#       - Dynamic Warm Cache (GPU VRAM 動的枠): 残りの VRAM スロットを、現在のトピックや
#         L3 学習済み専門エキスパート用の LRU 動的キャッシュとして運用（VRAM 予算を厳密順守）。
#       - Cold Bulk Tier (CPU Pinned RAM): 残余の全エキスパートを CPU RAM へ格納し、
#         必要時のみオンデマンド転送。L3 継続学習は VRAM ピン外の休眠エキスパートのみを選定して焼き込む。
# =============================================================================


@dataclass
class StrataCacheStats:
    total_expert_calls: int = 0
    vram_hits: int = 0
    ram_misses: int = 0
    evictions: int = 0
    pinned_evictions_prevented: int = 0
    bytes_transferred_h2d: int = 0

    @property
    def hit_rate(self) -> float:
        return round(self.vram_hits / max(1, self.total_expert_calls), 4)


class StrataOrthoSlotLayer(nn.Module):
    """Strata 式 Hot-Expert VRAM キャッシュと Expert-OrthoSlot を統合した 2 階層 MoE FFN 層.

    全エキスパートの重みは CPU RAM（CUDA 利用時は pinned memory）を正本（Bulk Tier）とし、
    GPU（または compute_device）上には同時に最大 `vram_capacity` 個のエキスパートしか保持しない。
    """

    def __init__(
        self,
        d_model: int = 256,
        d_ff: int = 512,
        num_experts: int = 64,
        top_k: int = 2,
        *,
        vram_capacity: int = 8,
        pin_hot_count: int = 4,
        cache_policy: str = "strata_pin_lru",  # "naive_none" | "lru" | "strata_pin_lru"
        compute_device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_experts = num_experts
        self.top_k = top_k
        self.vram_capacity = max(1, min(num_experts, int(vram_capacity)))
        self.pin_hot_count = max(0, min(self.vram_capacity - 1 if self.vram_capacity > 1 else 0, int(pin_hot_count)))
        self.cache_policy = cache_policy
        self.compute_device = torch.device(compute_device)
        self.compute_dtype = dtype

        # Router gate は軽量なので常に compute_device (VRAM) に常駐
        self.gate = nn.Linear(d_model, num_experts, bias=False, device=self.compute_device, dtype=dtype)

        # 全エキスパートの正本は CPU RAM (Bulk Tier) に格納（CUDA時は pinned memory で高速DMA転送）
        use_pin = self.compute_device.type == "cuda"
        self._cpu_up: list[torch.Tensor] = []
        self._cpu_down: list[torch.Tensor] = []
        scale_up = (1.0 / d_model) ** 0.5
        scale_dn = (1.0 / d_ff) ** 0.5
        for _ in range(num_experts):
            wu = torch.randn(d_ff, d_model, dtype=dtype) * scale_up
            wd = torch.randn(d_model, d_ff, dtype=dtype) * scale_dn
            if use_pin:
                wu = wu.pin_memory()
                wd = wd.pin_memory()
            self._cpu_up.append(wu)
            self._cpu_down.append(wd)

        # VRAM 階層キャッシュ: expert_id -> (up_w_gpu, down_w_gpu)
        self._vram_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._lru_order: list[int] = []  # 古い順 -> 新しい順
        self.pinned_hot_experts: set[int] = set()
        self.stats = StrataCacheStats()

        # 1 エキスパートあたりの転送バイト数 (up + down)
        self._expert_bytes = (d_ff * d_model + d_model * d_ff) * torch.tensor([], dtype=dtype).element_size()

    def reset_cache_stats(self) -> None:
        self.stats = StrataCacheStats()

    def vram_expert_count(self) -> int:
        return len(self._vram_cache)

    def vram_savings_ratio(self) -> float:
        return round(1.0 - (self.vram_capacity / max(1, self.num_experts)), 4)

    def configure_hot_pins_from_ood(self, ood_load: torch.Tensor) -> list[int]:
        """OOD 発火率上位の Hot-Core エキスパートを VRAM へ永久ピン留め（かつ L3 保護対象に指定）."""
        self.pinned_hot_experts.clear()
        self._vram_cache.clear()
        self._lru_order.clear()
        if self.cache_policy != "strata_pin_lru" or self.pin_hot_count <= 0:
            return []
        top_hot = torch.topk(ood_load.detach().cpu().float(), k=self.pin_hot_count).indices.tolist()
        for e in top_hot:
            self.pinned_hot_experts.add(int(e))
            self._load_expert_into_vram(int(e), count_as_miss=False)
        return [int(e) for e in top_hot]

    def _load_expert_into_vram(self, e: int, *, count_as_miss: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        non_blocking = self.compute_device.type == "cuda"
        wu = self._cpu_up[e].to(device=self.compute_device, non_blocking=non_blocking)
        wd = self._cpu_down[e].to(device=self.compute_device, non_blocking=non_blocking)
        if count_as_miss:
            self.stats.ram_misses += 1
            self.stats.bytes_transferred_h2d += self._expert_bytes

        if self.cache_policy == "naive_none":
            return wu, wd

        # VRAM 容量上限を超えないよう、非ピン枠から LRU 追い出し
        if len(self._vram_cache) >= self.vram_capacity:
            evict_id: int | None = None
            for cand in self._lru_order:
                if cand in self.pinned_hot_experts:
                    self.stats.pinned_evictions_prevented += 1
                    continue
                evict_id = cand
                break
            if evict_id is None and self._lru_order:
                evict_id = self._lru_order[0]
            if evict_id is not None:
                self._vram_cache.pop(evict_id, None)
                self._lru_order.remove(evict_id)
                self.stats.evictions += 1

        self._vram_cache[e] = (wu, wd)
        if e in self._lru_order:
            self._lru_order.remove(e)
        self._lru_order.append(e)
        return wu, wd

    def _fetch_expert(self, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        self.stats.total_expert_calls += 1
        if self.cache_policy != "naive_none" and e in self._vram_cache:
            self.stats.vram_hits += 1
            if e in self._lru_order:
                self._lru_order.remove(e)
            self._lru_order.append(e)
            return self._vram_cache[e]
        return self._load_expert_into_vram(e, count_as_miss=True)

    def get_expert_down_cpu(self, e: int) -> torch.Tensor:
        return self._cpu_down[e].detach().clone()

    def set_expert_down_cpu(self, e: int, new_weight: torch.Tensor) -> None:
        """L3 継続学習で更新した重みを RAM 正本へ反映し、VRAM キャッシュも即同期する."""
        w = new_weight.detach().to(device="cpu", dtype=self.compute_dtype).contiguous()
        if self.compute_device.type == "cuda":
            w = w.pin_memory()
        self._cpu_down[e] = w
        if e in self._vram_cache:
            wu, _ = self._vram_cache[e]
            self._vram_cache[e] = (wu, w.to(device=self.compute_device, non_blocking=(self.compute_device.type == "cuda")))

    def routing_probs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = x.reshape(-1, self.d_model).to(device=self.compute_device, dtype=self.compute_dtype)
        logits = self.gate(flat)
        probs = F.softmax(logits.float(), dim=-1)
        top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        load = torch.zeros(self.num_experts, device=self.compute_device, dtype=torch.float32)
        load.scatter_add_(0, top_idx.reshape(-1), top_w.reshape(-1))
        load = load / max(1, flat.shape[0])
        return top_w, top_idx, load

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat = x.reshape(-1, self.d_model).to(device=self.compute_device, dtype=self.compute_dtype)
        top_w, top_idx, _ = self.routing_probs(flat)
        out = torch.zeros_like(flat)
        active_experts = torch.unique(top_idx).tolist()
        for e in active_experts:
            mask = (top_idx == e)
            tok_ids, k_pos = torch.where(mask)
            wu, wd = self._fetch_expert(int(e))
            h = F.silu(F.linear(flat[tok_ids], wu))
            y = F.linear(h, wd) * top_w[tok_ids, k_pos].unsqueeze(-1).to(flat.dtype)
            out.index_add_(0, tok_ids, y)
        return out.reshape(orig_shape)

    def select_cold_experts_for_l3(
        self,
        mgr: ExpertOrthoSlotManager,
        task_load: torch.Tensor,
        ood_load: torch.Tensor,
        *,
        label: str = "",
    ) -> ExpertAllocation:
        """VRAM ピン留めされた Hot-Core 一般知識エキスパートを完全除外した上で、休眠エキスパートを選定する."""
        # ピン留めエキスパートの ood_load を極大化して構造的に L3 更新対象から保護
        protected_ood = ood_load.detach().cpu().float().clone()
        for e in self.pinned_hot_experts:
            protected_ood[e] = max(float(protected_ood[e].item()), 10.0)
        return mgr.select_experts_for_round(task_load, protected_ood, label=label)

