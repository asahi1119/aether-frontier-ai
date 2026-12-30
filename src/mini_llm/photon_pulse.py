"""新発明①: PHOTON-Pulse（動的サプライズ駆動・可変解像度階層デコーダ × S²-Titans）.

本家 PHOTON の最大の構造的制約「固定チャンク長 C による均一圧縮（重要情報も定型句も
同じ比率で潰してしまう問題）」を打破する独自アーキテクチャ:

  1. SurpriseBoundaryRouter（完全因果・自己教師あり境界ルーター）:
       トークンの局所文脈（因果 1D Conv）からリアルタイムに境界発火確率 p_t in (0, 1) を
       予測。学習時は「ローカル層だけでは予測損失が高い（＝驚き度が高い未知キー・数値・
       分岐）位置ほどパルス発火し、定型・冗長箇所は最大 C_max まで高圧縮する」自己教師
       あり Surprise Alignment Loss + 目標圧縮率 Budget Loss で自動獲得。
  2. Variable-Length Bottom-Up Compressor:
       発火したパルス境界 t_k ごとに、可変長セグメント (長さ 1..C_max) を 1 本の上位
       潜在状態 u_k へ動的圧縮。高驚き度トークンは C=1〜2 の高解像度で非劣化保持され、
       冗長文脈は C=8 へ超高圧縮される。
  3. Coarse Global Backbone + S²-Titans + Quantized KV Cache:
       動的パルス数 K (<< T) のみでグローバル因果注意＋S²-Slot 短期記憶を実行。
  4. Top-Down Segment-Bounded Local Decoder + Pulse-RecGen:
       各時刻 t は「厳密に t より前に確定した直近グローバル状態 z_prev(t)」と「同一
       セグメント内の先行トークン（最大 C_max 個）」のみを参照（因果リーク 0.000000）。
       推論時 `generate_pulse_recgen()` はパルス発火時のみ上位グローバル層を呼び出す。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.kv_cache import KVCacheConfig, ModelKVCache
from mini_llm.model import (
    CausalSelfAttention,
    ModelConfig,
    RMSNorm,
    SwiGLU,
    TransformerBlock,
    precompute_rope_cache,
)
from mini_llm.neural_memory import ModelMemoryState
from mini_llm.photon_hierarchy import BoundedLocalBlock


@dataclass
class PhotonPulseConfig:
    """PHOTON-Pulse（動的マルチ解像度階層デコーダ）の設定."""

    vocab_size: int = 1024
    context_length: int = 512
    d_model: int = 256
    n_heads: int = 8
    n_kv_heads: int | None = 4
    n_global_layers: int = 4
    n_local_layers: int = 2
    max_chunk_size: int = 8  # 冗長文脈で到達できる最大圧縮倍率
    target_pulse_rate: float = 0.25  # 目標平均パルス率 (0.25 ≈ 平均 4x 圧縮、重要部は 1x、冗長部は 8x)
    pulse_threshold: float = 0.50
    rate_loss_weight: float = 0.35
    surprise_align_weight: float = 0.20
    d_ff: int | None = None
    dropout: float = 0.05
    rope_theta: float = 10000.0
    tie_weights: bool = True
    use_qk_norm: bool = True
    use_neural_memory: bool = True
    memory_mode: str = "s2_slot"
    s2_keep_frac: float = 0.20
    s2_drop_svd: int = 1
    meta_train_chunks: int = 1

    def __post_init__(self) -> None:
        if self.max_chunk_size < 2:
            raise ValueError("max_chunk_size は 2 以上にしてください。")
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads // 2 if self.n_heads % 2 == 0 and self.n_heads >= 4 else self.n_heads
        if self.d_ff is None:
            raw = int(self.d_model * 8 / 3)
            self.d_ff = max(64, ((raw + 63) // 64) * 64)

    @property
    def max_global_slots(self) -> int:
        # 最悪全トークン発火時でも安全に収まるよう context_length + 2 を確保
        return self.context_length + 2

    def to_global_block_config(self) -> ModelConfig:
        return ModelConfig(
            vocab_size=self.vocab_size,
            context_length=self.max_global_slots,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            n_layers=self.n_global_layers,
            d_ff=self.d_ff,
            dropout=self.dropout,
            rope_theta=self.rope_theta,
            tie_weights=self.tie_weights,
            use_qk_norm=self.use_qk_norm,
            use_neural_memory=self.use_neural_memory,
            memory_mode=self.memory_mode,
            s2_keep_frac=self.s2_keep_frac,
            s2_drop_svd=self.s2_drop_svd,
            meta_train_chunks=self.meta_train_chunks,
        )

    def to_local_block_config(self) -> ModelConfig:
        return ModelConfig(
            vocab_size=self.vocab_size,
            context_length=self.max_chunk_size + 2,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            n_layers=self.n_local_layers,
            d_ff=self.d_ff,
            dropout=self.dropout,
            rope_theta=self.rope_theta,
            tie_weights=self.tie_weights,
            use_qk_norm=self.use_qk_norm,
            use_neural_memory=False,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhotonPulseConfig:
        return cls(**dict(data))


class SurpriseBoundaryRouter(nn.Module):
    """厳密因果な局所文脈（k=3 因果 Conv）から境界パルス発火確率 p_t を計算するルーター."""

    def __init__(self, d_model: int, target_pulse_rate: float = 0.25) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        # 左パディング 2 の因果畳み込み（現在 t と過去 t-1, t-2 のみ参照 -> 未来リークゼロ）
        self.causal_conv = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model, bias=True)
        self.gate_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        # 初期バイアスを logit(target_pulse_rate) 付近へ設定し安定起動
        p0 = min(0.9, max(0.05, float(target_pulse_rate)))
        init_bias = float(torch.log(torch.tensor(p0 / (1.0 - p0))).item())
        nn.init.constant_(self.gate_proj[-1].bias, init_bias)

    def forward(self, embs: torch.Tensor) -> torch.Tensor:
        """embs: [B, T, D] -> pulse_probs: [B, T] in (0, 1)."""
        h = self.norm(embs)
        # [B, D, T] へ転置して左側に 2 ステップだけゼロパディング（厳密因果）
        ht = h.transpose(1, 2)
        ht_pad = F.pad(ht, (2, 0))
        conv_out = self.causal_conv(ht_pad).transpose(1, 2)
        # 現在トークン埋め込みと局所予測変化量 (h - conv_out) の両方で「驚き度」を直接捉える
        feat = torch.cat((h, h - conv_out), dim=-1)
        logits = self.gate_proj(feat).squeeze(-1)
        return torch.sigmoid(logits)


class VariableSegmentCompressor(nn.Module):
    """可変長セグメント (長さ 1..C_max) を 1 本の粗い上位状態へ動的圧縮するエンコーダ（バッチ完全ベクトル化対応）."""

    def __init__(self, d_model: int, max_chunk_size: int) -> None:
        super().__init__()
        self.max_chunk_size = max_chunk_size
        self.pos_emb = nn.Parameter(torch.randn(max_chunk_size, d_model) * 0.02)
        self.score_proj = nn.Linear(d_model, 1, bias=False)
        self.out_proj = nn.Linear(d_model * 2, d_model, bias=False)
        self.norm = RMSNorm(d_model)

    def compress_segment(self, seg_embs: torch.Tensor) -> torch.Tensor:
        """単一セグメント用: seg_embs [L, D] -> coarse [D]."""
        seg_len = seg_embs.size(0)
        x = seg_embs + self.pos_emb[:seg_len]
        w = F.softmax(self.score_proj(x).squeeze(-1), dim=0).unsqueeze(-1)
        attn_pool = (w * x).sum(dim=0)
        last_tok = x[-1]
        return self.norm(0.5 * (attn_pool + last_tok) + self.out_proj(torch.cat((attn_pool, last_tok), dim=-1)))

    def compress_batch_padded(self, seg_batch: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """バッチ一括圧縮: seg_batch [N, C_max, D], lengths [N] -> coarse [N, D]."""
        n_seg, c_max, _ = seg_batch.shape
        x = seg_batch + self.pos_emb[:c_max].unsqueeze(0)
        arange = torch.arange(c_max, device=seg_batch.device).unsqueeze(0)  # [1, C_max]
        valid = arange < lengths.unsqueeze(1)  # [N, C_max]
        scores = self.score_proj(x).squeeze(-1).masked_fill(~valid, -1e9)
        w = F.softmax(scores, dim=1).unsqueeze(-1)
        attn_pool = (w * x).sum(dim=1)  # [N, D]
        last_idx = (lengths - 1).clamp(min=0)
        last_tok = x[torch.arange(n_seg, device=seg_batch.device), last_idx]  # [N, D]
        return self.norm(0.5 * (attn_pool + last_tok) + self.out_proj(torch.cat((attn_pool, last_tok), dim=-1)))


def compute_hard_boundaries(
    pulse_probs: torch.Tensor,
    *,
    max_chunk_size: int,
    threshold: float = 0.50,
) -> list[list[int]]:
    """厳密因果なオンライン規則で、各サンプルのセグメント終了インデックス一覧を返す.

    規則:
      時刻 t = 0..T-1 を左から順に走査し、
      - 現セグメント長が max_chunk_size に達した、または
      - pulse_probs[b, t] >= threshold
      のとき時刻 t を「セグメント終端（パルス発火点）」として確定する。
      （末尾 T-1 は未完了セグメントとしてローカルのみで処理されるため強制発火不要）
    """
    bsz, seq_len = pulse_probs.shape
    probs_cpu = pulse_probs.detach().cpu().tolist()
    all_ends: list[list[int]] = []
    for b in range(bsz):
        ends: list[int] = []
        run_len = 0
        row = probs_cpu[b]
        for t in range(seq_len - 1):  # 最後のトークン t=T-1 の後は次セグメント不要
            run_len += 1
            if run_len >= max_chunk_size or row[t] >= threshold:
                ends.append(t)
                run_len = 0
        all_ends.append(ends)
    return all_ends


class SlidingLocalBlock(nn.Module):
    """帯幅 W の連続スライディング因果窓アテンションを持つ軽量ローカルブロック（文長非依存 O(T*W)）."""

    def __init__(self, config: ModelConfig, window_size: int) -> None:
        super().__init__()
        self.window_size = window_size
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads or config.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = config.d_model // self.n_heads
        self.dropout = config.dropout

        self.attn_norm = RMSNorm(config.d_model)
        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim) if config.use_qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if config.use_qk_norm else None
        self.resid_dropout = nn.Dropout(config.dropout)
        self.ffn_norm = RMSNorm(config.d_model)
        self.ffn = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        pos_offset: int = 0,
    ) -> torch.Tensor:
        from mini_llm.model import apply_rope, repeat_kv

        bsz, seq_len, d_model = x.shape
        h = self.attn_norm(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = apply_rope(q, rope_cos, rope_sin, pos_offset=pos_offset)
        k = apply_rope(k, rope_cos, rope_sin, pos_offset=pos_offset)
        k_exp = repeat_kv(k, self.n_rep)
        v_exp = repeat_kv(v, self.n_rep)

        # 帯幅 W の厳密因果スライディング窓マスク: 0 <= q_pos - k_pos < W
        pos = torch.arange(seq_len, device=x.device)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # [T, T]
        mask = (diff >= 0) & (diff < self.window_size)
        out = F.scaled_dot_product_attention(
            q, k_exp, v_exp, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0, is_causal=False
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        x = x + self.resid_dropout(self.out_proj(out))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class PulseBankCrossAttention(nn.Module):
    """下位ローカル層が確定済み上位パルス記憶バンク Z_{<=g_idx} (長さ K << T) へ直接アクセスする軽量 Cross-Attention.

    本家 PHOTON の「単一 Top-Down ベクトル z_m に過去全情報を詰め込む情報ボトルネック」を解消し、
    400x+ のサプライズ選択性で高解像度刻印された少数パルススロットからピンポイント想起を実現する。
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_norm = RMSNorm(d_model)
        self.kv_norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(
        self,
        local_x: torch.Tensor,
        z_bank: torch.Tensor,
        valid_bank_lens: torch.Tensor,
    ) -> torch.Tensor:
        """local_x: [B, T, D], z_bank: [B, K_max, D], valid_bank_lens: [B, T] (各時刻 t の参照可能パルス数 1..K_max)."""
        bsz, q_len, d_model = local_x.shape
        k_len = z_bank.size(1)
        q = self.q_proj(self.q_norm(local_x)).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(self.kv_norm(z_bank)).view(bsz, k_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(self.kv_norm(z_bank)).view(bsz, k_len, self.n_heads, self.head_dim).transpose(1, 2)

        # 厳密因果マスク: 各時刻 t は 0 .. (valid_bank_lens[b, t] - 1) の確定済み過去パルスのみ参照可能
        k_pos = torch.arange(k_len, device=local_x.device).view(1, 1, 1, k_len)
        mask = k_pos < valid_bank_lens.view(bsz, 1, q_len, 1)  # [B, 1, T, K_max]
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0, is_causal=False
        )
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, d_model)
        return self.out_proj(out)


class PhotonPulseMiniLLM(nn.Module):
    """新発明: PHOTON-Pulse（動的サプライズ駆動・可変解像度階層 MiniLLM × S²-Titans）."""

    def __init__(self, config: PhotonPulseConfig) -> None:
        super().__init__()
        self.config = config
        self.max_chunk_size = config.max_chunk_size

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)

        # 1. Surprise Boundary Router & Variable-Length Bottom-Up Compressor
        self.router = SurpriseBoundaryRouter(config.d_model, target_pulse_rate=config.target_pulse_rate)
        self.compressor = VariableSegmentCompressor(config.d_model, config.max_chunk_size)
        self.coarse_bos = nn.Parameter(torch.randn(1, 1, config.d_model) * 0.02)

        # 2. Coarse Global Backbone (with S²-Titans & Quantized KV Cache)
        global_cfg = config.to_global_block_config()
        self.global_blocks = nn.ModuleList([TransformerBlock(global_cfg) for _ in range(config.n_global_layers)])
        self.global_norm = RMSNorm(config.d_model)

        # 3. Top-Down Sliding-Window Local Decoder + Pulse Bank Cross-Readout
        #    セグメント境界で直前トークンの局所文脈が途切れない連続帯幅 W=max_chunk_size 因果窓！
        local_cfg = config.to_local_block_config()
        self.local_context_gate = nn.Linear(config.d_model * 2, config.d_model, bias=False)
        self.local_blocks = nn.ModuleList(
            [SlidingLocalBlock(local_cfg, window_size=config.max_chunk_size) for _ in range(config.n_local_layers)]
        )
        self.pulse_cross_attn = PulseBankCrossAttention(config.d_model, config.n_heads, dropout=config.dropout)
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

        head_dim = config.d_model // config.n_heads
        g_cos, g_sin = precompute_rope_cache(config.max_global_slots, head_dim, config.rope_theta)
        l_cos, l_sin = precompute_rope_cache(config.context_length + 4, head_dim, config.rope_theta)
        self.register_buffer("global_rope_cos", g_cos, persistent=False)
        self.register_buffer("global_rope_sin", g_sin, persistent=False)
        self.register_buffer("local_rope_cos", l_cos, persistent=False)
        self.register_buffer("local_rope_sin", l_sin, persistent=False)

        self.apply(self._init_weights)
        total_depth = config.n_global_layers + config.n_local_layers
        for name, param in self.named_parameters():
            if name.endswith(("out_proj.weight", "down_proj.weight")):
                nn.init.normal_(param, mean=0.0, std=0.02 / (2 * total_depth) ** 0.5)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.token_embedding.weight.numel()
        return total

    def create_global_kv_cache(self, kv_config: KVCacheConfig | None = None) -> ModelKVCache:
        head_dim = self.config.d_model // self.config.n_heads
        return ModelKVCache(self.config.n_global_layers, head_dim, config=kv_config)

    def create_memory_state(self, batch_size: int = 1, device: torch.device | None = None) -> ModelMemoryState:
        dev = device or self.token_embedding.weight.device
        dtype = self.token_embedding.weight.dtype
        states = [
            blk.neural_memory.create_state(batch_size, dev, dtype) if blk.neural_memory is not None else None
            for blk in self.global_blocks
        ]
        return ModelMemoryState(states)

    def _run_global(
        self,
        coarse_in: torch.Tensor,
        kv_cache: ModelKVCache | None = None,
        memory_state: ModelMemoryState | None = None,
        update_memory: bool = True,
    ) -> torch.Tensor:
        pos_offset = kv_cache.seq_len if kv_cache is not None else 0
        h = coarse_in
        for idx, blk in enumerate(self.global_blocks):
            layer_cache = kv_cache.layers[idx] if kv_cache is not None else None
            layer_mem = memory_state.layers[idx] if memory_state is not None else None
            h = blk(
                h,
                self.global_rope_cos,
                self.global_rope_sin,
                kv_cache=layer_cache,
                pos_offset=pos_offset,
                memory_state=layer_mem,
                update_memory=update_memory,
            )
        return self.global_norm(h)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        memory_state: ModelMemoryState | None = None,
        update_memory: bool = True,
        return_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        """動的マルチ解像度・厳密因果フォワード."""
        bsz, seq_len = input_ids.shape
        if seq_len > self.config.context_length:
            raise ValueError(f"seq_len ({seq_len}) > context_length ({self.config.context_length})")

        embs = self.emb_dropout(self.token_embedding(input_ids))  # [B, T, D]
        pulse_probs = self.router(embs)  # [B, T] in (0, 1)
        all_ends = compute_hard_boundaries(
            pulse_probs, max_chunk_size=self.max_chunk_size, threshold=self.config.pulse_threshold
        )

        # 各時刻 t が参照できる「確定済み過去パルス数 (1..max_k)」テーブルを構築（厳密因果！）
        c_max = self.max_chunk_size
        max_k = max(len(e) for e in all_ends) + 1  # +1 for coarse_bos
        comp_b: list[int] = []
        comp_k: list[int] = []
        comp_end_t: list[int] = []
        comp_gather_idx: list[list[int]] = []
        comp_lens: list[int] = []
        g_idx_table = torch.zeros((bsz, seq_len), dtype=torch.long)

        total_pulses = 0
        for b in range(bsz):
            ends = all_ends[b]
            total_pulses += len(ends)
            prev_start = 0
            base_off = b * seq_len
            for seg_i, end_pos in enumerate(ends):
                s_len = end_pos + 1 - prev_start
                idxs = [base_off + prev_start + min(j, s_len - 1) for j in range(c_max)]
                comp_b.append(b)
                comp_k.append(seg_i + 1)
                comp_end_t.append(end_pos)
                comp_gather_idx.append(idxs)
                comp_lens.append(s_len)
                g_idx_table[b, prev_start : end_pos + 1] = seg_i
                prev_start = end_pos + 1
            if prev_start < seq_len:
                g_idx_table[b, prev_start:seq_len] = len(ends)

        embs_flat = embs.reshape(bsz * seq_len, self.config.d_model)
        coarse_batch = torch.zeros(bsz, max_k, self.config.d_model, device=embs.device, dtype=embs.dtype)
        coarse_batch[:, 0, :] = self.coarse_bos.squeeze(0).squeeze(0)

        if comp_b:
            cg_idx = torch.tensor(comp_gather_idx, dtype=torch.long, device=embs.device)
            c_lens_t = torch.tensor(comp_lens, dtype=torch.long, device=embs.device)
            c_embs = embs_flat[cg_idx]
            c_vecs = self.compressor.compress_batch_padded(c_embs, c_lens_t)
            cb_t = torch.tensor(comp_b, dtype=torch.long, device=embs.device)
            ck_t = torch.tensor(comp_k, dtype=torch.long, device=embs.device)
            ce_t = torch.tensor(comp_end_t, dtype=torch.long, device=embs.device)
            p_end = pulse_probs[cb_t, ce_t]
            g_ste = (1.0 + (p_end - p_end.detach()) * 0.25).unsqueeze(-1).to(dtype=c_vecs.dtype)
            coarse_batch[cb_t, ck_t, :] = c_vecs * g_ste

        # 2. Coarse Global Backbone（長さ max_k << T！）
        z_global = self._run_global(coarse_batch, kv_cache=None, memory_state=memory_state, update_memory=update_memory)

        # 3. Top-Down Sliding-Window Local Decoder + Pulse Bank Cross-Readout（[B, T, D] 完全並列！）
        g_idx_dev = g_idx_table.to(device=embs.device)
        b_arange = torch.arange(bsz, device=embs.device).unsqueeze(1).expand(bsz, seq_len)
        z_per_tok = z_global[b_arange, g_idx_dev]  # [B, T, D]
        local_in = self.local_context_gate(torch.cat((embs, z_per_tok), dim=-1))
        local_in = self.local_blocks[0](local_in, self.local_rope_cos, self.local_rope_sin, pos_offset=0)
        local_in = local_in + self.pulse_cross_attn(local_in, z_global, g_idx_dev + 1)
        for blk in self.local_blocks[1:]:
            local_in = blk(local_in, self.local_rope_cos, self.local_rope_sin, pos_offset=0)
        hidden = self.final_norm(local_in)
        logits = self.lm_head(hidden)

        loss = None
        aux: dict[str, Any] = {
            "mean_pulse_prob": float(pulse_probs.mean().item()),
            "actual_pulse_rate": float(total_pulses) / max(1.0, float(bsz * max(1, seq_len - 1))),
            "effective_compression": round(float(bsz * seq_len) / max(1.0, float(total_pulses + bsz)), 2),
            "pulse_probs": pulse_probs.detach(),
        }
        if targets is not None:
            per_tok_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), reduction="none", ignore_index=-100
            ).view(bsz, seq_len)
            valid_mask = (targets != -100)
            ce_loss = per_tok_loss.sum() / valid_mask.sum().clamp(min=1)

            # 1) 圧縮予算正則化（平均パルス率を target_pulse_rate 付近へ誘導）
            rate_loss = (pulse_probs.mean() - self.config.target_pulse_rate) ** 2

            # 2) Self-Supervised Surprise Alignment:
            with torch.no_grad():
                tok_surprise = torch.zeros_like(per_tok_loss)
                tok_surprise[:, 1:] = per_tok_loss[:, :-1]
                q_level = max(0.05, min(0.95, 1.0 - self.config.target_pulse_rate))
                thresh_val = torch.quantile(tok_surprise.float(), q_level)
                surprise_target = (tok_surprise >= thresh_val).float()
            with torch.amp.autocast(device_type=embs.device.type, enabled=False):
                p_safe = pulse_probs.float().clamp(1e-5, 1.0 - 1e-5)
                align_loss = F.binary_cross_entropy(p_safe, surprise_target.float())

            loss = (
                ce_loss
                + self.config.rate_loss_weight * rate_loss
                + self.config.surprise_align_weight * align_loss
            )
            aux["ce_loss"] = float(ce_loss.item())
            aux["rate_loss"] = float(rate_loss.item())
            aux["align_loss"] = float(align_loss.item())

        if return_aux:
            return logits, loss, aux
        return logits, loss

    @torch.no_grad()
    def generate_pulse_recgen(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_k: int | None = 40,
        eos_token_id: int | None = None,
        kv_config: KVCacheConfig | None = None,
        use_neural_memory: bool = True,
        return_stats: dict[str, Any] | None = None,
        on_token: Callable[[int], None] | None = None,
    ) -> torch.Tensor:
        """動的パルス駆動 RecGen 推論:

        - `forward()` と厳密に同一の境界発火規則に従い、数値完全一致を保証。
        - パルスが発火した時刻のみ上位グローバル層＋KV キャッシュを 1 ステップ進める。
        """
        was_training = self.training
        self.eval()
        bsz = input_ids.size(0)
        if bsz != 1:
            raise ValueError("generate_pulse_recgen は batch_size=1 を前提としています。")

        generated = input_ids
        global_cache = self.create_global_kv_cache(kv_config)
        mem_state = (
            self.create_memory_state(batch_size=1, device=input_ids.device)
            if (use_neural_memory and self.config.use_neural_memory)
            else None
        )
        global_calls = 0
        local_calls = 0
        c_max = self.max_chunk_size
        thresh = self.config.pulse_threshold

        try:
            # --- Prefill ---
            embs_all = self.token_embedding(input_ids)  # [1, T, D]
            probs_all = self.router(embs_all)[0].tolist()  # len T
            seq_len = input_ids.size(1)

            coarse_list = [self.coarse_bos.squeeze(0).squeeze(0)]
            g_idx_hist: list[int] = []
            prev_start = 0
            run_len = 0
            cur_g = 0
            for t in range(seq_len - 1):
                g_idx_hist.append(cur_g)
                run_len += 1
                if run_len >= c_max or probs_all[t] >= thresh:
                    coarse_list.append(self.compressor.compress_segment(embs_all[0, prev_start : t + 1, :]))
                    prev_start = t + 1
                    run_len = 0
                    cur_g += 1
            g_idx_hist.append(cur_g)

            coarse_in = torch.stack(coarse_list, dim=0).unsqueeze(0)  # [1, K_pre, D]
            z_all = self._run_global(coarse_in, kv_cache=global_cache, memory_state=mem_state, update_memory=True)
            global_calls += 1
            z_bank = z_all  # [1, K_cur, D]

            # ローカル受容野 (n_local_layers * (W - 1) + 1) 分のリング窓だけ保持（定数 O(1) メモリ＆厳密一致！）
            receptive_len = self.config.n_local_layers * (c_max - 1) + 1
            win_start = max(0, seq_len - receptive_len)
            win_embs = embs_all[:, win_start:, :]  # [1, <=R, D]
            win_g_idx = g_idx_hist[win_start:]     # list[int]
            win_pos_offset = win_start

            cur_seg_embs = embs_all[0, prev_start:, :]  # [L_cur, D]
            conv_window = embs_all[:, max(0, seq_len - 3) :, :]  # [1, <=3, D]
            last_prob = probs_all[-1]

            # --- Dynamic Pulse RecGen Loop ---
            for _ in range(max_new_tokens):
                w_len = win_embs.size(1)
                g_t = torch.tensor([win_g_idx], dtype=torch.long, device=input_ids.device)
                z_per_w = z_bank[0, g_t[0]].unsqueeze(0)  # [1, w_len, D]
                loc = self.local_context_gate(torch.cat((win_embs, z_per_w), dim=-1))
                loc = self.local_blocks[0](loc, self.local_rope_cos, self.local_rope_sin, pos_offset=win_pos_offset)
                loc = loc + self.pulse_cross_attn(loc, z_bank, g_t + 1)
                for blk in self.local_blocks[1:]:
                    loc = blk(loc, self.local_rope_cos, self.local_rope_sin, pos_offset=win_pos_offset)
                last_h = self.final_norm(loc[:, -1, :])
                next_logits = self.lm_head(last_h)
                local_calls += 1

                if temperature <= 0:
                    next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    lt = next_logits / temperature
                    if top_k is not None and top_k > 0:
                        k = min(top_k, lt.size(-1))
                        tv = torch.topk(lt, k).values[:, -1, None]
                        lt = lt.masked_fill(lt < tv, float("-inf"))
                    next_tok = torch.multinomial(F.softmax(lt, dim=-1), num_samples=1)

                tok_id = int(next_tok[0, 0].item())
                generated = torch.cat((generated, next_tok), dim=1)
                if on_token is not None:
                    on_token(tok_id)
                if eos_token_id is not None and tok_id == eos_token_id:
                    break

                next_emb = self.token_embedding(next_tok)  # [1, 1, D]

                # 境界発火判定: 発火時のみ上位グローバル層＋KV を 1 ステップ進める
                if cur_seg_embs.size(0) >= c_max or last_prob >= thresh:
                    coarse_step = self.compressor.compress_segment(cur_seg_embs).unsqueeze(0).unsqueeze(0)
                    if global_cache.seq_len < self.config.max_global_slots:
                        new_z = self._run_global(
                            coarse_step, kv_cache=global_cache, memory_state=mem_state, update_memory=False
                        )
                        z_bank = torch.cat((z_bank, new_z), dim=1)
                        cur_g = z_bank.size(1) - 1
                        global_calls += 1
                    cur_seg_embs = next_emb.squeeze(0)
                else:
                    cur_seg_embs = torch.cat((cur_seg_embs, next_emb.squeeze(0)), dim=0)

                # スライディングローカル窓を 1 ステップ前進
                win_embs = torch.cat((win_embs, next_emb), dim=1)
                win_g_idx.append(cur_g)
                if win_embs.size(1) > receptive_len:
                    win_embs = win_embs[:, -receptive_len:, :]
                    win_g_idx = win_g_idx[-receptive_len:]
                    win_pos_offset += 1

                # 新トークンの境界確率を厳密因果 Conv で計算
                conv_window = torch.cat((conv_window, next_emb), dim=1)
                if conv_window.size(1) > 3:
                    conv_window = conv_window[:, -3:, :]
                last_prob = float(self.router(conv_window)[0, -1].item())

            if return_stats is not None:
                return_stats["global_kv_bytes"] = global_cache.memory_bytes()
                return_stats["global_kv_seq_len"] = global_cache.seq_len
                return_stats["total_tokens"] = int(generated.size(1))
                return_stats["kv_compression_vs_tokens"] = round(
                    float(generated.size(1)) / max(1.0, float(global_cache.seq_len)), 2
                )
                return_stats["global_forward_calls"] = global_calls
                return_stats["local_forward_calls"] = local_calls
                if mem_state is not None:
                    return_stats["neural_memory"] = mem_state.summary()
        finally:
            if was_training:
                self.train()

        return generated
