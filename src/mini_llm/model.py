"""ゼロから実装するモダン小型LLM（Decoder-only Transformer — PHOTON Edition）.

現代のLLMと PHOTON 研究のノウハウを反映したアーキテクチャ:
- RMSNorm（LayerNorm より軽量・安定な正規化）
- QK-Norm（Query / Key への RMSNorm — 外れ値を抑え、4bit KV 量子化への耐性を高める）
- Grouped-Query Attention（GQA: KV ヘッドを共有し、KV キャッシュを最初から省メモリ化）
- RoPE（Rotary Position Embedding: 回転位置埋め込み・KV キャッシュのオフセット位置対応）
- SwiGLU Feed-Forward Network（ゲート付き活性化関数）
- Weight Tying（入力埋め込み層と出力層の重み共有）
- 量子化 KV キャッシュ統合（f16 / q8_0 / q4_0 + Walsh-Hadamard 回転 + Attention Sink 保護）
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.frontier_theories import EngramConditionalMemory, ManifoldHyperConnection
from mini_llm.kv_cache import KVCacheConfig, LayerKVCache, ModelKVCache
from mini_llm.neural_memory import LayerMemoryState, ModelMemoryState, NeuralMemory


@dataclass
class ModelConfig:
    """モデルのハイパーパラメータ設定."""

    vocab_size: int = 1024
    context_length: int = 256
    d_model: int = 256
    n_heads: int = 8
    n_kv_heads: int | None = None  # GQA 用（None の場合は n_heads // 2 を既定とし省メモリ化）
    n_layers: int = 6
    d_ff: int | None = None
    dropout: float = 0.1
    rope_theta: float = 10000.0
    tie_weights: bool = True
    use_qk_norm: bool = True  # PHOTON 研究知見: QK-Norm で外れ値を抑え KV 量子化に強くする
    use_neural_memory: bool = True  # Titans / TTT 知見: 推論時に驚き度で重み更新する長期記憶層
    memory_mode: str = "dense"  # "dense" | "s2_sparse" | "s2_ternary" | "s2_slot"
    s2_keep_frac: float = 0.20
    s2_drop_svd: int = 1
    meta_train_chunks: int = 4  # >1 のとき事前学習中にも因果チャンク単位で Titans メタ記憶学習（k/v/gate 全学習）を実施
    recurrent_steps: int = 1  # Recurrent Depth 知見: >1 のとき中核ブロックを潜在空間で重み共有ループ反復
    # Aether v4.0 最先端理論フラグ（既存チェックポイントと 100% 後方互換）
    use_mhc: bool = False  # DeepSeek mHC: Birkhoff 多面体制約マルチストリーム残差
    mhc_streams: int = 4
    use_engram: bool = False  # DeepSeek Engram: 決定論的 N-Gram O(1) 条件付き記憶
    engram_table_size: int = 4096
    attentional_bias: str = "l2"  # "l2" | "miras_huber" (Google MIRAS 頑健記憶)
    miras_huber_delta: float = 0.5

    def __post_init__(self) -> None:
        if self.recurrent_steps < 1:
            raise ValueError("recurrent_steps は 1 以上にしてください。")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) は n_heads ({self.n_heads}) の倍数にしてください。")
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads // 2 if self.n_heads % 2 == 0 and self.n_heads >= 4 else self.n_heads
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) は n_kv_heads ({self.n_kv_heads}) の倍数にしてください。")
        if self.d_ff is None:
            # SwiGLU の標準的な隠れ層サイズ: 8/3 * d_model を 64 の倍数に丸める
            raw = int(self.d_model * 8 / 3)
            self.d_ff = max(64, ((raw + 63) // 64) * 64)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ModelConfig:
        # 旧チェックポイントとの後方互換: 未定義フィールドには旧動作のデフォルトを補完
        d = dict(data)
        if "n_kv_heads" not in d:
            d["n_kv_heads"] = d.get("n_heads", 8)
        if "use_qk_norm" not in d:
            d["use_qk_norm"] = False
        if "use_neural_memory" not in d:
            d["use_neural_memory"] = False
        if "memory_mode" not in d:
            d["memory_mode"] = "dense"
        if "s2_keep_frac" not in d:
            d["s2_keep_frac"] = 0.20
        if "s2_drop_svd" not in d:
            d["s2_drop_svd"] = 1
        if "meta_train_chunks" not in d:
            d["meta_train_chunks"] = 1
        if "recurrent_steps" not in d:
            d["recurrent_steps"] = 1
        if "use_mhc" not in d:
            d["use_mhc"] = False
        if "mhc_streams" not in d:
            d["mhc_streams"] = 4
        if "use_engram" not in d:
            d["use_engram"] = False
        if "engram_table_size" not in d:
            d["engram_table_size"] = 4096
        if "attentional_bias" not in d:
            d["attentional_bias"] = "l2"
        if "miras_huber_delta" not in d:
            d["miras_huber_delta"] = 0.5
        return cls(**d)

    @classmethod
    def preset(cls, name: str, vocab_size: int = 1024, context_length: int = 256) -> ModelConfig:
        """扱いやすいモデルサイズのプリセット（GQA + QK-Norm + Titans NeuralMemory 有効）."""
        presets = {
            # 超高速テスト・実験用（約 1.8M パラメータ）
            "tiny": dict(d_model=192, n_heads=6, n_kv_heads=2, n_layers=4, dropout=0.1, use_qk_norm=True),
            # RTX 4070 で数十秒で学習できる標準サイズ（約 6.6M パラメータ、KV キャッシュ半減）
            "small": dict(d_model=256, n_heads=8, n_kv_heads=4, n_layers=6, dropout=0.1, use_qk_norm=True),
            # 大きめのコーパス向け（約 30M パラメータ、KV キャッシュ 1/4）
            "medium": dict(d_model=512, n_heads=8, n_kv_heads=2, n_layers=8, dropout=0.1, use_qk_norm=True),
            # Colab L4 / A100 向け本格サイズ（約 45M パラメータ、長文 1024 トークン対応）
            "large": dict(d_model=512, n_heads=8, n_kv_heads=2, n_layers=12, dropout=0.1, use_qk_norm=True),
        }
        if name not in presets:
            raise ValueError(f"未知のプリセット: {name}（選択肢: {', '.join(presets)}）")
        return cls(vocab_size=vocab_size, context_length=context_length, **presets[name])


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization（PyTorch 2.4+ では融合カーネル F.rms_norm を自動利用）."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.dim,), self.weight, self.eps)
        orig_dtype = x.dtype
        x_float = x.float()
        rms = torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_float * rms).to(orig_dtype) * self.weight


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE（回転位置埋め込み）用の cos / sin テーブルを事前計算する."""
    if head_dim % 2 != 0:
        raise ValueError("RoPE を使うには head_dim が偶数である必要があります。")
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_offset: int = 0,
) -> torch.Tensor:
    """Query または Key テンソル (B, n_heads, T, head_dim) に位置オフセット付き RoPE を適用する."""
    seq_len = x.size(2)
    cos_t = cos[pos_offset : pos_offset + seq_len].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    sin_t = sin[pos_offset : pos_offset + seq_len].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)

    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]

    out_even = x_even * cos_t - x_odd * sin_t
    out_odd = x_even * sin_t + x_odd * cos_t
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA 用に KV ヘッドを Query ヘッド数に合わせて展開する."""
    if n_rep == 1:
        return x
    bsz, n_kv_heads, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, n_kv_heads, n_rep, seq_len, head_dim)
        .reshape(bsz, n_kv_heads * n_rep, seq_len, head_dim)
    )


class CausalSelfAttention(nn.Module):
    """QK-Norm + GQA + KV キャッシュ対応の因果マルチヘッド自己注意."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        assert config.n_kv_heads is not None
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout
        self.use_qk_norm = config.use_qk_norm

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)

        if self.use_qk_norm:
            self.q_norm: RMSNorm | None = RMSNorm(self.head_dim)
            self.k_norm: RMSNorm | None = RMSNorm(self.head_dim)
        else:
            self.q_norm = None
            self.k_norm = None
        self._fused_qkv_w: torch.Tensor | None = None
        self._fused_qkv_vers: tuple[int, int, int] = (-1, -1, -1)
        self._q_dim = self.n_heads * self.head_dim
        self._kv_dim = self.n_kv_heads * self.head_dim

    def train(self, mode: bool = True):
        if mode:
            self._fused_qkv_w = None
            self._fused_qkv_vers = (-1, -1, -1)
        return super().train(mode)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        kv_cache: LayerKVCache | None = None,
        pos_offset: int = 0,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape

        use_fused = (
            not self.training
            and not self.q_proj._forward_hooks
            and not self.k_proj._forward_hooks
            and not self.v_proj._forward_hooks
        )
        if use_fused:
            qkv_vers = (self.q_proj.weight._version, self.k_proj.weight._version, self.v_proj.weight._version)
            if (
                self._fused_qkv_w is None
                or self._fused_qkv_vers != qkv_vers
                or self._fused_qkv_w.device != x.device
                or self._fused_qkv_w.dtype != x.dtype
            ):
                self._fused_qkv_w = torch.cat(
                    (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0
                ).to(device=x.device, dtype=x.dtype).contiguous()
                self._fused_qkv_vers = qkv_vers
            qkv = F.linear(x, self._fused_qkv_w)
            q, k, v = qkv.split((self._q_dim, self._kv_dim, self._kv_dim), dim=-1)
            q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        else:
            q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # PHOTON 知見: QK-Norm で外れ値を抑え、後段の 4bit KV 量子化による精度劣化を防ぐ
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # RoPE を適用（KV キャッシュ利用時は既存トークン数だけ位置をずらす）
        q = apply_rope(q, rope_cos, rope_sin, pos_offset=pos_offset)
        k = apply_rope(k, rope_cos, rope_sin, pos_offset=pos_offset)

        if kv_cache is not None:
            k, v = kv_cache.update(k, v)

        k_exp = repeat_kv(k, self.n_rep)
        v_exp = repeat_kv(v, self.n_rep)

        total_kv_len = k_exp.size(2)
        if kv_cache is None or (pos_offset == 0 and total_kv_len == seq_len):
            # 通常学習または退避なしの初回 Prefill: 高速な因果 SDPA
            attn_out = F.scaled_dot_product_attention(
                q,
                k_exp,
                v_exp,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        elif seq_len == 1:
            # 1トークンずつの自己回帰デコード: 保持されている全過去 KV（すべて pos <= pos_offset）を参照可能
            attn_out = F.scaled_dot_product_attention(
                q,
                k_exp,
                v_exp,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
            )
        else:
            # チャンク追記や退避後 Prefill: 保持トークンの厳密な絶対位置に基づく因果マスクを構築
            q_pos = torch.arange(pos_offset, pos_offset + seq_len, device=x.device).unsqueeze(1)
            k_pos_1d = kv_cache.positions if (kv_cache is not None and kv_cache.positions is not None) else torch.arange(total_kv_len, device=x.device)
            causal_mask = k_pos_1d.to(device=x.device).unsqueeze(0) <= q_pos  # (T_q, T_kv) True=許可
            attn_out = F.scaled_dot_product_attention(
                q,
                k_exp,
                v_exp,
                attn_mask=causal_mask,
                dropout_p=0.0,
                is_causal=False,
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.resid_dropout(self.out_proj(attn_out))


class SwiGLU(nn.Module):
    """SwiGLU フィードフォワードネットワーク（推論時は gate+up 結合 GEMM で高速化）."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        assert config.d_ff is not None
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self._fused_gu_w: torch.Tensor | None = None
        self._fused_gu_vers: tuple[int, int] = (-1, -1)

    def train(self, mode: bool = True):
        if mode:
            self._fused_gu_w = None
            self._fused_gu_vers = (-1, -1)
        return super().train(mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        use_fused = (
            not self.training
            and not self.gate_proj._forward_hooks
            and not self.up_proj._forward_hooks
        )
        if use_fused:
            gu_vers = (self.gate_proj.weight._version, self.up_proj.weight._version)
            if (
                self._fused_gu_w is None
                or self._fused_gu_vers != gu_vers
                or self._fused_gu_w.device != x.device
                or self._fused_gu_w.dtype != x.dtype
            ):
                self._fused_gu_w = torch.cat(
                    (self.gate_proj.weight, self.up_proj.weight), dim=0
                ).to(device=x.device, dtype=x.dtype).contiguous()
                self._fused_gu_vers = gu_vers
            gate, up = F.linear(x, self._fused_gu_w).chunk(2, dim=-1)
            return self.down_proj(F.silu(gate) * up)
        gated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(gated))


class TransformerBlock(nn.Module):
    """Pre-Norm 構造の Transformer ブロック（Attention + Titans NeuralMemory + SwiGLU FFN）."""

    def __init__(self, config: ModelConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model)
        self.ffn = SwiGLU(config)

        if config.use_neural_memory:
            self.mem_norm: RMSNorm | None = RMSNorm(config.d_model)
            self.neural_memory: NeuralMemory | None = NeuralMemory(
                d_model=config.d_model,
                dropout=config.dropout,
                memory_mode=config.memory_mode,
                s2_keep_frac=config.s2_keep_frac,
                s2_drop_svd=config.s2_drop_svd,
                meta_train_chunks=config.meta_train_chunks,
                attentional_bias=config.attentional_bias,
                miras_huber_delta=config.miras_huber_delta,
            )
        else:
            self.mem_norm = None
            self.neural_memory = None

        if config.use_mhc:
            self.mhc_attn: ManifoldHyperConnection | None = ManifoldHyperConnection(
                config.d_model, n_streams=config.mhc_streams, layer_idx=layer_idx * 2
            )
            self.mhc_ffn: ManifoldHyperConnection | None = ManifoldHyperConnection(
                config.d_model, n_streams=config.mhc_streams, layer_idx=layer_idx * 2 + 1
            )
        else:
            self.mhc_attn = None
            self.mhc_ffn = None

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        kv_cache: LayerKVCache | None = None,
        pos_offset: int = 0,
        memory_state: LayerMemoryState | None = None,
        update_memory: bool = True,
    ) -> torch.Tensor:
        if self.mhc_attn is not None and self.mhc_ffn is not None and x.ndim == 4:
            # DeepSeek mHC マルチストリーム残差 (B, T, n_streams, D)
            h_in, c_attn = self.mhc_attn.aggregate(x)
            attn_out = self.attn(self.attn_norm(h_in), rope_cos, rope_sin, kv_cache=kv_cache, pos_offset=pos_offset)
            if self.neural_memory is not None and self.mem_norm is not None:
                attn_out = attn_out + self.neural_memory(
                    self.mem_norm(h_in), state=memory_state, update_memory=update_memory
                )
            x = self.mhc_attn.scatter_add(x, attn_out, c_attn)
            h_ffn, c_ffn = self.mhc_ffn.aggregate(x)
            ffn_out = self.ffn(self.ffn_norm(h_ffn))
            return self.mhc_ffn.scatter_add(x, ffn_out, c_ffn)

        x = x + self.attn(self.attn_norm(x), rope_cos, rope_sin, kv_cache=kv_cache, pos_offset=pos_offset)
        if self.neural_memory is not None and self.mem_norm is not None:
            x = x + self.neural_memory(self.mem_norm(x), state=memory_state, update_memory=update_memory)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class MiniLLM(nn.Module):
    """ゼロから構築する小型言語モデル（PHOTON Edition）."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)
        # DeepSeek Engram: 初期層で静的 N-Gram 知識を O(1) 検索し、深い層を計算専用へ解放
        if config.use_engram:
            self.engram: EngramConditionalMemory | None = EngramConditionalMemory(
                config.d_model,
                table_size=config.engram_table_size,
                dropout=config.dropout,
            )
        else:
            self.engram = None
        self.blocks = nn.ModuleList([TransformerBlock(config, layer_idx=i) for i in range(config.n_layers)])
        # Recurrent Depth 用: ループ各回で入力表現 (prelude 出力) を注入して潜在ドリフトを防ぐ軽量ゲート
        if config.recurrent_steps > 1:
            self.recurrent_inject: nn.Linear | None = nn.Linear(config.d_model * 2, config.d_model, bias=False)
            self.recurrent_norm: RMSNorm | None = RMSNorm(config.d_model)
        else:
            self.recurrent_inject = None
            self.recurrent_norm = None
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

        head_dim = config.d_model // config.n_heads
        rope_cos, rope_sin = precompute_rope_cache(config.context_length, head_dim, config.rope_theta)
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)

        self.apply(self._init_weights)
        # Engram / mHC の専用パラメータ初期化を保護（apply による上書き防止）
        if self.config.use_mhc:
            for blk in self.blocks:
                for mhc in (blk.mhc_attn, blk.mhc_ffn):
                    if mhc is not None:
                        nn.init.zeros_(mhc.pre_proj.weight)
                        nn.init.zeros_(mhc.post_proj.weight)
                        nn.init.zeros_(mhc.res_proj.weight)
        for name, param in self.named_parameters():
            if name.endswith(("out_proj.weight", "down_proj.weight")):
                nn.init.normal_(param, mean=0.0, std=0.02 / (2 * config.n_layers) ** 0.5)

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

    def _execution_schedule(self, recurrent_steps: int | None = None) -> list[tuple[int, bool]]:
        """実行する (block_idx, inject_prelude_before) の列を返す（Recurrent Depth 対応）."""
        steps = self.config.recurrent_steps if recurrent_steps is None else max(1, int(recurrent_steps))
        n = self.config.n_layers
        if steps == 1:
            return [(i, False) for i in range(n)]
        if n <= 2:
            sched: list[tuple[int, bool]] = []
            for s in range(steps):
                for i in range(n):
                    sched.append((i, s > 0 and i == 0))
            return sched
        # Prelude (block 0) -> Core (blocks 1..n-2) x steps -> Coda (block n-1)
        sched = [(0, False)]
        for s in range(steps):
            for i in range(1, n - 1):
                sched.append((i, s > 0 and i == 1))
        sched.append((n - 1, False))
        return sched

    def effective_depth(self, recurrent_steps: int | None = None) -> int:
        return len(self._execution_schedule(recurrent_steps))

    def create_kv_cache(self, kv_config: KVCacheConfig | None = None, recurrent_steps: int | None = None) -> ModelKVCache:
        """このモデル用の量子化対応 KV キャッシュを生成する（Recurrent Depth の展開層数に対応）."""
        head_dim = self.config.d_model // self.config.n_heads
        return ModelKVCache(self.effective_depth(recurrent_steps), head_dim, config=kv_config)

    def create_memory_state(
        self,
        batch_size: int = 1,
        device: torch.device | None = None,
        recurrent_steps: int | None = None,
        *,
        differentiable: bool = False,
    ) -> ModelMemoryState:
        """推論時重み学習（Titans NeuralMemory）のセッション状態を生成する."""
        dev = device or self.token_embedding.weight.device
        dtype = self.token_embedding.weight.dtype
        sched = self._execution_schedule(recurrent_steps)
        states = [
            self.blocks[b_idx].neural_memory.create_state(batch_size, dev, dtype, differentiable=differentiable)
            if self.blocks[b_idx].neural_memory is not None
            else None
            for b_idx, _ in sched
        ]
        return ModelMemoryState(states)

    @torch.no_grad()
    def embed_token_ids(self, token_ids: list[int]) -> torch.Tensor:
        """PHOTON の WordVectors 相当: 追加モデルなしで単語埋め込み平均ベクトルを計算する."""
        if not token_ids:
            return torch.zeros(self.config.d_model, device=self.token_embedding.weight.device)
        idx = torch.tensor(token_ids, dtype=torch.long, device=self.token_embedding.weight.device)
        vec = self.token_embedding(idx).float().mean(dim=0)
        return F.normalize(vec, dim=0)

    def _ensure_rope_length(self, required_len: int, device: torch.device) -> None:
        """固定容量 KV 退避等で context_length を超える連続ストリームでも RoPE テーブルを安全に自動延長する."""
        if required_len <= self.rope_cos.size(0):
            return
        new_len = max(required_len, self.rope_cos.size(0) * 2)
        head_dim = self.config.d_model // self.config.n_heads
        cos, sin = precompute_rope_cache(new_len, head_dim, self.config.rope_theta, device=device)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: ModelKVCache | None = None,
        memory_state: ModelMemoryState | None = None,
        update_memory: bool = True,
        recurrent_steps: int | None = None,
        prev_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """順伝播。kv_cache で高速増分デコード、memory_state で推論時重み更新、recurrent_steps で潜在空間ループ思考を行う."""
        _, seq_len = input_ids.shape
        # 重要: O(1) 退避有効時も RoPE 位置が重複崩壊しないよう、保持長 seq_len ではなく累積 seen_tokens を使う
        pos_offset = kv_cache.seen_tokens if kv_cache is not None else 0
        has_eviction = kv_cache is not None and kv_cache.config.max_tokens is not None
        if not has_eviction and pos_offset + seq_len > self.config.context_length:
            raise ValueError(
                f"合計系列長 ({pos_offset + seq_len}) が context_length ({self.config.context_length}) を超えています。"
            )
        self._ensure_rope_length(pos_offset + seq_len, input_ids.device)

        x = self.emb_dropout(self.token_embedding(input_ids))
        if self.engram is not None:
            conv_holder = kv_cache.engram_conv_state if kv_cache is not None else None
            x = x + self.engram(x, input_ids, prev_tokens=prev_tokens, conv_state_holder=conv_holder)
        if self.config.use_mhc:
            # 1 本残差 (B, T, D) を幅 n_streams のマルチストリーム (B, T, n, D) へ展開
            x = x.unsqueeze(-2).expand(-1, -1, self.config.mhc_streams, -1).contiguous()
        sched = self._execution_schedule(recurrent_steps)
        prelude_x: torch.Tensor | None = None

        for step_slot, (b_idx, do_inject) in enumerate(sched):
            if do_inject and prelude_x is not None and self.recurrent_inject is not None and self.recurrent_norm is not None:
                x = self.recurrent_norm(self.recurrent_inject(torch.cat((x, prelude_x), dim=-1)))
            block = self.blocks[b_idx]
            layer_cache = kv_cache.layers[step_slot] if kv_cache is not None else None
            layer_mem = memory_state.layers[step_slot] if memory_state is not None else None
            x = block(
                x,
                self.rope_cos,
                self.rope_sin,
                kv_cache=layer_cache,
                pos_offset=pos_offset,
                memory_state=layer_mem,
                update_memory=update_memory,
            )
            if step_slot == 0:
                prelude_x = x
        if self.config.use_mhc and x.ndim == 4:
            # マルチストリームを平均プーリングで 1 本へ収束（Birkhoff 対称性により情報保存）
            x = x.mean(dim=-2)
        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @staticmethod
    def _sample_next_token(
        next_logits: torch.Tensor,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
    ) -> torch.Tensor:
        if temperature <= 0:
            return torch.argmax(next_logits, dim=-1, keepdim=True)

        logits = next_logits / temperature
        if top_k is not None and top_k > 0:
            k = min(top_k, logits.size(-1))
            threshold = torch.topk(logits, k).values[:, -1, None]
            logits = logits.masked_fill(logits < threshold, float("-inf"))

        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            remove_mask = cumulative_probs > top_p
            remove_mask[..., 1:] = remove_mask[..., :-1].clone()
            remove_mask[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
            logits = torch.full_like(logits, float("-inf"))
            logits.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int | None = 40,
        top_p: float | None = 0.9,
        eos_token_id: int | None = None,
        on_token: Callable[[int], None] | None = None,
        kv_config: KVCacheConfig | None = None,
        use_kv_cache: bool = True,
        use_neural_memory: bool = True,
        memory_state: ModelMemoryState | None = None,
        return_cache_stats: dict | None = None,
        recurrent_steps: int | None = None,
    ) -> torch.Tensor:
        """自己回帰サンプリング（PHOTON KV キャッシュ + Titans 推論時重み記憶 + Recurrent Depth 対応）."""
        was_training = self.training
        self.eval()
        generated = input_ids

        try:
            cache: ModelKVCache | None = self.create_kv_cache(kv_config, recurrent_steps=recurrent_steps) if use_kv_cache else None
            if memory_state is not None:
                mem_state: ModelMemoryState | None = memory_state
            else:
                mem_state = (
                    self.create_memory_state(batch_size=input_ids.size(0), device=input_ids.device, recurrent_steps=recurrent_steps)
                    if (use_neural_memory and self.config.use_neural_memory)
                    else None
                )
            prefill_done = False

            for _ in range(max_new_tokens):
                if cache is not None and generated.size(1) <= self.config.context_length:
                    if not prefill_done:
                        cond_ids = generated[:, -self.config.context_length :]
                        logits, _ = self(cond_ids, kv_cache=cache, memory_state=mem_state, update_memory=True, recurrent_steps=recurrent_steps)
                        prefill_done = True
                    else:
                        if cache.seq_len >= self.config.context_length:
                            cache = None
                            cond_ids = generated[:, -self.config.context_length :]
                            logits, _ = self(cond_ids, memory_state=mem_state, update_memory=False, recurrent_steps=recurrent_steps)
                        else:
                            # Prefill で記憶を書き込んだあと、1トークン生成中は安定のため記憶読み出し専用
                            prev_ctx = generated[:, max(0, generated.size(1) - 3) : -1]
                            logits, _ = self(
                                generated[:, -1:],
                                kv_cache=cache,
                                memory_state=mem_state,
                                update_memory=False,
                                recurrent_steps=recurrent_steps,
                                prev_tokens=prev_ctx,
                            )
                else:
                    cond_ids = generated[:, -self.config.context_length :]
                    logits, _ = self(cond_ids, memory_state=mem_state, update_memory=False, recurrent_steps=recurrent_steps)

                next_token = self._sample_next_token(logits[:, -1, :], temperature, top_k, top_p)
                token_id = int(next_token[0, 0].item())
                generated = torch.cat((generated, next_token), dim=1)

                if on_token is not None:
                    on_token(token_id)

                if eos_token_id is not None and token_id == eos_token_id:
                    break

            if return_cache_stats is not None:
                if cache is not None:
                    return_cache_stats["memory_bytes"] = cache.memory_bytes()
                    return_cache_stats["seq_len"] = cache.seq_len
                    return_cache_stats["summary"] = cache.summary()
                if mem_state is not None:
                    return_cache_stats["neural_memory"] = mem_state.summary()
        finally:
            if was_training:
                self.train()

        return generated
