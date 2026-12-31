"""Aether v4.0 Frontier Theory Pack — 2025–2026 最先端 LLM 理論 4 本柱の純 PyTorch 実装.

1. DeepSeek `mHC` (Manifold-Constrained Hyper-Connections, Dec 2025 / Jan 2026):
     Sinkhorn-Knopp 反復射影により残差混合行列を Birkhoff 多面体（二重確率行列）上へ厳密制約し、
     幅 n のマルチストリーム残差でも多層信号爆発・勾配消失を数学的に防止する。
2. DeepSeek `Engram` (Conditional Memory via Scalable O(1) N-Gram Lookup, Jan 2026):
     2-gram / 3-gram の決定論的マルチヘッドハッシュにより O(1) で静的知識テーブルを参照し、
     コンテキスト依存ゲート＋因果 1D Conv で残差ストリームへ融合する（FFN を計算専用に解放）。
3. Google `MIRAS` (Attentional Bias — Yaad Huber 頑健記憶損失, Late 2025):
     Titans 連想記憶の勾配目的関数を L2 から Huber 損失へ一般化し、外れ値・破損バーストによる
     記憶破壊を自動クリッピングで防止する。
4. `EAT + MTI + REFRAIN` (Entropy-Guided Early Exit & Minimal Test-Time Intervention, 2025–2026):
     生成トークン分布の Shannon エントロピー EMA 収束・高エントロピー決定分岐点 (MTI)・
     反復過思考 (REFRAIN) をリアルタイム監視し、正解率を保ったまま思考トークンを大幅削減する。
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. DeepSeek mHC: Manifold-Constrained Hyper-Connections (Birkhoff Polytope)
# =============================================================================

def sinkhorn_knopp_project(logits: torch.Tensor, *, n_iters: int = 20, eps: float = 1e-8) -> torch.Tensor:
    """任意の実数行列 (..., n, n) を Sinkhorn-Knopp 反復で Birkhoff 多面体（二重確率行列）へ射影する.

    出力行列 H は H_ij >= 0、すべての行和 = 1、すべての列和 = 1、スペクトルノルム <= 1 を満たす。
    - 学習時 (n_iters >= 12): log-domain で極端値でも数値安定に厳密射影
    - 推論高速パス (n_iters <= 8): max 引き exp 後の乗算正規化で logsumexp オーバーヘッドを大幅削減
    """
    iters = max(1, int(n_iters))
    if iters <= 8 and not logits.requires_grad:
        z = logits if logits.dtype == torch.float32 else logits.float()
        z = z - z.amax(dim=(-2, -1), keepdim=True)
        mat = torch.exp(z) + eps
        for _ in range(iters):
            mat = mat / (mat.sum(dim=-1, keepdim=True) + eps)
            mat = mat / (mat.sum(dim=-2, keepdim=True) + eps)
        return mat if mat.dtype == logits.dtype else mat.to(dtype=logits.dtype)
    log_m = logits.float()
    for _ in range(iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m).to(dtype=logits.dtype)


def measure_birkhoff_error(h_mat: torch.Tensor) -> float:
    """二重確率行列からの最大逸脱（行和・列和の 1 からの最大絶対誤差）を計測する."""
    h = h_mat.detach().float()
    row_err = (h.sum(dim=-1) - 1.0).abs().max()
    col_err = (h.sum(dim=-2) - 1.0).abs().max()
    neg_err = (-h).clamp(min=0.0).max()
    return float(torch.maximum(torch.maximum(row_err, col_err), neg_err).item())


class ManifoldHyperConnection(nn.Module):
    """DeepSeek mHC: 幅 n のマルチストリーム残差を Birkhoff 多面体制約下で安全に混合する層.

    X_in:  (B, T, n, D)
    pre:   h_in = sum_i H_pre[i] * X_in[..., i, :] -> (B, T, D)
    post:  X_out = H_res @ X_in + H_post[:, :, :, None] * F(h_in)[:, :, None, :]
    """

    def __init__(
        self,
        d_model: int,
        n_streams: int = 4,
        *,
        layer_idx: int = 0,
        sinkhorn_iters: int = 12,
        eval_sinkhorn_iters: int = 6,
        init_res_diag: float = 3.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_streams = max(2, int(n_streams))
        self.layer_idx = int(layer_idx)
        self.sinkhorn_iters = sinkhorn_iters
        self.eval_sinkhorn_iters = max(2, int(eval_sinkhorn_iters))
        self._fused_w: torch.Tensor | None = None
        self._fused_vers: tuple[int, int, int] = (-1, -1, -1)

        # ストリーム状態から動的係数 (H_pre, H_post, H_res) を生成（軽量・厳密因果）
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.pre_proj = nn.Linear(d_model, 1, bias=False)
        self.post_proj = nn.Linear(d_model, 1, bias=False)
        self.res_proj = nn.Linear(d_model, self.n_streams, bias=False)

        # 学習初期はほぼ標準残差（恒等混合）から安全に立ち上がるスケーリング係数
        self.alpha_pre = nn.Parameter(torch.tensor(0.05))
        self.alpha_post = nn.Parameter(torch.tensor(0.05))
        self.alpha_res = nn.Parameter(torch.tensor(0.05))

        # DeepSeek HC/mHC 論文準拠の対称性破壊初期化:
        # 全ストリーム一様初期化だと勾配も完全対称になりストリームが一切分化しないため、
        # 層ごとに異なる担当ストリーム (layer_idx % n_streams) を優先選択する非対称バイアスを付与する。
        init_pre = torch.zeros(self.n_streams)
        init_pre[self.layer_idx % self.n_streams] = 4.0
        self.bias_pre = nn.Parameter(init_pre)

        init_post = torch.linspace(-0.15, 0.15, self.n_streams).roll(shifts=self.layer_idx % self.n_streams)
        self.bias_post = nn.Parameter(init_post)

        # 対角優位初期化 → Sinkhorn 射影後にほぼ恒等行列 I_n からスタート
        eye_logits = torch.eye(self.n_streams) * float(init_res_diag)
        self.bias_res = nn.Parameter(eye_logits)

        nn.init.zeros_(self.pre_proj.weight)
        nn.init.zeros_(self.post_proj.weight)
        nn.init.zeros_(self.res_proj.weight)

    def train(self, mode: bool = True):
        if mode:
            self._fused_w = None
            self._fused_vers = (-1, -1, -1)
        return super().train(mode)

    def _get_fused_weight(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """推論時に pre/post/res の 3 つの Linear (計 n+2 行) を 1 発の GEMM に融合キャッシュする."""
        vers = (self.pre_proj.weight._version, self.post_proj.weight._version, self.res_proj.weight._version)
        if (
            self._fused_w is None
            or self._fused_vers != vers
            or self._fused_w.device != device
            or self._fused_w.dtype != dtype
        ):
            self._fused_w = torch.cat(
                [self.pre_proj.weight, self.post_proj.weight, self.res_proj.weight], dim=0
            ).to(device=device, dtype=dtype).contiguous()
            self._fused_vers = vers
        return self._fused_w

    def compute_coefficients(self, x_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(H_pre [B,T,n], H_post [B,T,n], H_res [B,T,n,n]) を計算する."""
        xn = self.norm(x_streams)
        if not self.training:
            # 推論高速パス: 3 Linear を 1 回の F.linear に融合し、カーネル起動回数を 1/3 に削減
            fw = self._get_fused_weight(xn.dtype, xn.device)
            all_proj = F.linear(xn, fw)  # (B, T, n, n + 2)
            pre_logits = self.alpha_pre * all_proj[..., 0] + self.bias_pre
            post_logits = self.alpha_post * all_proj[..., 1] + self.bias_post
            res_logits = self.alpha_res * all_proj[..., 2:] + self.bias_res
            n_it = self.eval_sinkhorn_iters
        else:
            pre_logits = self.alpha_pre * self.pre_proj(xn).squeeze(-1) + self.bias_pre
            post_logits = self.alpha_post * self.post_proj(xn).squeeze(-1) + self.bias_post
            res_logits = self.alpha_res * self.res_proj(xn) + self.bias_res
            n_it = self.sinkhorn_iters

        h_pre = F.softmax(pre_logits, dim=-1)  # 非負・和=1
        h_post = 2.0 * torch.sigmoid(post_logits)  # 非負・初期≈1.0
        h_res = sinkhorn_knopp_project(res_logits, n_iters=n_it)  # 二重確率行列
        return h_pre, h_post, h_res

    def aggregate(self, x_streams: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """マルチストリーム X (B,T,n,D) からサブレイヤー入力 (B,T,D) を構築し、書き戻し用係数を返す."""
        h_pre, h_post, h_res = self.compute_coefficients(x_streams)
        # einsum 文字列パースを廃止し、高速な batched matmul (B,T,1,n) @ (B,T,n,D) -> (B,T,D) へ置換
        h_in = torch.matmul(h_pre.to(x_streams.dtype).unsqueeze(-2), x_streams).squeeze(-2)
        return h_in, (h_post, h_res)

    def scatter_add(
        self,
        x_streams: torch.Tensor,
        layer_out: torch.Tensor,
        coeffs: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """二重確率混合 H_res @ X と動的書き戻し H_post * layer_out を合成する."""
        h_post, h_res = coeffs
        mixed = torch.matmul(h_res.to(x_streams.dtype), x_streams)
        return mixed + h_post.to(layer_out.dtype).unsqueeze(-1) * layer_out.unsqueeze(-2)


# =============================================================================
# 2. DeepSeek Engram: Conditional Memory via Scalable O(1) N-Gram Lookup
# =============================================================================

class EngramConditionalMemory(nn.Module):
    """DeepSeek Engram: 決定論的 N-Gram マルチヘッドハッシュ O(1) 条件付き記憶モジュール.

    - 2-gram (t_{i-1}, t_i) と 3-gram (t_{i-2}, t_{i-1}, t_i) から複数素数ハッシュで記憶を引く。
    - 隠れ状態 h との内積によるコンテキスト依存ゲートでハッシュ衝突ノイズを自動遮断。
    - 因果 depthwise 1D Conv で局所文脈を整形して残差加算する。
    - KV キャッシュ増分生成時は `prev_tokens` (直前 2 トークン) を渡せば厳密一致する。
    """

    _PRIMES_A: tuple[int, ...] = (1315423911, 2654435761, 2246822519, 3266489917)
    _PRIMES_B: tuple[int, ...] = (668265263, 374761393, 1597334677, 2051013963)

    def __init__(
        self,
        d_model: int,
        *,
        table_size: int = 4096,
        n_heads: int = 4,
        conv_kernel: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.table_size = max(128, int(table_size))
        self.n_heads = max(2, min(4, int(n_heads)))
        self.head_dim = max(8, d_model // self.n_heads)
        self.raw_dim = self.head_dim * self.n_heads

        # 2-gram 用と 3-gram 用のマルチヘッド O(1) 記憶テーブル
        self.tables_2g = nn.ModuleList([nn.Embedding(self.table_size, self.head_dim) for _ in range(self.n_heads)])
        self.tables_3g = nn.ModuleList([nn.Embedding(self.table_size, self.head_dim) for _ in range(self.n_heads)])
        for tbl in (*self.tables_2g, *self.tables_3g):
            nn.init.normal_(tbl.weight, mean=0.0, std=0.02)

        # コンテキスト依存ゲーティング（Key/Value 射影）
        self.k_proj = nn.Linear(self.raw_dim, d_model, bias=False)
        self.v_proj = nn.Linear(self.raw_dim, d_model, bias=False)
        self.conv_kernel = max(1, int(conv_kernel))
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=self.conv_kernel, groups=d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.mix_scale = nn.Parameter(torch.tensor(0.15))
        self.dropout = nn.Dropout(dropout)
        self._fused_kv_w: torch.Tensor | None = None
        self._fused_kv_vers: tuple[int, int] = (-1, -1)
        self._fused_tbl2: torch.Tensor | None = None
        self._fused_tbl3: torch.Tensor | None = None
        self._fused_tbl_vers: tuple[int, ...] = ()
        self.register_buffer("_pa", torch.tensor(self._PRIMES_A[: self.n_heads], dtype=torch.long), persistent=False)
        self.register_buffer("_pb", torch.tensor(self._PRIMES_B[: self.n_heads], dtype=torch.long), persistent=False)
        self.register_buffer(
            "_head_offsets",
            torch.arange(self.n_heads, dtype=torch.long) * self.table_size,
            persistent=False,
        )

    def train(self, mode: bool = True):
        if mode:
            self._fused_kv_w = None
            self._fused_kv_vers = (-1, -1)
            self._fused_tbl2 = None
            self._fused_tbl3 = None
            self._fused_tbl_vers = ()
        return super().train(mode)

    @staticmethod
    def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(dtype=x.dtype)

    def _lookup_ngrams(
        self,
        input_ids: torch.Tensor,
        prev_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """厳密因果な 2-gram / 3-gram O(1) ハッシュ検索（B, T, raw_dim）."""
        bsz, seq_len = input_ids.shape
        dev = input_ids.device
        if prev_tokens is None:
            pad = torch.zeros((bsz, 2), dtype=torch.long, device=dev)
        else:
            if prev_tokens.size(1) >= 2:
                pad = prev_tokens[:, -2:].to(device=dev, dtype=torch.long)
            else:
                need = 2 - prev_tokens.size(1)
                pad = torch.cat(
                    [torch.zeros((bsz, need), dtype=torch.long, device=dev), prev_tokens.to(device=dev, dtype=torch.long)],
                    dim=1,
                )

        ext = torch.cat([pad, input_ids.long()], dim=1)  # (B, T + 2)
        t0 = ext[:, 2:]       # current token t_i
        t1 = ext[:, 1:-1]     # t_{i-1}
        t2 = ext[:, :-2]      # t_{i-2}

        mod = self.table_size
        if not self.training:
            # 推論高速パス: 全ヘッドのハッシュ計算と Embedding 参照を 1 発のベクトル演算へ統合
            pa = self._pa.to(device=dev)
            pb = self._pb.to(device=dev)
            off = self._head_offsets.to(device=dev)
            t0u, t1u, t2u = t0.unsqueeze(-1), t1.unsqueeze(-1), t2.unsqueeze(-1)
            idx2 = (((t1u * pa) ^ (t0u * pb)) % mod) + off
            idx3 = (((t2u * (pa + 17)) ^ (t1u * pb) ^ (t0u * (pa ^ pb))) % mod) + off
            tbl_vers = tuple(t.weight._version for t in self.tables_2g) + tuple(t.weight._version for t in self.tables_3g)
            if self._fused_tbl2 is None or self._fused_tbl_vers != tbl_vers or self._fused_tbl2.device != dev:
                self._fused_tbl2 = torch.cat([tbl.weight for tbl in self.tables_2g], dim=0).to(device=dev).contiguous()
                self._fused_tbl3 = torch.cat([tbl.weight for tbl in self.tables_3g], dim=0).to(device=dev).contiguous()
                self._fused_tbl_vers = tbl_vers
            assert self._fused_tbl3 is not None
            e_all = 0.5 * (F.embedding(idx2, self._fused_tbl2) + F.embedding(idx3, self._fused_tbl3))
            return e_all.reshape(bsz, seq_len, self.raw_dim)

        parts: list[torch.Tensor] = []
        for h in range(self.n_heads):
            pa = self._PRIMES_A[h]
            pb = self._PRIMES_B[h]
            idx_2g = ((t1 * pa) ^ (t0 * pb)) % mod
            idx_3g = ((t2 * (pa + 17)) ^ (t1 * pb) ^ (t0 * (pa ^ pb))) % mod
            e_h = 0.5 * (self.tables_2g[h](idx_2g) + self.tables_3g[h](idx_3g))
            parts.append(e_h)
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        prev_tokens: torch.Tensor | None = None,
        conv_state_holder: list[torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        """O(1) N-Gram 記憶をコンテキスト依存ゲート付きで融合した残差更新を返す.

        `conv_state_holder` (長さ 1 のリスト `[tensor_or_none]`) を渡すと、直前 `conv_kernel - 1` ステップ分の
        ゲーティング済みベクトル `v` を状態保持し、1 トークンずつの増分デコードでも因果 1D Conv が
        全文一括フォワードと厳密一致する（max|Δlogit| < 1e-4）。
        """
        e_raw = self._lookup_ngrams(input_ids, prev_tokens=prev_tokens).to(dtype=hidden.dtype)
        use_fused = not self.training and not self.k_proj._forward_hooks and not self.v_proj._forward_hooks
        if use_fused:
            kv_vers = (self.k_proj.weight._version, self.v_proj.weight._version)
            if (
                self._fused_kv_w is None
                or self._fused_kv_vers != kv_vers
                or self._fused_kv_w.device != hidden.device
                or self._fused_kv_w.dtype != hidden.dtype
            ):
                self._fused_kv_w = torch.cat([self.k_proj.weight, self.v_proj.weight], dim=0).to(
                    device=hidden.device, dtype=hidden.dtype
                ).contiguous()
                self._fused_kv_vers = kv_vers
            kv = F.linear(e_raw, self._fused_kv_w)
            k_raw, v_raw = kv.split(self.d_model, dim=-1)
        else:
            k_raw = self.k_proj(e_raw)
            v_raw = self.v_proj(e_raw)
        k = self._rms_norm(k_raw)
        q = self._rms_norm(hidden)
        # トークン単位スカラーゲート alpha_t = sigmoid(<q_t, k_t> / sqrt(d))
        gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(self.d_model))
        v = v_raw * gate

        if self.conv_kernel > 1:
            pad_len = self.conv_kernel - 1
            vt = v.transpose(1, 2)  # (B, D, T)
            prev_st = conv_state_holder[0] if (conv_state_holder is not None and len(conv_state_holder) > 0) else None
            if prev_st is not None and prev_st.size(0) == vt.size(0):
                left_pad = prev_st.to(device=vt.device, dtype=vt.dtype)
                if left_pad.size(2) < pad_len:
                    left_pad = F.pad(left_pad, (pad_len - left_pad.size(2), 0))
                elif left_pad.size(2) > pad_len:
                    left_pad = left_pad[:, :, -pad_len:]
                vt_padded = torch.cat((left_pad, vt), dim=2)
            else:
                vt_padded = F.pad(vt, (pad_len, 0))
            if conv_state_holder is not None:
                # 次の増分ステップ用に直前 conv_kernel - 1 トークン分の v を保存
                new_st = vt_padded[:, :, -pad_len:].detach().clone()
                if len(conv_state_holder) == 0:
                    conv_state_holder.append(new_st)
                else:
                    conv_state_holder[0] = new_st
            v = v + F.silu(self.dw_conv(vt_padded).transpose(1, 2))

        return self.dropout(self.out_proj(v)) * self.mix_scale


# =============================================================================
# 3. Google MIRAS: Attentional Bias (Yaad Huber Robust Gradient)
# =============================================================================

def miras_attentional_bias_loss_and_grad(
    err: torch.Tensor,
    *,
    bias_type: str = "miras_huber",
    huber_delta: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MIRAS 統一フレームワークに基づく連想記憶の Attentional Bias 損失と誤差勾配 dL/d(pred).

    - `l2`: 標準二乗誤差 L = 0.5 * e^2, grad = e（外れ値に弱い）
    - `miras_huber` (Yaad): Huber 損失、|e| > delta の外れ値勾配を +-delta で飽和させ
      破損トークンやノイズバーストによる既存記憶の破壊を防ぐ。
    """
    if bias_type == "l2":
        return 0.5 * err.pow(2), err
    if bias_type == "miras_huber":
        d = max(1e-4, float(huber_delta))
        abs_e = err.abs()
        loss = torch.where(abs_e <= d, 0.5 * err.pow(2), d * (abs_e - 0.5 * d))
        grad = err.clamp(min=-d, max=d)
        return loss, grad
    raise ValueError(f"未知の attentional_bias: {bias_type}")


# =============================================================================
# 4. EAT + MTI + REFRAIN: Entropy-Guided Early Exit & Minimal Test-Time Intervention
# =============================================================================

_REFRAIN_LOOP_RE = re.compile(
    r"(wait,?\s*let me double check|let me re-?verify|actually,?\s*let me check again|もう一度確認|念のため再確認)",
    re.IGNORECASE,
)


@dataclass
class AdaptiveComputeTrace:
    steps_observed: int = 0
    think_steps: int = 0
    early_exited: bool = False
    exit_reason: str = ""
    mti_high_entropy_nodes: int = 0
    mean_entropy: float = 0.0
    final_ema_entropy: float = 0.0
    entropy_history: list[float] = field(default_factory=list)


class EntropyAdaptiveController:
    """EAT (Entropy After </Think> / EMA 収束) + MTI (局所高エントロピー介入) + REFRAIN 反復検出器."""

    def __init__(
        self,
        *,
        ema_alpha: float = 0.25,
        low_entropy_thresh: float = 0.35,
        high_entropy_mti_thresh: float = 1.65,
        stable_window: int = 10,
        min_think_tokens: int = 24,
        max_refrain_repeats: int = 2,
    ) -> None:
        self.ema_alpha = ema_alpha
        self.low_entropy_thresh = low_entropy_thresh
        self.high_entropy_mti_thresh = high_entropy_mti_thresh
        self.stable_window = max(3, int(stable_window))
        self.min_think_tokens = max(4, int(min_think_tokens))
        self.max_refrain_repeats = max(1, int(max_refrain_repeats))
        self.trace = AdaptiveComputeTrace()
        self._ema: float | None = None
        self._recent_entropies: list[float] = []
        self._low_streak = 0

    @staticmethod
    def shannon_entropy_from_logits(logits: torch.Tensor) -> float:
        """最終トークンのロジット (..., V) から自然対数ベースの Shannon エントロピーを計算する."""
        x = logits.detach().float()
        if x.ndim > 1:
            x = x.reshape(-1, x.size(-1))[-1]
        log_p = F.log_softmax(x, dim=-1)
        p = log_p.exp()
        ent = (-(p * log_p).sum()).clamp(min=0.0)
        return float(ent.item())

    def observe_logits(self, logits: torch.Tensor, *, in_thinking: bool = True) -> dict[str, Any]:
        """1 ステップのロジットを観測し、MTI 介入フラグと EAT 思考早期終了フラグを返す."""
        ent = self.shannon_entropy_from_logits(logits)
        self._ema = ent if self._ema is None else (self.ema_alpha * ent + (1.0 - self.ema_alpha) * self._ema)

        self.trace.steps_observed += 1
        if in_thinking:
            self.trace.think_steps += 1
        self.trace.entropy_history.append(round(ent, 4))
        self.trace.final_ema_entropy = round(self._ema, 4)
        self.trace.mean_entropy = round(sum(self.trace.entropy_history) / len(self.trace.entropy_history), 4)

        self._recent_entropies.append(ent)
        if len(self._recent_entropies) > self.stable_window:
            self._recent_entropies.pop(0)

        # MTI: 不確実性が局在する高エントロピー分岐点を検知
        mti_intervene = ent >= self.high_entropy_mti_thresh
        if mti_intervene:
            self.trace.mti_high_entropy_nodes += 1

        # EAT: 思考がある程度進み、エントロピー EMA が低水準で安定収束したら早期終了を提案
        if in_thinking and self._ema <= self.low_entropy_thresh:
            self._low_streak += 1
        else:
            self._low_streak = 0

        should_exit = False
        if (
            in_thinking
            and self.trace.think_steps >= self.min_think_tokens
            and self._low_streak >= self.stable_window
        ):
            mean_w = sum(self._recent_entropies) / len(self._recent_entropies)
            var_w = sum((v - mean_w) ** 2 for v in self._recent_entropies) / len(self._recent_entropies)
            if var_w <= 0.08:
                should_exit = True
                self.trace.early_exited = True
                self.trace.exit_reason = f"eat_entropy_converged(ema={self._ema:.3f},var={var_w:.4f})"

        return {
            "entropy": round(ent, 4),
            "ema_entropy": round(self._ema, 4),
            "mti_intervene": mti_intervene,
            "should_exit_thinking": should_exit,
        }

    def detect_refrain_redundancy(self, think_text: str) -> bool:
        """REFRAIN 式: 思考テキスト内の冗長な再確認ループや同一文反復を検知する."""
        if len(think_text) < 120:
            return False
        if len(_REFRAIN_LOOP_RE.findall(think_text)) >= self.max_refrain_repeats:
            self.trace.early_exited = True
            self.trace.exit_reason = "refrain_reflection_loop"
            return True
        # 同一 40 文字以上の文が 2 回以上出現したら冗長ループと判定
        sents = [s.strip() for s in re.split(r"[\n。\.!?]+", think_text) if len(s.strip()) >= 36]
        seen: set[str] = set()
        for s in sents:
            if s in seen:
                self.trace.early_exited = True
                self.trace.exit_reason = "refrain_duplicate_reasoning"
                return True
            seen.add(s)
        return False


@torch.no_grad()
def generate_with_eat_mti(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int = 256,
    min_think_tokens: int = 24,
    low_entropy_thresh: float = 0.35,
    high_entropy_mti_thresh: float = 1.65,
    stable_window: int = 10,
    enable_eat: bool = True,
) -> dict[str, Any]:
    """既存 HF CausalLM（再学習ゼロ・KVキャッシュ再利用）上で EAT 早期終了 + MTI 計測を実行する.

    思考区間 (`<think>...</think>`) 中に Shannon エントロピー EMA が低水準に収束安定、
    または REFRAIN 冗長反復を検知した瞬間に `</think>\\n` を自動注入して回答フェーズへ即移行する。
    """
    t0 = time.perf_counter()
    dev = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(dev)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    close_think_ids = tokenizer.encode("</think>\n", add_special_tokens=False)
    ctrl = EntropyAdaptiveController(
        low_entropy_thresh=low_entropy_thresh,
        high_entropy_mti_thresh=high_entropy_mti_thresh,
        stable_window=stable_window,
        min_think_tokens=min_think_tokens,
    )

    out = model(input_ids=input_ids, use_cache=True)
    past = out.past_key_values
    next_logits = out.logits[:, -1, :]

    generated_ids: list[int] = []
    in_thinking = "<think>" in prompt and "</think>" not in prompt
    forced_closed = False

    for _ in range(max_new_tokens):
        step_info = ctrl.observe_logits(next_logits, in_thinking=in_thinking)

        # MTI: 高エントロピー分岐点では必ず厳密 Greedy（argmax）で確信度の高い分岐を選択
        tok_id = int(torch.argmax(next_logits, dim=-1).item())
        generated_ids.append(tok_id)
        if eos_id is not None and tok_id == int(eos_id):
            break

        # 現在までのテキストで思考区間開閉・REFRAIN 反復を確認
        cur_txt = tokenizer.decode(generated_ids, skip_special_tokens=False)
        if "<think>" in cur_txt and "</think>" not in cur_txt:
            in_thinking = True
        if "</think>" in cur_txt:
            in_thinking = False

        # EAT または REFRAIN による早期思考終了 → `</think>\n` をキャッシュへ即時注入して回答開始！
        if enable_eat and in_thinking and not forced_closed:
            trigger_eat = step_info["should_exit_thinking"]
            trigger_ref = (len(generated_ids) >= min_think_tokens) and ctrl.detect_refrain_redundancy(cur_txt)
            if (trigger_eat or trigger_ref) and close_think_ids:
                forced_closed = True
                in_thinking = False
                inj = torch.tensor([close_think_ids], dtype=torch.long, device=dev)
                generated_ids.extend(close_think_ids)
                # 直前トークン + 注入トークンをまとめて 1 パスで KV 反映
                feed = torch.cat([torch.tensor([[tok_id]], dtype=torch.long, device=dev), inj], dim=1)
                out = model(input_ids=feed, past_key_values=past, use_cache=True)
                past = out.past_key_values
                next_logits = out.logits[:, -1, :]
                continue

        next_in = torch.tensor([[tok_id]], dtype=torch.long, device=dev)
        out = model(input_ids=next_in, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_logits = out.logits[:, -1, :]

    full_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    clean_answer = re.sub(r"<think>.*?</think>", "", full_text, flags=re.DOTALL).strip()
    return {
        "text": full_text,
        "answer": clean_answer,
        "generated_tokens": len(generated_ids),
        "think_steps": ctrl.trace.think_steps,
        "early_exited": ctrl.trace.early_exited,
        "exit_reason": ctrl.trace.exit_reason,
        "mti_high_entropy_nodes": ctrl.trace.mti_high_entropy_nodes,
        "mean_entropy": ctrl.trace.mean_entropy,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
