"""Titans / Test-Time Training (TTT) 風のニューラル長期記憶モジュール.

Google Research の「Titans: Learning to Memorize at Test Time」の核心メカニズムを
軽量かつ純 PyTorch で実装しています:
- 推論（テスト）の最中に、メモリ用の Fast Weights (W1, W2) をオンラインで更新する。
- 「驚き度（Surprise）」＝ 自己教師あり記憶損失 0.5 * ||M(k) - v||^2 の勾配。
- モメンタム（過去の驚きを引き継ぐ）と適応的忘却ゲート（古いノイズを忘れる）を備える。
- 解析的勾配（手動バックプロパゲーション）で更新するため、torch.no_grad() の推論中でも
  autograd オーバーヘッドなしで高速・安全に重みを更新できる。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.frontier_theories import miras_attentional_bias_loss_and_grad


@dataclass
class LayerMemoryState:
    """1層分の推論時 Fast Weights と驚きモメンタム状態."""

    w1: torch.Tensor  # (B, d_model, d_mem)
    w2: torch.Tensor  # (B, d_mem, d_model)
    s1: torch.Tensor  # w1 用の驚きモメンタム
    s2: torch.Tensor  # w2 用の驚きモメンタム
    slot_mask1: torch.Tensor | None = None  # s2_slot モード用の既占有座標マスク
    slot_mask2: torch.Tensor | None = None
    steps: int = 0
    last_surprise: float = 0.0
    last_loss: float = 0.0


def _s2_filter_fast_update(
    delta: torch.Tensor,
    *,
    drop_top_svd: int = 1,
    keep_frac: float = 0.20,
    ternary: bool = True,
    frozen_mask: torch.Tensor | None = None,
    iso_norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """$S^2$-Ternary 則を推論時 Fast-Weight 更新 (B, R, C) に適用する.

    1. Spectral De-Spiking: 共通モードの低ランク干渉スパイク（上位特異成分）を除去
    2. Coordinate Sparsification: 絶対値上位 keep_frac のみ抽出（背景ドリフト海を消去）
    3. Ternary Amplitude Regulation: 活性座標を sign * row_active_RMS へ 3 値化
    4. Exact Iso-Norm: ステップ幅（Frobenius ノルム）を保存し、純粋な幾何改善のみを適用
    """
    bsz, rows, cols = delta.shape
    out = torch.zeros_like(delta)
    chosen = torch.zeros(delta.shape, dtype=torch.bool, device=delta.device)

    for b in range(bsz):
        d0 = delta[b]
        orig_norm = d0.norm()
        if orig_norm < 1e-10:
            continue
        d = d0.clone()

        if drop_top_svd > 0 and min(rows, cols) >= drop_top_svd + 2:
            # 高速かつ正確な小行列 SVD（d_model<=1024 の推論時記憶では極高速）
            U, S, Vh = torch.linalg.svd(d, full_matrices=False)
            k_drop = min(drop_top_svd, S.numel() - 1)
            spike = (U[:, :k_drop] * S[:k_drop]) @ Vh[:k_drop, :]
            cand = d - spike
            # 1トークン等で元々完全に低ランクだった場合は全消去を避けて安全にスキップ
            if cand.norm() > orig_norm * 0.15:
                d = cand

        fmask = None
        if frozen_mask is not None:
            fmask = frozen_mask[b]
            free_ratio = float((~fmask).float().mean().item())
            # 空きスロットが十分残っている間のみ排他保護（満杯時はソフトに再開放）
            if free_ratio >= keep_frac * 0.5:
                d = torch.where(fmask, torch.zeros_like(d), d)
            else:
                fmask = None

        abs_d = d.abs().flatten()
        k = max(1, int(keep_frac * abs_d.numel()))
        if k < abs_d.numel():
            thresh = torch.topk(abs_d, k, largest=True, sorted=False).values.min().clamp(min=1e-12)
            mask = d.abs() >= thresh
        else:
            mask = d.abs() > 0
        if fmask is not None:
            mask = mask & (~fmask)

        if ternary:
            active_f = mask.float()
            row_sq = (d.pow(2) * active_f).sum(dim=1, keepdim=True)
            row_cnt = active_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            row_rms = (row_sq / row_cnt).sqrt()
            sgn = torch.where(d >= 0, torch.ones_like(d), -torch.ones_like(d))
            t = sgn * active_f * row_rms
        else:
            t = torch.where(mask, d, torch.zeros_like(d))

        t_norm = t.norm()
        if iso_norm and t_norm > 1e-10:
            t = t * (orig_norm / t_norm)
        out[b] = t
        chosen[b] = mask
    return out, chosen


class ModelMemoryState:
    """全層の Titans NeuralMemory 状態を束ねるコンテナ."""

    def __init__(self, layers: list[LayerMemoryState | None]) -> None:
        self.layers = layers

    @property
    def active_layers(self) -> list[LayerMemoryState]:
        return [s for s in self.layers if s is not None]

    def summary(self) -> str:
        active = self.active_layers
        if not active:
            return "neural_memory=off"
        avg_surprise = sum(s.last_surprise for s in active) / len(active)
        avg_loss = sum(s.last_loss for s in active) / len(active)
        steps = active[0].steps
        return f"neural_memory=on | layers={len(active)} | updates={steps} | surprise={avg_surprise:.4f} | mem_loss={avg_loss:.4f}"


class NeuralMemory(nn.Module):
    """推論時に重み（Fast Weights）をオンライン更新できるニューラル長期記憶層."""

    def __init__(
        self,
        d_model: int,
        d_mem: int | None = None,
        base_lr: float = 0.8,
        dropout: float = 0.0,
        memory_mode: str = "dense",  # "dense" | "s2_sparse" | "s2_ternary" | "s2_slot"
        s2_keep_frac: float = 0.20,
        s2_drop_svd: int = 1,
        meta_train_chunks: int = 1,  # >1 のとき学習中に因果チャンク単位で微分可能 Fast-Weight メタ学習を実施
        attentional_bias: str = "l2",  # "l2" | "miras_huber" (Google MIRAS Yaad 頑健損失)
        miras_huber_delta: float = 0.5,
    ) -> None:
        super().__init__()
        if memory_mode not in ("dense", "s2_sparse", "s2_ternary", "s2_slot"):
            raise ValueError(f"未知の memory_mode: {memory_mode}")
        if attentional_bias not in ("l2", "miras_huber"):
            raise ValueError(f"未知の attentional_bias: {attentional_bias}")
        self.d_model = d_model
        self.d_mem = d_mem or max(32, d_model // 2)
        self.base_lr = base_lr
        self.memory_mode = memory_mode
        self.s2_keep_frac = s2_keep_frac
        self.s2_drop_svd = s2_drop_svd
        self.meta_train_chunks = max(1, int(meta_train_chunks))
        self.attentional_bias = attentional_bias
        self.miras_huber_delta = float(miras_huber_delta)

        # 記憶の読み書き用射影（事前学習で「何を覚えてどう引き出すか」を学ぶ）
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # 入力依存の動的ゲート: [忘却率 alpha, モメンタム eta, 学習率スケール theta]
        self.gate_proj = nn.Linear(d_model, 3, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        # 初期値: 忘却は小さめ (sigmoid(-3)≈0.05), モメンタム中程度 (0.5), 学習率スケール中程度 (0.5)
        with torch.no_grad():
            self.gate_proj.bias.copy_(torch.tensor([-3.0, 0.0, 0.0]))

        # Fast Weights の学習可能な初期値（メタ学習される初期記憶状態）
        # 小さすぎる 0.02 初期化だと d_w1 = k^T (err @ w2^T) が極小化して 1 チャンク記憶が効かないため、
        # Xavier 準拠の適度な初期スケールで Fast Weight 勾配を健全に保つ。
        w1_std = 0.5 / (d_model ** 0.5)
        w2_std = 0.5 / (self.d_mem ** 0.5)
        self.init_w1 = nn.Parameter(torch.randn(d_model, self.d_mem) * w1_std)
        self.init_w2 = nn.Parameter(torch.randn(self.d_mem, d_model) * w2_std)

        # 残差出力への混合スケール（初期 0.25 から始めて学習で自動調整）
        self.mix_scale = nn.Parameter(torch.tensor(0.25))
        self.dropout = nn.Dropout(dropout)

    def create_state(self, batch_size: int, device: torch.device, dtype: torch.dtype, *, differentiable: bool = False) -> LayerMemoryState:
        """新しい会話・文書処理セッション用に初期 Fast Weights を複製する."""
        if differentiable:
            w1 = self.init_w1.to(device=device, dtype=torch.float32).unsqueeze(0).expand(batch_size, -1, -1)
            w2 = self.init_w2.to(device=device, dtype=torch.float32).unsqueeze(0).expand(batch_size, -1, -1)
        else:
            w1 = self.init_w1.detach().to(device=device, dtype=torch.float32).unsqueeze(0).expand(batch_size, -1, -1).clone()
            w2 = self.init_w2.detach().to(device=device, dtype=torch.float32).unsqueeze(0).expand(batch_size, -1, -1).clone()
        use_slots = self.memory_mode == "s2_slot"
        return LayerMemoryState(
            w1=w1,
            w2=w2,
            s1=torch.zeros_like(w1),
            s2=torch.zeros_like(w2),
            slot_mask1=torch.zeros(w1.shape, dtype=torch.bool, device=device) if use_slots else None,
            slot_mask2=torch.zeros(w2.shape, dtype=torch.bool, device=device) if use_slots else None,
        )

    @staticmethod
    def _memory_forward(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast Weights による 2層 SiLU MLP: M(x) = SiLU(x @ W1) @ W2."""
        z = torch.bmm(x, w1)  # (B, T, d_mem)
        sig = torch.sigmoid(z)
        h = z * sig  # SiLU(z)
        out = torch.bmm(h, w2)  # (B, T, d_model)
        return out, z, sig

    def _compute_mem_loss_and_grads(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        theta_tok: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, float, float]:
        """自己教師あり連想記憶損失（L2 または MIRAS Huber 頑健損失）の解析的勾配 (dW1, dW2) を計算する.

        `theta_tok` (B, T, 1) が与えられた場合、トークン単位の選択的書き込みゲートを適用し、
        無関係なフィラートークンを抑えて重要情報のみ Fast Weights へ書き込む。
        """
        pred, z, sig = self._memory_forward(k, w1, w2)
        h = z * sig
        # (B, T, d_model)
        err = pred - v
        loss_elem, err_grad = miras_attentional_bias_loss_and_grad(
            err,
            bias_type=self.attentional_bias,
            huber_delta=self.miras_huber_delta,
        )
        norm_factor = float(k.size(1) * self.d_model)
        loss_val = float((loss_elem.sum() / max(1.0, k.size(0) * norm_factor)).item())

        # トークン単位の選択的書き込みゲート (B, T, 1) を適用
        scale_t = float(max(1, k.size(1))) ** 0.5
        if theta_tok is not None:
            d_pred = (err_grad * theta_tok) / scale_t
        else:
            d_pred = err_grad / scale_t
        d_w2 = torch.bmm(h.transpose(1, 2), d_pred)  # (B, d_mem, d_model)

        d_h = torch.bmm(d_pred, w2.transpose(1, 2))  # (B, T, d_mem)
        # SiLU'(z) = sig * (1 + z * (1 - sig))
        silu_grad = sig * (1.0 + z * (1.0 - sig))
        d_z = d_h * silu_grad
        d_w1 = torch.bmm(k.transpose(1, 2), d_z)  # (B, d_model, d_mem)

        # 暴走防止のノルム上限クリップ（微小勾配を殺さず、過大スパイクだけ抑制）
        g1_norm = d_w1.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
        g2_norm = d_w2.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
        surprise = float((g1_norm.mean() + g2_norm.mean()).item())
        d_w1 = d_w1 * (g1_norm.clamp(max=2.0) / g1_norm)
        d_w2 = d_w2 * (g2_norm.clamp(max=2.0) / g2_norm)
        return d_w1, d_w2, loss_val, surprise

    def memorize(self, x: torch.Tensor, state: LayerMemoryState) -> tuple[float, float]:
        """推論時（Test-Time）に x から驚き度を計算し、トークン単位選択的ゲートで Fast Weights を更新する."""
        with torch.no_grad():
            k = F.normalize(self.k_proj(x).float(), dim=-1)
            v = self.v_proj(x).float()

            # トークン単位ゲート (B, T, 3): 忘却 alpha / モメンタム eta はチャンク平均、書き込み強度 theta_tok はトークン別！
            gates_tok = torch.sigmoid(self.gate_proj(x).float())  # (B, T, 3)
            alpha = gates_tok[:, :, 0].mean(dim=1, keepdim=True).unsqueeze(-1) * 0.05
            eta = gates_tok[:, :, 1].mean(dim=1, keepdim=True).unsqueeze(-1) * 0.6
            theta_tok = gates_tok[:, :, 2:3] * self.base_lr  # (B, T, 1)

            d_w1, d_w2, loss_val, surprise = self._compute_mem_loss_and_grads(
                k, v, state.w1, state.w2, theta_tok=theta_tok
            )

            # Titans 更新則:
            # S_t = eta * S_{t-1} - dW (dW にトークン別 theta_tok が統合済み)
            # W_t = (1 - alpha) * W_{t-1} + S_t
            state.s1.mul_(eta).add_(d_w1, alpha=-1.0)
            state.s2.mul_(eta).add_(d_w2, alpha=-1.0)

            if self.memory_mode == "dense":
                upd1, upd2 = state.s1, state.s2
                state.w1.mul_(1.0 - alpha).add_(upd1)
                state.w2.mul_(1.0 - alpha).add_(upd2)
            else:
                use_ternary = self.memory_mode in ("s2_ternary", "s2_slot")
                f1 = state.slot_mask1 if self.memory_mode == "s2_slot" else None
                f2 = state.slot_mask2 if self.memory_mode == "s2_slot" else None
                upd1, m1 = _s2_filter_fast_update(
                    state.s1,
                    drop_top_svd=self.s2_drop_svd,
                    keep_frac=self.s2_keep_frac,
                    ternary=use_ternary,
                    frozen_mask=f1,
                    iso_norm=True,
                )
                upd2, m2 = _s2_filter_fast_update(
                    state.s2,
                    drop_top_svd=self.s2_drop_svd,
                    keep_frac=self.s2_keep_frac,
                    ternary=use_ternary,
                    frozen_mask=f2,
                    iso_norm=True,
                )
                if self.memory_mode == "s2_slot":
                    # 既占有スロットにも穏やかな長期減衰 (alpha * 0.1) を残して ±1.5 張り付きを防止し、
                    # 占有率が 85% を超えたら絶対値が小さい弱スロット下位 25% を自動解放して循環利用する。
                    for w_attr, m_attr, upd, new_m in (
                        ("w1", "slot_mask1", upd1, m1),
                        ("w2", "slot_mask2", upd2, m2),
                    ):
                        w_cur = getattr(state, w_attr)
                        s_mask = getattr(state, m_attr)
                        if s_mask is not None:
                            occ = float(s_mask.float().mean().item())
                            if occ >= 0.85:
                                # 既占有のうち重み絶対値が小さい下位 25% を解放して新記憶の空きを作る
                                flat_abs = torch.where(s_mask, w_cur.abs(), torch.full_like(w_cur, float("inf"))).flatten(1)
                                n_occ = int(s_mask[0].sum().item())
                                k_rel = max(1, int(n_occ * 0.25))
                                rel_thresh = torch.topk(flat_abs, k_rel, dim=1, largest=False, sorted=False).values.max(dim=1).values
                                release = s_mask & (w_cur.abs() <= rel_thresh.view(-1, 1, 1))
                                s_mask &= ~release
                            decay = torch.where(s_mask, 1.0 - alpha * 0.1, 1.0 - alpha)
                            w_cur.mul_(decay).add_(upd)
                            s_mask |= new_m
                        else:
                            w_cur.mul_(1.0 - alpha).add_(upd)
                else:
                    state.w1.mul_(1.0 - alpha).add_(upd1)
                    state.w2.mul_(1.0 - alpha).add_(upd2)

            state.w1.clamp_(-1.5, 1.5)
            state.w2.clamp_(-1.5, 1.5)
            state.steps += 1
            state.last_surprise = surprise
            state.last_loss = loss_val
            return surprise, loss_val

    def _meta_ttt_forward(self, x: torch.Tensor) -> torch.Tensor:
        """学習時用の因果チャンク単位・微分可能 Fast-Weight メタ記憶（真の TTT / Titans 学習）.

        各チャンク c について:
          1. 直前チャンクまでの Fast Weights (w1, w2) から読み出す（未来リークゼロ）
          2. チャンク c の (k_c, v_c) に対する連想記憶損失の解析的勾配で (w1, w2) を微分可能更新
        これにより k_proj / v_proj / q_proj / gate_proj / out_proj 全員に Next-Token Loss の勾配が流れる。
        """
        bsz, seq_len, _ = x.shape
        n_chunks = min(self.meta_train_chunks, max(1, seq_len // 4))
        if n_chunks <= 1:
            q = F.normalize(self.q_proj(x).float(), dim=-1)
            w1 = self.init_w1.float().unsqueeze(0).expand(bsz, -1, -1)
            w2 = self.init_w2.float().unsqueeze(0).expand(bsz, -1, -1)
            mem_out, _, _ = self._memory_forward(q, w1, w2)
            return mem_out

        chunk_size = (seq_len + n_chunks - 1) // n_chunks
        w1 = self.init_w1.float().unsqueeze(0).expand(bsz, -1, -1)
        w2 = self.init_w2.float().unsqueeze(0).expand(bsz, -1, -1)
        s1 = torch.zeros_like(w1)
        s2 = torch.zeros_like(w2)
        outs: list[torch.Tensor] = []

        for start in range(0, seq_len, chunk_size):
            xc = x[:, start : start + chunk_size, :]
            qc = F.normalize(self.q_proj(xc).float(), dim=-1)
            mem_c, _, _ = self._memory_forward(qc, w1, w2)
            outs.append(mem_c)

            if start + chunk_size >= seq_len:
                break

            # 推論時 memorize() と同一のトークン単位選択的書き込み＋モメンタム付き Titans 更新則
            w1, w2, s1, s2 = self.differentiable_memorize_step(xc, w1, w2, s1, s2)

        return torch.cat(outs, dim=1)

    def differentiable_memorize_step(
        self,
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        s1: torch.Tensor,
        s2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """チャンク跨ぎ Meta-TTT 学習用の 1 ステップ微分可能 Fast-Weight 更新（トークン単位選択的ゲート）."""
        bsz = x.size(0)
        kc = F.normalize(self.k_proj(x).float(), dim=-1)
        vc = self.v_proj(x).float()
        gates_tok = torch.sigmoid(self.gate_proj(x).float())  # (B, T, 3)
        alpha = gates_tok[:, :, 0].mean(dim=1, keepdim=True).unsqueeze(-1) * 0.05
        eta = gates_tok[:, :, 1].mean(dim=1, keepdim=True).unsqueeze(-1) * 0.6
        theta_tok = gates_tok[:, :, 2:3] * self.base_lr  # (B, T, 1)

        pred, z, sig = self._memory_forward(kc, w1, w2)
        h = z * sig
        _, err_grad = miras_attentional_bias_loss_and_grad(
            pred - vc,
            bias_type=self.attentional_bias,
            huber_delta=self.miras_huber_delta,
        )
        d_pred = (err_grad * theta_tok) / (float(max(1, kc.size(1))) ** 0.5)
        d_w2 = torch.bmm(h.transpose(1, 2), d_pred)
        d_h = torch.bmm(d_pred, w2.transpose(1, 2))
        d_z = d_h * (sig * (1.0 + z * (1.0 - sig)))
        d_w1 = torch.bmm(kc.transpose(1, 2), d_z)

        g1_norm = d_w1.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
        g2_norm = d_w2.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
        d_w1 = d_w1 * (g1_norm.clamp(max=2.0) / g1_norm)
        d_w2 = d_w2 * (g2_norm.clamp(max=2.0) / g2_norm)

        s1_new = eta * s1 - d_w1
        s2_new = eta * s2 - d_w2

        if self.memory_mode != "dense" and self.s2_keep_frac < 1.0:
            with torch.no_grad():
                k1 = max(1, int(self.s2_keep_frac * s1_new[0].numel()))
                th1 = torch.topk(s1_new.abs().flatten(1), k1, dim=1, largest=True, sorted=False).values.min(dim=1).values
                m1 = (s1_new.abs() >= th1.view(bsz, 1, 1).clamp(min=1e-12)).float()
                k2 = max(1, int(self.s2_keep_frac * s2_new[0].numel()))
                th2 = torch.topk(s2_new.abs().flatten(1), k2, dim=1, largest=True, sorted=False).values.min(dim=1).values
                m2 = (s2_new.abs() >= th2.view(bsz, 1, 1).clamp(min=1e-12)).float()
            upd1, upd2 = s1_new * m1, s2_new * m2
        else:
            upd1, upd2 = s1_new, s2_new

        w1_new = ((1.0 - alpha) * w1 + upd1).clamp(-1.5, 1.5)
        w2_new = ((1.0 - alpha) * w2 + upd2).clamp(-1.5, 1.5)
        return w1_new, w2_new, s1_new, s2_new

    def forward(
        self,
        x: torch.Tensor,
        state: LayerMemoryState | None = None,
        update_memory: bool = True,
    ) -> torch.Tensor:
        """記憶から読み出し、推論時（state が渡されたとき）は Fast Weights をその場で更新する."""
        bsz = x.size(0)
        orig_dtype = x.dtype

        if state is None:
            if self.meta_train_chunks > 1 and x.size(1) >= 8:
                mem_out = self._meta_ttt_forward(x)
            else:
                # 従来の事前学習時: メタ初期重み (init_w1, init_w2) のみで順伝播
                q = F.normalize(self.q_proj(x).float(), dim=-1)
                w1 = self.init_w1.float().unsqueeze(0).expand(bsz, -1, -1)
                w2 = self.init_w2.float().unsqueeze(0).expand(bsz, -1, -1)
                mem_out, _, _ = self._memory_forward(q, w1, w2)
        else:
            # 推論時またはチャンク跨ぎ微分可能メタ学習時:
            # 現在の Fast Weights から記憶を引き出したあと、新しい入力を驚き度で記憶更新
            q = F.normalize(self.q_proj(x).float(), dim=-1)
            mem_out, _, _ = self._memory_forward(q, state.w1, state.w2)
            if update_memory:
                if self.training:
                    w1_n, w2_n, s1_n, s2_n = self.differentiable_memorize_step(x, state.w1, state.w2, state.s1, state.s2)
                    state.w1, state.w2, state.s1, state.s2 = w1_n, w2_n, s1_n, s2_n
                    state.steps += 1
                else:
                    self.memorize(x, state)

        out = self.out_proj(mem_out.to(orig_dtype))
        return self.dropout(out) * self.mix_scale
