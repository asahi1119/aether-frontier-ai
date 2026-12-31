"""PHOTON / Tsumuji 研究のノウハウを組み込んだ量子化 KV キャッシュ.

PHOTON 研究で実証された3つの重要知見を PyTorch でゼロから実装しています:
1. Walsh-Hadamard 回転（WHT）:
   q4_0 量子化の前に K/V を直交回転して外れ値を全次元へ分散させる。
   （回転なしの q4_0 は精度が大きく落ちる一方、回転あり q4_0 は f16 に匹敵する）
2. Attention Sink（先頭トークン）の高精度保護:
   先頭数トークン（attention sink）は注意の受け皿として極めて重要なため、
   量子化せず fp16/bf16 のまま保持する（先頭を量子化すると注意誤差が約2倍に増える知見に対応）。
3. グループ対称 4bit / 8bit 量子化（q4_0 / q8_0）:
   ブロック（group_size 要素）ごとに fp16 スケールを持ち、KV メモリを大幅に削減する。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}
_U4_LUT_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_HAYATE2D_CB_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_HAYATE2D_LUT_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def _get_hayate2d_codebook(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """HayateQuant (Folded Rotation) 着想の 2D 標準正規分布 N(0, I_2) 最適 Lloyd-Max 16 点コードブック (16, 2).

    WHT 直交回転後の標準化座標ペア (x_{2j}, x_{2j+1}) ~ N(0, I_2) に対し、
    1+5+10 同心リング最適 2D 格子 (4-bit/pair = 2.0-bit/elem) で量子化することで、
    同ビット数の最適 1D 2-bit スカラー量子化 (MSE=0.1178) より約 7.8% 低い 2D MSE (0.1086) を実現する。
    """
    key = (str(device), dtype)
    cb = _HAYATE2D_CB_CACHE.get(key)
    if cb is None:
        pts: list[tuple[float, float]] = [
            (+0.00254, +0.00921),
            (+0.86057, -0.20770),
            (+0.48205, +0.73777),
            (-0.55793, +0.66240),
            (-0.80118, -0.32596),
            (+0.07332, -0.85818),
            (+1.62459, +0.65218),
            (+1.03316, +1.71472),
            (-0.15848, +1.68778),
            (-1.34907, +1.50677),
            (-1.64971, +0.38592),
            (-1.87433, -0.76016),
            (-0.90649, -1.41964),
            (+0.06063, -2.01638),
            (+1.06718, -1.36441),
            (+1.92982, -0.53760),
        ]
        cb = torch.tensor(pts, device=device, dtype=dtype).contiguous()
        _HAYATE2D_CB_CACHE[key] = cb
    return cb


def _get_hayate2d_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """uint8 (2 ペア = 4 要素をパック) -> 4 要素 (256, 4) へ一撃展開する事前計算 LUT."""
    key = (str(device), dtype)
    lut = _HAYATE2D_LUT_CACHE.get(key)
    if lut is None:
        cb = _get_hayate2d_codebook(device, dtype)  # (16, 2)
        b = torch.arange(256, device=device, dtype=torch.long)
        p0 = cb[b & 0x0F]          # (256, 2)
        p1 = cb[(b >> 4) & 0x0F]   # (256, 2)
        lut = torch.cat((p0, p1), dim=-1).contiguous()  # (256, 4)
        _HAYATE2D_LUT_CACHE[key] = lut
    return lut


def _quantize_hayate_2d(x: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Folded-2D ペア結合コードブック量子化 (2.0-bit/elem 実パック: 4 要素 -> 1 uint8 byte).

    Args:
        x: (..., D) WHT 回転済みテンソル（D は 4 の倍数）
    Returns:
        (packed [..., D // 4] uint8, rms_scales [..., D // eff_group, 1] fp16)
    """
    dim = x.shape[-1]
    if dim % 4 != 0:
        raise ValueError(f"HayateQuant Folded-2D は head_dim が 4 の倍数である必要があります (dim={dim})。")
    eff_group = min(group_size, dim)
    if dim % eff_group != 0 or eff_group % 4 != 0:
        eff_group = dim

    grouped = x.float().view(*x.shape[:-1], dim // eff_group, eff_group)
    # WHT 後の各グループを単位 RMS に正規化してから 2D ペア (..., G, eff_group//2, 2) へ折畳む
    rms = grouped.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
    normed = grouped / rms
    pairs = normed.reshape(*x.shape[:-1], dim // 2, 2)

    cb = _get_hayate2d_codebook(x.device, torch.float32)  # (16, 2)
    # ||p - c||^2 = ||p||^2 + ||c||^2 - 2 p·c で最近傍 2D コードブック ID (0..15) を一括検索
    cb_norm2 = cb.pow(2).sum(dim=-1)  # (16,)
    dist2 = pairs.pow(2).sum(dim=-1, keepdim=True) + cb_norm2 - 2.0 * F.linear(pairs, cb)
    codes = dist2.argmin(dim=-1).to(torch.uint8)  # (..., D // 2)

    # 2 ペア (4 要素) を 1 byte にパック (2.0 bit/elem)
    lo = codes[..., 0::2]
    hi = codes[..., 1::2]
    packed = (lo & 0x0F) | ((hi & 0x0F) << 4)  # (..., D // 4) uint8
    return packed, rms.to(torch.float16)


def _dequantize_hayate_2d(
    packed: torch.Tensor,
    rms_scales: torch.Tensor,
    dim: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Folded-2D パック済みテンソル (..., D // 4) を 256×4 LUT 1 発で元形状へ高速復元する."""
    n_groups = rms_scales.shape[-2]
    eff_group = dim // n_groups
    lut = _get_hayate2d_lut(packed.device, dtype)
    unpacked = F.embedding(packed.to(torch.int32), lut).reshape(*packed.shape[:-1], n_groups, eff_group)
    return (unpacked * rms_scales.to(dtype)).reshape(*packed.shape[:-1], dim)


def _get_hadamard_matrix(dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """正規化 Walsh-Hadamard 直交行列 H_dim (dim, dim) をキャッシュ取得する（H = H^T = H^-1）."""
    key = (dim, str(device), dtype)
    mat = _HADAMARD_CACHE.get(key)
    if mat is None:
        h = torch.ones((1, 1), dtype=torch.float32)
        n = 1
        while n < dim:
            h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
            n *= 2
        h = h * (1.0 / math.sqrt(dim))
        mat = h.to(device=device, dtype=dtype).contiguous()
        _HADAMARD_CACHE[key] = mat
    return mat


def _get_u4_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """uint8 (0..255) -> 2 個の 4bit 対称値 (lo, hi in [-8, 7]) へ一撃変換する 256x2 LUT."""
    key = (str(device), dtype)
    lut = _U4_LUT_CACHE.get(key)
    if lut is None:
        b = torch.arange(256, dtype=torch.int64)
        lo = (b & 0x0F) - 8
        hi = ((b >> 4) & 0x0F) - 8
        lut = torch.stack((lo, hi), dim=-1).to(device=device, dtype=dtype).contiguous()
        _U4_LUT_CACHE[key] = lut
    return lut


def hadamard_transform(x: torch.Tensor) -> torch.Tensor:
    """正規化 Walsh-Hadamard 変換（WHT）を最終次元に適用する.

    最終次元 D は 2 のべき乗である必要がある。
    正規化されているため自己逆変換（hadamard_transform(hadamard_transform(x)) == x）かつ
    内積保存（<Wx, Wy> == <x, y>）が成り立つ。
    dim <= 512 では固定直交行列キャッシュとの 1 発 F.linear で高速化する。
    """
    dim = x.shape[-1]
    if dim <= 1:
        return x
    if dim & (dim - 1) != 0:
        raise ValueError(f"Walsh-Hadamard 変換には最終次元が 2 のべき乗である必要があります (dim={dim})。")

    if dim <= 512:
        h_mat = _get_hadamard_matrix(dim, x.device, x.dtype)
        return F.linear(x, h_mat)

    orig_dtype = x.dtype
    h = x.float()
    step = 1
    while step < dim:
        h = h.view(*x.shape[:-1], dim // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2)
        step *= 2
    h = h.reshape_as(x) * (1.0 / math.sqrt(dim))
    return h.to(orig_dtype)


def _quantize_symmetric(
    x: torch.Tensor,
    bits: int,
    group_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """最終次元を group_size ごとに分割して対称量子化する（q8_0 / q4_0 相当）.

    Returns:
        (q_packed, scales)
        - bits == 8: q_packed は int8 (..., D), scales は fp16 (..., D // group_size, 1)
        - bits == 4: q_packed は uint8 (..., D // 2) に 2 値ずつパック（4bit 実メモリ節約）
    """
    dim = x.shape[-1]
    eff_group = min(group_size, dim)
    if dim % eff_group != 0:
        eff_group = dim

    grouped = x.float().view(*x.shape[:-1], dim // eff_group, eff_group)
    qmax = (1 << (bits - 1)) - 1  # 8bit -> 127, 4bit -> 7
    max_abs = grouped.abs().amax(dim=-1, keepdim=True)
    scales = (max_abs / float(qmax)).clamp(min=1e-8)
    q = torch.round(grouped / scales).clamp(-qmax, qmax).to(torch.int8)

    if bits == 8:
        return q.reshape(*x.shape[:-1], dim), scales.to(torch.float16)

    # bits == 4: [-7, 7] を +8 で [1, 15] にシフトし、偶数・奇数要素を 1 byte にパック
    q_flat = q.reshape(*x.shape[:-1], dim)
    q_u4 = (q_flat + 8).to(torch.uint8)
    lo = q_u4[..., 0::2]
    hi = q_u4[..., 1::2]
    packed = (lo & 0x0F) | ((hi & 0x0F) << 4)
    return packed, scales.to(torch.float16)


def _dequantize_symmetric(
    q_packed: torch.Tensor,
    scales: torch.Tensor,
    bits: int,
    dim: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """_quantize_symmetric で圧縮したテンソルを元の形状へ逆量子化する（4bit は 256x2 LUT で 1 発展開）."""
    n_groups = scales.shape[-2]
    eff_group = dim // n_groups

    if bits == 8:
        q = q_packed.view(*q_packed.shape[:-1], n_groups, eff_group).to(dtype)
        return (q * scales.to(dtype)).reshape(*q_packed.shape[:-1], dim)

    lut = _get_u4_lut(q_packed.device, dtype)
    q_flat = F.embedding(q_packed.to(torch.int32), lut).reshape(*q_packed.shape[:-1], n_groups, eff_group)
    return (q_flat * scales.to(dtype)).reshape(*q_packed.shape[:-1], dim)


@dataclass
class KVCacheConfig:
    """KV キャッシュの量子化・回転・Sink 保護設定."""

    kv_type: str = "f16"  # "f16" | "q8_0" | "q4_0" | "hayate" (Folded-2D K4/V2 非対称量子化)
    use_hadamard: bool = True
    sink_tokens: int = 4  # 先頭 N トークンは量子化せず高精度保持（Attention Sink 保護）
    group_size: int = 32  # 量子化ブロックサイズ（llama.cpp q4_0 と同じ 32）
    max_tokens: int | None = None  # O(1) 固定容量 KV 退避（Merc / H2O 型: Sink + 重要トークン + 直近窓）
    heavy_hitter_ratio: float = 0.25  # 固定予算のうち重要トークン（高ノルム/高重要度）へ割り当てる比率

    def __post_init__(self) -> None:
        if self.kv_type not in {"f16", "q8_0", "q4_0", "hayate"}:
            raise ValueError(f"未対応の kv_type です: {self.kv_type}（選択肢: f16, q8_0, q4_0, hayate）")
        if self.sink_tokens < 0:
            raise ValueError("sink_tokens は 0 以上にしてください。")
        if self.max_tokens is not None and self.max_tokens <= self.sink_tokens:
            raise ValueError("max_tokens は sink_tokens より大きくしてください。")


class LayerKVCache:
    """1層分の KV キャッシュ（Attention Sink 高精度領域 + 量子化領域）."""

    def __init__(self, config: KVCacheConfig, head_dim: int) -> None:
        self.config = config
        self.head_dim = head_dim
        self._can_hadamard = config.use_hadamard and head_dim > 1 and (head_dim & (head_dim - 1) == 0)

        # 高精度領域（f16モード時は全トークン、量子化モード時は先頭 sink_tokens 分）
        self.k_fp: torch.Tensor | None = None
        self.v_fp: torch.Tensor | None = None

        # 量子化領域（q8_0 / q4_0 モード時のみ使用）
        self.k_q: torch.Tensor | None = None
        self.k_s: torch.Tensor | None = None
        self.v_q: torch.Tensor | None = None
        self.v_s: torch.Tensor | None = None
        self._salience: torch.Tensor | None = None  # O(1) KV 退避用の重要度スコア (T_q,)
        self.positions_fp: torch.Tensor | None = None  # 高精度領域の絶対トークン位置 (T_fp,)
        self.positions_q: torch.Tensor | None = None  # 量子化領域の絶対トークン位置 (T_q,)

        self._length = 0  # 実際に格納されているトークン数
        self._seen_tokens = 0  # 累計ストリーム入力トークン数

    @property
    def length(self) -> int:
        return self._length

    @property
    def seen_tokens(self) -> int:
        return self._seen_tokens

    @property
    def positions(self) -> torch.Tensor | None:
        """現在キャッシュに保持されている全トークンの絶対位置 (T_kv,) を返す."""
        parts: list[torch.Tensor] = []
        if self.positions_fp is not None:
            parts.append(self.positions_fp)
        if self.positions_q is not None:
            parts.append(self.positions_q)
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def _evict_if_needed(self) -> None:
        """Merc / H2O 型 O(1) 固定容量退避: 先頭 Sink + 重要度上位(Heavy-Hitter) + 直近窓のみを残す."""
        max_t = self.config.max_tokens
        if max_t is None or self._length <= max_t:
            return
        if self.config.kv_type == "f16":
            assert self.k_fp is not None and self.v_fp is not None
            sink_n = min(self.config.sink_tokens, self.k_fp.size(2))
            rest_k = self.k_fp[:, :, sink_n:, :]
            rest_v = self.v_fp[:, :, sink_n:, :]
            budget = max(1, max_t - sink_n)
            if rest_k.size(2) > budget:
                hh_n = min(budget - 1, max(0, int(budget * self.config.heavy_hitter_ratio)))
                rec_n = budget - hh_n
                old_k, rec_k = rest_k[:, :, :-rec_n, :], rest_k[:, :, -rec_n:, :]
                old_v, rec_v = rest_v[:, :, :-rec_n, :], rest_v[:, :, -rec_n:, :]
                if hh_n > 0 and old_k.size(2) > 0:
                    sal = (old_k.float().norm(dim=-1) + old_v.float().norm(dim=-1)).mean(dim=(0, 1))
                    top_idx = torch.topk(sal, min(hh_n, old_k.size(2))).indices.sort().values
                    kept_k = torch.cat((old_k[:, :, top_idx, :], rec_k), dim=2)
                    kept_v = torch.cat((old_v[:, :, top_idx, :], rec_v), dim=2)
                    if self.positions_fp is not None:
                        rest_pos = self.positions_fp[sink_n:]
                        old_pos, rec_pos = rest_pos[:-rec_n], rest_pos[-rec_n:]
                        self.positions_fp = torch.cat((self.positions_fp[:sink_n], old_pos[top_idx], rec_pos), dim=0)
                else:
                    kept_k, kept_v = rec_k, rec_v
                    if self.positions_fp is not None:
                        self.positions_fp = torch.cat((self.positions_fp[:sink_n], self.positions_fp[sink_n:][-rec_n:]), dim=0)
                self.k_fp = torch.cat((self.k_fp[:, :, :sink_n, :], kept_k), dim=2)
                self.v_fp = torch.cat((self.v_fp[:, :, :sink_n, :], kept_v), dim=2)
            self._length = int(self.k_fp.size(2))
            return

        # 量子化モード: k_fp/v_fp は Sink 保護済みのまま固定し、k_q/v_q 側を budget 枠へ圧縮
        if self.k_q is None or self.k_s is None or self.v_q is None or self.v_s is None:
            return
        sink_n = int(self.k_fp.size(2)) if self.k_fp is not None else 0
        budget = max(1, max_t - sink_n)
        cur_q = int(self.k_q.size(2))
        if cur_q <= budget:
            self._length = sink_n + cur_q
            return
        hh_n = min(budget - 1, max(0, int(budget * self.config.heavy_hitter_ratio)))
        rec_n = budget - hh_n
        old_len = cur_q - rec_n
        if hh_n > 0 and old_len > 0:
            if self._salience is not None and self._salience.numel() >= old_len:
                sal = self._salience[:old_len]
            else:
                sal = (self.k_s[:, :, :old_len, :].float().mean(dim=(0, 1, 3)) + self.v_s[:, :, :old_len, :].float().mean(dim=(0, 1, 3)))
            top_idx = torch.topk(sal, min(hh_n, old_len)).indices.sort().values
            rec_idx = torch.arange(old_len, cur_q, device=self.k_q.device)
            keep_idx = torch.cat((top_idx, rec_idx), dim=0)
        else:
            keep_idx = torch.arange(cur_q - budget, cur_q, device=self.k_q.device)

        self.k_q = self.k_q[:, :, keep_idx, :]
        self.k_s = self.k_s[:, :, keep_idx, :]
        self.v_q = self.v_q[:, :, keep_idx, :]
        self.v_s = self.v_s[:, :, keep_idx, :]
        if self._salience is not None:
            self._salience = self._salience[keep_idx]
        if self.positions_q is not None:
            self.positions_q = self.positions_q[keep_idx]
        self._length = sink_n + int(self.k_q.size(2))

    @property
    def bits(self) -> int:
        if self.config.kv_type == "q4_0":
            return 4
        if self.config.kv_type == "hayate":
            return 3  # K=4bit + V=2bit (Folded-2D) 平均 3.0 bit/elem
        if self.config.kv_type == "q8_0":
            return 8
        return 16

    def _transform_in(self, t: torch.Tensor) -> torch.Tensor:
        return hadamard_transform(t) if self._can_hadamard else t

    def _transform_out(self, t: torch.Tensor) -> torch.Tensor:
        return hadamard_transform(t) if self._can_hadamard else t

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """新しい K, V (B, n_kv_heads, T_new, head_dim) をキャッシュへ追記し、全系列の K, V を返す."""
        orig_dtype = k_new.dtype
        storage_dtype = torch.float16 if orig_dtype == torch.float32 and self.config.kv_type == "f16" else orig_dtype
        t_new = k_new.size(2)
        new_pos = torch.arange(self._seen_tokens, self._seen_tokens + t_new, device=k_new.device, dtype=torch.long)

        if self.config.kv_type == "f16":
            k_store = k_new.to(storage_dtype)
            v_store = v_new.to(storage_dtype)
            if self.k_fp is None:
                self.k_fp = k_store
                self.v_fp = v_store
                self.positions_fp = new_pos
            else:
                assert self.v_fp is not None
                self.k_fp = torch.cat((self.k_fp, k_store), dim=2)
                self.v_fp = torch.cat((self.v_fp, v_store), dim=2)
                self.positions_fp = torch.cat((self.positions_fp, new_pos), dim=0) if self.positions_fp is not None else new_pos
            self._length += t_new
            self._seen_tokens += t_new
            self._evict_if_needed()
            return self.k_fp.to(orig_dtype), self.v_fp.to(orig_dtype)

        # 量子化モード: 先頭 sink_tokens 分だけは量子化せず高精度に保護する
        sink_remaining = max(0, self.config.sink_tokens - self._seen_tokens)
        if sink_remaining > 0:
            take = min(sink_remaining, t_new)
            k_sink = k_new[:, :, :take, :].to(torch.float16)
            v_sink = v_new[:, :, :take, :].to(torch.float16)
            pos_sink = new_pos[:take]
            if self.k_fp is None:
                self.k_fp = k_sink
                self.v_fp = v_sink
                self.positions_fp = pos_sink
            else:
                assert self.v_fp is not None
                self.k_fp = torch.cat((self.k_fp, k_sink), dim=2)
                self.v_fp = torch.cat((self.v_fp, v_sink), dim=2)
                self.positions_fp = torch.cat((self.positions_fp, pos_sink), dim=0) if self.positions_fp is not None else pos_sink
            k_rest = k_new[:, :, take:, :]
            v_rest = v_new[:, :, take:, :]
            pos_rest = new_pos[take:]
        else:
            k_rest = k_new
            v_rest = v_new
            pos_rest = new_pos

        if k_rest.size(2) > 0:
            sal_new = (k_rest.float().norm(dim=-1) + v_rest.float().norm(dim=-1)).mean(dim=(0, 1))
            if self.config.kv_type == "hayate":
                # HayateQuant 流 Role-Specific 非対称量子化:
                # 誤差感度の高い Key は WHT + 4-bit 対称量子化、Value は WHT + Folded-2D 2.0-bit リング量子化
                kv_rot = self._transform_in(torch.cat((k_rest, v_rest), dim=0))
                k_rot, v_rot = kv_rot.chunk(2, dim=0)
                kq, ks = _quantize_symmetric(k_rot, 4, self.config.group_size)
                vq, vs = _quantize_hayate_2d(v_rot, self.config.group_size)
            else:
                kv_cat = torch.cat((k_rest, v_rest), dim=0)
                kv_q, kv_s = _quantize_symmetric(self._transform_in(kv_cat), self.bits, self.config.group_size)
                kq, vq = kv_q.chunk(2, dim=0)
                ks, vs = kv_s.chunk(2, dim=0)
            if self.k_q is None:
                self.k_q, self.k_s = kq, ks
                self.v_q, self.v_s = vq, vs
                self._salience = sal_new
                self.positions_q = pos_rest
            else:
                assert self.k_s is not None and self.v_q is not None and self.v_s is not None
                self.k_q = torch.cat((self.k_q, kq), dim=2)
                self.k_s = torch.cat((self.k_s, ks), dim=2)
                self.v_q = torch.cat((self.v_q, vq), dim=2)
                self.v_s = torch.cat((self.v_s, vs), dim=2)
                self._salience = torch.cat((self._salience, sal_new), dim=0) if self._salience is not None else sal_new
                self.positions_q = torch.cat((self.positions_q, pos_rest), dim=0) if self.positions_q is not None else pos_rest

        self._length += t_new
        self._seen_tokens += t_new
        self._evict_if_needed()
        return self.get_kv(orig_dtype)

    def get_kv(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """キャッシュ内の全 K, V を計算用の精度へ復元して返す."""
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        if self.k_fp is not None and self.v_fp is not None:
            k_parts.append(self.k_fp.to(dtype))
            v_parts.append(self.v_fp.to(dtype))
        if self.k_q is not None and self.k_s is not None and self.v_q is not None and self.v_s is not None:
            if self.config.kv_type == "hayate":
                k_rot = _dequantize_symmetric(self.k_q, self.k_s, 4, self.head_dim, dtype)
                v_rot = _dequantize_hayate_2d(self.v_q, self.v_s, self.head_dim, dtype)
                kv_dec = self._transform_out(torch.cat((k_rot, v_rot), dim=0))
                k_dec, v_dec = kv_dec.chunk(2, dim=0)
            else:
                kv_q = torch.cat((self.k_q, self.v_q), dim=0)
                kv_s = torch.cat((self.k_s, self.v_s), dim=0)
                kv_dec = self._transform_out(_dequantize_symmetric(kv_q, kv_s, self.bits, self.head_dim, dtype))
                k_dec, v_dec = kv_dec.chunk(2, dim=0)
            k_parts.append(k_dec)
            v_parts.append(v_dec)

        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

    def memory_bytes(self) -> int:
        """この層が現在占有している KV キャッシュのバイト数."""
        total = 0
        for tensor in (self.k_fp, self.v_fp, self.k_q, self.k_s, self.v_q, self.v_s):
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
        return total


class ModelKVCache:
    """全 Transformer 層分の KV キャッシュを束ねるコンテナ."""

    def __init__(self, n_layers: int, head_dim: int, config: KVCacheConfig | None = None) -> None:
        self.config = config or KVCacheConfig()
        self.layers = [LayerKVCache(self.config, head_dim) for _ in range(n_layers)]
        self.engram_conv_state: list[torch.Tensor | None] = [None]

    @property
    def seq_len(self) -> int:
        return self.layers[0].length if self.layers else 0

    @property
    def seen_tokens(self) -> int:
        return self.layers[0].seen_tokens if self.layers else 0

    def memory_bytes(self) -> int:
        return sum(layer.memory_bytes() for layer in self.layers)

    def summary(self) -> str:
        kb = self.memory_bytes() / 1024.0
        rot = "WHT" if self.config.use_hadamard and self.config.kv_type != "f16" else "no-rot"
        sink = f"sink={self.config.sink_tokens}" if self.config.kv_type != "f16" else "full"
        return f"kv={self.config.kv_type}({rot},{sink}) | len={self.seq_len} | mem={kb:.1f} KiB"
