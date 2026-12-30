"""Aether 1-Bit Memory Cartridge (.aether1b) — QA-Self-Distilled IP-TTCD & 1-of-N Hot-Swap Router.

実証済みのオリジナル研究知見（V2-A / V3 / V3-B / V4）を Aether 本体へ統合するモジュール:
  1. Value-Only Fast-Weight Injection (`layers[-6:].mlp.down_proj` のみ書換):
     `gate_proj` / `up_proj` の既存検索キー回路を凍結し、Value 側のみを Masked Answer-Only SFT で更新。
  2. 1-Bit Per-Row RMS Codec (`AETH1MC1` フォーマット):
     差分 `ΔW` を `sign(ΔW) × row_RMS` へ 16 倍圧縮（FP16 144 MB → 9.0 MB）。
     外れ値振幅を均一化することで暗黙の L∞ 正則化が働き、既存知識との意味衝突を抑止する。
  3. 残差ストリーム活性化干渉則に基づく 2 方式の運用設計:
     - **1-of-N 瞬時ホットスワップ (`CartridgeRegistry.route_query` + `InPlaceFastWeightInjector`)**:
       文書ごとに 3〜9 MB のカートリッジを独立保持し、クエリに応じて最適な 1 枚のみを着脱（干渉ゼロ）。
     - **Null-Space アンカー付き統合コンパイラ (`build_nullspace_cartridge`)**:
       複数文書を 1 枚 9 MB に常駐させる場合、OOD 活性 `H_ood` に対する `||ΔW @ H_ood^T||^2` を同時最小化。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC_CARTRIDGE_1BIT = b"AETH1MC1"  # 8-byte magic header for 1-Bit Memory Cartridge v1
MAGIC_CARTRIDGE_S2_TERNARY = b"AETH2ST1"  # 8-byte magic header for S^2-Ternary Memory Cartridge v2
MAGIC_CARTRIDGE_SEED_HASH = b"AETH3SH1"  # 8-byte magic header for FWHT + Cranmer Seed-Hash Cartridge v3
SUPPORTED_CARTRIDGE_MAGICS = (
    MAGIC_CARTRIDGE_1BIT,
    MAGIC_CARTRIDGE_S2_TERNARY,
    MAGIC_CARTRIDGE_SEED_HASH,
)

DEFAULT_OOD_ANCHOR_TEXTS: tuple[str, ...] = (
    "Q: What is the capital city of France? A: Paris.",
    "Q: What is the chemical symbol for gold? A: Au.",
    "Q: Who wrote Hamlet? A: William Shakespeare.",
    "Q: What is the boiling point of water at sea level? A: 100 degrees Celsius.",
    "Q: Which ocean is the largest on Earth? A: The Pacific Ocean.",
    "Q: What is the speed of light in vacuum? A: Approximately 299,792 km/s.",
    "Q: Write a Python function to reverse a list:\n```python\ndef rev(xs):\n    return xs[::-1]\n```",
    "Q: Write a Python function to compute factorial:\n```python\ndef fact(n):\n    return 1 if n <= 1 else n * fact(n - 1)\n```",
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]{1,}|[\u3040-\u30ff\u4e00-\u9fff]{2,}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "into", "what", "which",
        "who", "where", "when", "how", "does", "are", "was", "were", "have", "has",
        "is", "in", "on", "at", "to", "of", "by", "as", "an", "or", "be", "it",
    }
)


def extract_routing_terms(text: str) -> list[str]:
    """テキストから 1-of-N カートリッジ選択用の特徴語・エンティティを抽出する."""
    raw = _TOKEN_RE.findall(text)
    terms: list[str] = []
    for tok in raw:
        low = tok.lower()
        if low in _STOPWORDS or len(low) < 2:
            continue
        terms.append(low)
        # Split hyphenated codes (e.g. "helios-valkyrie" -> also index "helios", "valkyrie")
        if "-" in low:
            for part in low.split("-"):
                if len(part) >= 2 and part not in _STOPWORDS:
                    terms.append(part)
    return terms


@dataclass
class CartridgeMeta:
    """`.aether1b` メモリカートリッジのヘッダ情報（ペイロード展開なしで高速読込可能）."""

    cartridge_id: str
    title: str
    model_id: str
    layers: list[str]
    keywords: list[str] = field(default_factory=list)
    doc_sha256: str = ""
    num_facts: int = 0
    fp16_mb: float = 0.0
    packed_mb: float = 0.0
    compression_ratio: float = 0.0
    created_at: float = field(default_factory=time.time)
    path: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cartridge_id": self.cartridge_id,
            "title": self.title,
            "model_id": self.model_id,
            "layers": self.layers,
            "keywords": self.keywords,
            "doc_sha256": self.doc_sha256,
            "num_facts": self.num_facts,
            "fp16_mb": self.fp16_mb,
            "packed_mb": self.packed_mb,
            "compression_ratio": self.compression_ratio,
            "created_at": self.created_at,
            "path": self.path,
            "extra": self.extra,
        }


def quantize_delta_1bit_rowwise(delta: torch.Tensor) -> tuple[np.ndarray, np.ndarray, float]:
    """2D 差分テンソル ΔW [out_dim, in_dim] を 1-Bit 符号ビット列 + 行ごと FP16 RMS へ量子化する.

    Returns:
        packed_bits (uint8 1D), row_rms_f16 (float16 1D [out_dim]), cosine_similarity (float)
    """
    tf = delta.detach().cpu().float()
    if tf.ndim != 2:
        tf = tf.reshape(tf.shape[0], -1)
    row_rms = tf.pow(2).mean(dim=1, keepdim=True).sqrt()
    zero_rows = row_rms < 1e-12
    row_rms_safe = torch.where(zero_rows, torch.zeros_like(row_rms), row_rms)
    sgn_bool = (tf >= 0.0)
    sgn_float = torch.where(sgn_bool, torch.ones_like(tf), -torch.ones_like(tf))
    reconstructed = sgn_float * row_rms_safe
    denom = float(tf.norm().item() * reconstructed.norm().item())
    cos = float((tf * reconstructed).sum().item() / denom) if denom > 1e-12 else 1.0

    bits = sgn_bool.numpy().astype(np.uint8).reshape(-1)
    packed = np.packbits(bits)
    rms_f16 = row_rms_safe.squeeze(1).numpy().astype(np.float16)
    return packed, rms_f16, round(cos, 5)


def dequantize_delta_1bit_rowwise(
    packed_bits: np.ndarray,
    row_rms_f16: np.ndarray,
    shape: tuple[int, int],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """1-Bit パック符号 + 行ごと FP16 RMS から差分テンソル ΔW を厳密復元する."""
    out_dim, in_dim = shape
    numel = out_dim * in_dim
    bits = np.unpackbits(packed_bits)[:numel].reshape(out_dim, in_dim)
    sgn = np.where(bits > 0, 1.0, -1.0).astype(np.float32)
    rms = row_rms_f16.astype(np.float32).reshape(out_dim, 1)
    arr = sgn * rms
    return torch.from_numpy(arr).to(dtype)


def pack_memory_cartridge_1bit(
    deltas: dict[str, torch.Tensor],
    out_path: Path,
    *,
    cartridge_id: str,
    title: str,
    model_id: str = "Qwen/Qwen3-1.7B",
    keywords: list[str] | None = None,
    source_text: str = "",
    num_facts: int = 0,
    extra: dict[str, Any] | None = None,
) -> CartridgeMeta:
    """差分テンソル辞書を `.aether1b` (`AETH1MC1`) 1-Bit メモリカートリッジとして保存する."""
    tensor_manifest: list[dict[str, Any]] = []
    payload = bytearray()
    cos_vals: list[float] = []
    fp16_bytes = 0

    for name in sorted(deltas.keys()):
        t = deltas[name].detach().cpu()
        if t.ndim != 2:
            raise ValueError(f"Expected 2D matrix for {name}, got shape {tuple(t.shape)}")
        fp16_bytes += t.numel() * 2
        packed, rms_f16, cos = quantize_delta_1bit_rowwise(t)
        cos_vals.append(cos)
        bits_bytes = packed.tobytes()
        rms_bytes = rms_f16.tobytes()
        tensor_manifest.append(
            {
                "name": name,
                "shape": [int(t.shape[0]), int(t.shape[1])],
                "bits_nbytes": len(bits_bytes),
                "rms_nbytes": len(rms_bytes),
                "cosine": cos,
            }
        )
        payload.extend(rms_bytes)
        payload.extend(bits_bytes)

    kw_list = keywords if keywords is not None else sorted(set(extract_routing_terms(title + "\n" + source_text)))[:128]
    doc_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()[:16] if source_text else ""

    header_obj = {
        "cartridge_id": cartridge_id,
        "title": title,
        "model_id": model_id,
        "layers": [e["name"] for e in tensor_manifest],
        "keywords": kw_list,
        "doc_sha256": doc_hash,
        "num_facts": int(num_facts),
        "mean_cosine": round(sum(cos_vals) / max(1, len(cos_vals)), 5),
        "created_at": time.time(),
        "extra": extra or {},
        "tensors": tensor_manifest,
    }
    meta_bytes = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(bytes(payload), level=6)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(MAGIC_CARTRIDGE_1BIT)
        f.write(struct.pack("<II", len(meta_bytes), len(compressed)))
        f.write(meta_bytes)
        f.write(compressed)

    packed_bytes = out_path.stat().st_size
    return CartridgeMeta(
        cartridge_id=cartridge_id,
        title=title,
        model_id=model_id,
        layers=header_obj["layers"],
        keywords=kw_list,
        doc_sha256=doc_hash,
        num_facts=int(num_facts),
        fp16_mb=round(fp16_bytes / (1024**2), 3),
        packed_mb=round(packed_bytes / (1024**2), 3),
        compression_ratio=round(fp16_bytes / max(1, packed_bytes), 2),
        created_at=header_obj["created_at"],
        path=str(out_path.resolve()),
        extra={**(extra or {}), "mean_cosine": header_obj["mean_cosine"]},
    )


def apply_s2_ternary_transform(
    deltas: dict[str, torch.Tensor],
    *,
    drop_top_svd: int = 2,
    keep_frac: float = 0.15,
    iso_norm: bool = False,
    device: torch.device | str | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """ゼロ再学習の 3 ステップ変換 S^2-Ternary（Spectral-De-Spiked Sparse Ternary）を ΔW に適用する.

    1. Spectral De-Spiking: 上位 `drop_top_svd` 特異値の忘却スパイクを除去 (d <- d - U_r S_r V_r^T)
    2. Coordinate Sparsification: 座標絶対値の上位 `keep_frac` (推奨 0.15〜0.20) のみを抽出
    3. Row-Wise Active Ternary Signification: 活性要素を行ごと RMS の 3値 {-1, 0, +1} * alpha_i へ符号化
    """
    dev = torch.device(device) if device is not None else torch.device("cpu")
    out: dict[str, torch.Tensor] = {}
    zero_fracs: list[float] = []
    cos_vals: list[float] = []

    for name, d_orig in deltas.items():
        d0 = d_orig.detach().to(device=dev, dtype=torch.float32)
        if d0.ndim != 2:
            raise ValueError(f"Expected 2D matrix for {name}, got shape {tuple(d0.shape)}")
        orig_norm = d0.norm().clamp(min=1e-12)
        d = d0.clone()

        if drop_top_svd > 0 and min(d.shape) > drop_top_svd + 1:
            q = min(min(d.shape), drop_top_svd + 4)
            U, S, V = torch.svd_lowrank(d, q=q, niter=3)
            d = d - (U[:, :drop_top_svd] * S[:drop_top_svd]) @ V[:, :drop_top_svd].T

        if 0.0 < keep_frac < 1.0:
            abs_d = d.abs().flatten()
            k = max(1, int(round(keep_frac * abs_d.numel())))
            thresh = torch.topk(abs_d, k, largest=True, sorted=False).values.min()
            mask = d.abs() >= thresh
        else:
            mask = torch.ones_like(d, dtype=torch.bool)

        active_f = mask.float()
        row_sq_sum = (d.pow(2) * active_f).sum(dim=1, keepdim=True)
        row_cnt = active_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        row_rms = (row_sq_sum / row_cnt).sqrt()
        sgn = torch.where(d >= 0.0, torch.ones_like(d), -torch.ones_like(d))
        t = sgn * active_f * row_rms

        if iso_norm:
            t = t * (orig_norm / t.norm().clamp(min=1e-12))

        zero_fracs.append(float((t == 0.0).float().mean().item()))
        denom = float(d0.norm().item() * t.norm().item())
        cos_vals.append(float((d0 * t).sum().item() / denom) if denom > 1e-12 else 1.0)
        out[name] = t.cpu()

    return out, {
        "drop_top_svd": float(drop_top_svd),
        "keep_frac": float(keep_frac),
        "mean_zero_frac": round(sum(zero_fracs) / max(1, len(zero_fracs)), 4),
        "mean_cos_vs_full": round(sum(cos_vals) / max(1, len(cos_vals)), 4),
    }


def _pack_ternary_2bit(codes: np.ndarray) -> np.ndarray:
    """Ternary codes in {0 (zero), 1 (+1), 2 (-1)} -> 4 elements per uint8 byte."""
    flat = codes.reshape(-1).astype(np.uint8)
    rem = flat.size % 4
    if rem:
        flat = np.pad(flat, (0, 4 - rem), constant_values=0)
    g = flat.reshape(-1, 4)
    return (g[:, 0] | (g[:, 1] << 2) | (g[:, 2] << 4) | (g[:, 3] << 6)).astype(np.uint8)


def _unpack_ternary_2bit(packed: np.ndarray, numel: int) -> np.ndarray:
    b = packed.astype(np.uint8)
    out = np.empty(b.size * 4, dtype=np.uint8)
    out[0::4] = b & 0x03
    out[1::4] = (b >> 2) & 0x03
    out[2::4] = (b >> 4) & 0x03
    out[3::4] = (b >> 6) & 0x03
    return out[:numel]


def pack_s2_ternary_cartridge(
    deltas: dict[str, torch.Tensor],
    out_path: Path,
    *,
    cartridge_id: str,
    title: str,
    model_id: str = "Qwen/Qwen3-4B",
    drop_top_svd: int = 2,
    keep_frac: float = 0.15,
    iso_norm: bool = True,
    keywords: list[str] | None = None,
    source_text: str = "",
    num_facts: int = 0,
    extra: dict[str, Any] | None = None,
) -> CartridgeMeta:
    """ΔW へ S^2-Ternary 変換を適用し、2-bit + zlib 圧縮の `.aether1b` (`AETH2ST1`) カートリッジを保存する."""
    s2_deltas, s2_stats = apply_s2_ternary_transform(
        deltas,
        drop_top_svd=drop_top_svd,
        keep_frac=keep_frac,
        iso_norm=iso_norm,
    )
    tensor_manifest: list[dict[str, Any]] = []
    payload = bytearray()
    fp16_bytes = 0

    for name in sorted(s2_deltas.keys()):
        t = s2_deltas[name].detach().cpu().float()
        fp16_bytes += t.numel() * 2
        nz = t != 0.0
        # Row scale = mean |t| over non-zero entries (exact for ternary {-alpha_i, 0, +alpha_i}!)
        nz_f = nz.float()
        row_scale = (t.abs() * nz_f).sum(dim=1) / nz_f.sum(dim=1).clamp(min=1.0)
        rms_f16 = row_scale.numpy().astype(np.float16)

        codes = np.zeros(t.shape, dtype=np.uint8)
        t_np = t.numpy()
        codes[t_np > 0.0] = 1
        codes[t_np < 0.0] = 2
        packed = _pack_ternary_2bit(codes)

        rms_bytes = rms_f16.tobytes()
        bits_bytes = packed.tobytes()
        tensor_manifest.append(
            {
                "name": name,
                "shape": [int(t.shape[0]), int(t.shape[1])],
                "rms_nbytes": len(rms_bytes),
                "bits_nbytes": len(bits_bytes),
                "zero_frac": round(float((codes == 0).mean()), 4),
            }
        )
        payload.extend(rms_bytes)
        payload.extend(bits_bytes)

    kw_list = keywords if keywords is not None else sorted(set(extract_routing_terms(title + "\n" + source_text)))[:128]
    doc_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()[:16] if source_text else ""
    header_obj = {
        "format": "s2_ternary",
        "cartridge_id": cartridge_id,
        "title": title,
        "model_id": model_id,
        "layers": [e["name"] for e in tensor_manifest],
        "keywords": kw_list,
        "doc_sha256": doc_hash,
        "num_facts": int(num_facts),
        "mean_cosine": s2_stats["mean_cos_vs_full"],
        "created_at": time.time(),
        "extra": {**(extra or {}), **s2_stats, "iso_norm": iso_norm},
        "tensors": tensor_manifest,
    }
    meta_bytes = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(bytes(payload), level=6)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(MAGIC_CARTRIDGE_S2_TERNARY)
        f.write(struct.pack("<II", len(meta_bytes), len(compressed)))
        f.write(meta_bytes)
        f.write(compressed)

    packed_bytes = out_path.stat().st_size
    return CartridgeMeta(
        cartridge_id=cartridge_id,
        title=title,
        model_id=model_id,
        layers=header_obj["layers"],
        keywords=kw_list,
        doc_sha256=doc_hash,
        num_facts=int(num_facts),
        fp16_mb=round(fp16_bytes / (1024**2), 3),
        packed_mb=round(packed_bytes / (1024**2), 3),
        compression_ratio=round(fp16_bytes / max(1, packed_bytes), 2),
        created_at=header_obj["created_at"],
        path=str(out_path.resolve()),
        extra={**header_obj["extra"], "format": "s2_ternary", "mean_cosine": header_obj["mean_cosine"]},
    )


def fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """正規化 Fast Walsh-Hadamard Transform (自己逆変換: H @ H = I, O(B log B)).

    Miles Cranmer の FFT 低周波射影および QuIP# と同様、直交スペクトル回転で
    マイクロブロック内の座標外れ値を均一化してから低ビット符号化するための前処理。
    """
    b = x.shape[-1]
    if b <= 1 or (b & (b - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 last dim, got {b}")
    orig_shape = x.shape
    y = x.reshape(-1, b)
    h = 1
    while h < b:
        y = y.reshape(-1, b // (2 * h), 2, h)
        a = y[:, :, 0, :]
        c = y[:, :, 1, :]
        y = torch.stack((a + c, a - c), dim=2).reshape(-1, b)
        h *= 2
    return (y / math.sqrt(b)).reshape(orig_shape)


def build_seed_hash_codebook(block_size: int = 16, num_seeds: int = 256) -> torch.Tensor:
    """LUT 不要・64bit 整数オーバーフローハッシュから決定論的コードブック (num_seeds, block_size) を動的生成する.

    Miles Cranmer (154-byte MNIST) の `int64` オーバーフロー擬似乱数シード着想を
    LLM 向けのマイクロブロック (B=8/16/32) へ適合:
      - seed 0: 完全ゼロベクトル（疎ブロックの超高圧縮用）
      - seed 1..126: 64bit SplitMix オーバーフローハッシュによる擬似直交 {-1, 0, +1} 基底（L2 正規化済み）
      - seed 127: DC 基底 (+1,...,+1)/sqrt(B)
      - seed 128..254: seed 1..127 の符号反転対（1バイトで基底選択＋符号を同時表現）
      - seed 255: 交互基底 (+1,-1,+1,-1,...)/sqrt(B)
    ファイル内にコードブック本体を一切保存せず 0.3ms 未満で完全復元可能。
    """
    if num_seeds != 256:
        raise ValueError(f"Only 1-byte (256-seed) codebook is supported, got {num_seeds}")
    cb = np.zeros((256, block_size), dtype=np.float32)
    half = 127
    # Deterministic uint64 SplitMix64 / Cranmer-style overflow hash (zero external RNG state!)
    s_idx = np.arange(1, half, dtype=np.uint64)[:, None]
    d_idx = np.arange(block_size, dtype=np.uint64)[None, :]
    z = (s_idx * np.uint64(0x9E3779B97F4A7C15) + (d_idx + np.uint64(11)) * np.uint64(0xBF58476D1CE4E5B9))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))

    # Half of base seeds are dense bipolar {-1,+1}, half are 50%-sparse ternary {-1,0,+1}
    # so both dense rotated blocks and sparse S^2-Ternary blocks find high-cosine matches!
    mod4 = (z & np.uint64(3)).astype(np.int8)
    bipolar = np.where((z & np.uint64(1)) == 0, 1.0, -1.0).astype(np.float32)
    ternary = np.where(mod4 == 0, 1.0, np.where(mod4 == 1, -1.0, 0.0)).astype(np.float32)
    # Prevent accidental all-zero ternary row
    zero_rows = np.linalg.norm(ternary, axis=1) < 1e-6
    ternary[zero_rows, 0] = 1.0

    split = (half - 1) // 2
    base = np.vstack([bipolar[:split], ternary[split:]])
    norms = np.linalg.norm(base, axis=1, keepdims=True)
    base = base / np.maximum(norms, 1e-8)

    cb[1:half] = base
    cb[half] = np.ones(block_size, dtype=np.float32) / math.sqrt(block_size)
    cb[128:255] = -cb[1:128]
    alt = np.where((np.arange(block_size) % 2) == 0, 1.0, -1.0).astype(np.float32)
    cb[255] = alt / math.sqrt(block_size)
    return torch.from_numpy(cb)


def quantize_delta_fwht_seedhash(
    delta: torch.Tensor,
    *,
    block_size: int = 16,
    use_fwht: bool = True,
    zero_block_tol: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """2D 差分 ΔW を FWHT 直交回転 + 1バイト/ブロックの Cranmer シードハッシュへ超圧縮する.

    Returns:
        seeds_u8 (uint8 [out_dim, num_blocks]),
        row_scale_f16 (float16 [out_dim]),
        cosine_similarity (float),
        zero_block_frac (float)
    """
    tf = delta.detach().cpu().float()
    if tf.ndim != 2:
        tf = tf.reshape(tf.shape[0], -1)
    out_dim, in_dim = tf.shape
    pad = (block_size - (in_dim % block_size)) % block_size
    if pad:
        tf_pad = F.pad(tf, (0, pad))
    else:
        tf_pad = tf
    num_blocks = tf_pad.shape[1] // block_size
    blocks = tf_pad.reshape(out_dim, num_blocks, block_size)

    work = fwht_last_dim(blocks) if use_fwht else blocks
    cb = build_seed_hash_codebook(block_size=block_size, num_seeds=256)  # [256, B]

    # Batched inner product -> best 1-byte seed per micro-block
    dots = torch.matmul(work, cb.T)  # [out_dim, num_blocks, 256]
    # Enforce zero-block gate for tiny-energy blocks so zlib crushes sparse regions
    block_norms = work.norm(dim=-1)  # [out_dim, num_blocks]
    row_rms_blk = block_norms.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-12)
    is_zero_blk = block_norms < (zero_block_tol * row_rms_blk)

    dots[:, :, 0] = -1e9  # select best non-zero seed first
    best_seeds = dots.argmax(dim=-1)  # [out_dim, num_blocks]
    best_seeds = torch.where(is_zero_blk, torch.zeros_like(best_seeds), best_seeds)

    # Exact least-squares optimal per-row scale alpha_i = <W_i, Q_i> / ||Q_i||^2
    q_rot = cb[best_seeds]  # [out_dim, num_blocks, B]
    q_mat = (fwht_last_dim(q_rot) if use_fwht else q_rot).reshape(out_dim, -1)[:, :in_dim]
    num = (tf * q_mat).sum(dim=1)
    den = q_mat.pow(2).sum(dim=1).clamp(min=1e-12)
    row_scale = torch.where(den > 1e-10, num / den, torch.zeros_like(num))
    recon = q_mat * row_scale.unsqueeze(1)

    denom = float(tf.norm().item() * recon.norm().item())
    cos = float((tf * recon).sum().item() / denom) if denom > 1e-12 else 1.0
    z_frac = float((best_seeds == 0).float().mean().item())
    return (
        best_seeds.to(torch.uint8).numpy(),
        row_scale.numpy().astype(np.float16),
        round(cos, 5),
        round(z_frac, 4),
    )


def dequantize_delta_fwht_seedhash(
    seeds_u8: np.ndarray,
    row_scale_f16: np.ndarray,
    shape: tuple[int, int],
    *,
    block_size: int = 16,
    use_fwht: bool = True,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """1バイト/ブロックのシード列と行スケールから LUT 不要で ΔW を復元する."""
    out_dim, in_dim = shape
    num_blocks = (in_dim + block_size - 1) // block_size
    seeds = torch.from_numpy(seeds_u8.reshape(out_dim, num_blocks).astype(np.int64))
    cb = build_seed_hash_codebook(block_size=block_size, num_seeds=256)
    q_rot = cb[seeds]
    q_mat = (fwht_last_dim(q_rot) if use_fwht else q_rot).reshape(out_dim, -1)[:, :in_dim]
    scale = torch.from_numpy(row_scale_f16.astype(np.float32)).reshape(out_dim, 1)
    return (q_mat * scale).to(dtype)


def pack_s2_seedhash_cartridge(
    deltas: dict[str, torch.Tensor],
    out_path: Path,
    *,
    cartridge_id: str,
    title: str,
    model_id: str = "Qwen/Qwen3-4B",
    drop_top_svd: int = 2,
    keep_frac: float = 0.20,
    block_size: int = 16,
    use_fwht: bool = True,
    zero_block_tol: float = 0.25,
    iso_norm: bool = True,
    keywords: list[str] | None = None,
    source_text: str = "",
    num_facts: int = 0,
    extra: dict[str, Any] | None = None,
) -> CartridgeMeta:
    """S^2-DeSpiking + FWHT 直交回転 + Cranmer 1バイト/ブロック シードハッシュ (`AETH3SH1`) で超圧縮保存する."""
    # Step 1: Spectral De-Spiking (drop Top-r SVD) + optional Top-p sparsification (without ternary collapse yet)
    cleaned: dict[str, torch.Tensor] = {}
    for name, d_orig in deltas.items():
        d0 = d_orig.detach().cpu().float()
        if d0.ndim != 2:
            raise ValueError(f"Expected 2D matrix for {name}, got shape {tuple(d0.shape)}")
        d = d0.clone()
        if drop_top_svd > 0 and min(d.shape) > drop_top_svd + 1:
            q = min(min(d.shape), drop_top_svd + 4)
            U, S, V = torch.svd_lowrank(d, q=q, niter=3)
            d = d - (U[:, :drop_top_svd] * S[:drop_top_svd]) @ V[:, :drop_top_svd].T
        if 0.0 < keep_frac < 1.0:
            abs_d = d.abs().flatten()
            k = max(1, int(round(keep_frac * abs_d.numel())))
            thresh = torch.topk(abs_d, k, largest=True, sorted=False).values.min()
            d = torch.where(d.abs() >= thresh, d, torch.zeros_like(d))
        if iso_norm:
            d = d * (d0.norm().clamp(min=1e-12) / d.norm().clamp(min=1e-12))
        cleaned[name] = d

    tensor_manifest: list[dict[str, Any]] = []
    payload = bytearray()
    cos_vals: list[float] = []
    z_fracs: list[float] = []
    fp16_bytes = 0

    for name in sorted(cleaned.keys()):
        t = cleaned[name]
        fp16_bytes += t.numel() * 2
        seeds_u8, scale_f16, cos, zf = quantize_delta_fwht_seedhash(
            t,
            block_size=block_size,
            use_fwht=use_fwht,
            zero_block_tol=zero_block_tol,
        )
        cos_vals.append(cos)
        z_fracs.append(zf)
        rms_bytes = scale_f16.tobytes()
        seed_bytes = seeds_u8.tobytes()
        tensor_manifest.append(
            {
                "name": name,
                "shape": [int(t.shape[0]), int(t.shape[1])],
                "rms_nbytes": len(rms_bytes),
                "bits_nbytes": len(seed_bytes),
                "cosine": cos,
                "zero_block_frac": zf,
            }
        )
        payload.extend(rms_bytes)
        payload.extend(seed_bytes)

    kw_list = keywords if keywords is not None else sorted(set(extract_routing_terms(title + "\n" + source_text)))[:128]
    doc_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()[:16] if source_text else ""
    mean_cos = round(sum(cos_vals) / max(1, len(cos_vals)), 5)
    mean_zf = round(sum(z_fracs) / max(1, len(z_fracs)), 4)

    header_obj = {
        "format": "s2_fwht_seedhash",
        "cartridge_id": cartridge_id,
        "title": title,
        "model_id": model_id,
        "layers": [e["name"] for e in tensor_manifest],
        "keywords": kw_list,
        "doc_sha256": doc_hash,
        "num_facts": int(num_facts),
        "mean_cosine": mean_cos,
        "block_size": int(block_size),
        "use_fwht": bool(use_fwht),
        "created_at": time.time(),
        "extra": {
            **(extra or {}),
            "drop_top_svd": drop_top_svd,
            "keep_frac": keep_frac,
            "block_size": block_size,
            "use_fwht": use_fwht,
            "mean_zero_block_frac": mean_zf,
            "iso_norm": iso_norm,
        },
        "tensors": tensor_manifest,
    }
    meta_bytes = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(bytes(payload), level=6)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(MAGIC_CARTRIDGE_SEED_HASH)
        f.write(struct.pack("<II", len(meta_bytes), len(compressed)))
        f.write(meta_bytes)
        f.write(compressed)

    packed_bytes = out_path.stat().st_size
    bits_per_param = round((packed_bytes * 8.0) / max(1, fp16_bytes // 2), 4)
    return CartridgeMeta(
        cartridge_id=cartridge_id,
        title=title,
        model_id=model_id,
        layers=header_obj["layers"],
        keywords=kw_list,
        doc_sha256=doc_hash,
        num_facts=int(num_facts),
        fp16_mb=round(fp16_bytes / (1024**2), 3),
        packed_mb=round(packed_bytes / (1024**2), 3),
        compression_ratio=round(fp16_bytes / max(1, packed_bytes), 2),
        created_at=header_obj["created_at"],
        path=str(out_path.resolve()),
        extra={
            **header_obj["extra"],
            "format": "s2_fwht_seedhash",
            "mean_cosine": mean_cos,
            "bits_per_param": bits_per_param,
        },
    )


def read_cartridge_meta(in_path: Path) -> CartridgeMeta:
    """ペイロードを解凍せず、`.aether1b` (1-Bit / S^2-Ternary / FWHT Seed-Hash) ヘッダのみを 1 ms 未満で読み出す."""
    p = Path(in_path)
    with p.open("rb") as f:
        magic = f.read(8)
        if magic not in SUPPORTED_CARTRIDGE_MAGICS:
            raise ValueError(f"Unsupported cartridge magic: {magic!r} (expected one of {SUPPORTED_CARTRIDGE_MAGICS!r})")
        meta_len, _ = struct.unpack("<II", f.read(8))
        header = json.loads(f.read(meta_len).decode("utf-8"))

    fp16_bytes = sum(int(e["shape"][0]) * int(e["shape"][1]) * 2 for e in header["tensors"])
    packed_bytes = p.stat().st_size
    if magic == MAGIC_CARTRIDGE_SEED_HASH:
        fmt = "s2_fwht_seedhash"
    elif magic == MAGIC_CARTRIDGE_S2_TERNARY:
        fmt = "s2_ternary"
    else:
        fmt = "dense_1bit"
    return CartridgeMeta(
        cartridge_id=header["cartridge_id"],
        title=header["title"],
        model_id=header.get("model_id", ""),
        layers=header.get("layers", []),
        keywords=header.get("keywords", []),
        doc_sha256=header.get("doc_sha256", ""),
        num_facts=int(header.get("num_facts", 0)),
        fp16_mb=round(fp16_bytes / (1024**2), 3),
        packed_mb=round(packed_bytes / (1024**2), 3),
        compression_ratio=round(fp16_bytes / max(1, packed_bytes), 2),
        created_at=float(header.get("created_at", 0.0)),
        path=str(p.resolve()),
        extra={**header.get("extra", {}), "format": fmt, "mean_cosine": header.get("mean_cosine", 0.0)},
    )


def unpack_memory_cartridge_1bit(
    in_path: Path,
    dtype: torch.dtype = torch.float32,
) -> tuple[CartridgeMeta, dict[str, torch.Tensor]]:
    """`.aether1b` メモリカートリッジ（`AETH1MC1` 1-Bit / `AETH2ST1` S^2-Ternary 両対応）を復元する."""
    p = Path(in_path)
    blob = p.read_bytes()
    magic = blob[:8]
    if magic not in SUPPORTED_CARTRIDGE_MAGICS:
        raise ValueError(f"Unsupported cartridge magic: {magic!r}")
    meta_len, pay_len = struct.unpack("<II", blob[8:16])
    header = json.loads(blob[16 : 16 + meta_len].decode("utf-8"))
    raw = zlib.decompress(blob[16 + meta_len : 16 + meta_len + pay_len])

    deltas: dict[str, torch.Tensor] = {}
    offset = 0
    for entry in header["tensors"]:
        shape = (int(entry["shape"][0]), int(entry["shape"][1]))
        rms_nb = int(entry["rms_nbytes"])
        bits_nb = int(entry["bits_nbytes"])
        rms_arr = np.frombuffer(raw[offset : offset + rms_nb], dtype=np.float16)
        offset += rms_nb
        bits_arr = np.frombuffer(raw[offset : offset + bits_nb], dtype=np.uint8)
        offset += bits_nb
        if magic == MAGIC_CARTRIDGE_SEED_HASH:
            deltas[entry["name"]] = dequantize_delta_fwht_seedhash(
                bits_arr,
                rms_arr,
                shape,
                block_size=int(header.get("block_size", 16)),
                use_fwht=bool(header.get("use_fwht", True)),
                dtype=dtype,
            )
        elif magic == MAGIC_CARTRIDGE_S2_TERNARY:
            numel = shape[0] * shape[1]
            codes = _unpack_ternary_2bit(bits_arr, numel).reshape(shape)
            vals = np.zeros(shape, dtype=np.float32)
            rms = rms_arr.astype(np.float32).reshape(shape[0], 1)
            vals = np.where(codes == 1, rms, np.where(codes == 2, -rms, 0.0)).astype(np.float32)
            deltas[entry["name"]] = torch.from_numpy(vals).to(dtype)
        else:
            deltas[entry["name"]] = dequantize_delta_1bit_rowwise(bits_arr, rms_arr, shape, dtype=dtype)

    meta = read_cartridge_meta(p)
    return meta, deltas


class InPlaceFastWeightInjector:
    """PyTorch モデルに対し 1-Bit メモリカートリッジをビット誤差ゼロで 1-of-N 着脱するインジェクタ."""

    def __init__(self) -> None:
        self._backups: dict[str, torch.Tensor] = {}
        self._active_id: str | None = None

    @property
    def active_cartridge_id(self) -> str | None:
        return self._active_id

    @staticmethod
    def _resolve_module(model: nn.Module, name: str) -> nn.Module:
        cur: nn.Module = model
        # Support both "layers.22.mlp.down_proj" and "model.layers.22.mlp.down_proj"
        parts = name.split(".")
        if parts[0] == "layers" and hasattr(model, "model") and not hasattr(model, "layers"):
            cur = getattr(model, "model")
        for attr in parts:
            if attr.isdigit():
                cur = cur[int(attr)]  # type: ignore[index]
            else:
                cur = getattr(cur, attr)
        return cur

    @torch.no_grad()
    def inject(
        self,
        model: nn.Module,
        cartridge_path_or_deltas: Path | dict[str, torch.Tensor],
        *,
        cartridge_id: str = "custom",
        gain: float = 1.0,
    ) -> dict[str, Any]:
        """既存のカートリッジを確実にイジェクトしたうえで、新しいカートリッジ 1 枚のみを装着する."""
        if self._active_id is not None:
            self.eject(model)

        if isinstance(cartridge_path_or_deltas, (str, Path)):
            meta, deltas = unpack_memory_cartridge_1bit(Path(cartridge_path_or_deltas), dtype=torch.float32)
            cid = meta.cartridge_id
        else:
            deltas = cartridge_path_or_deltas
            cid = cartridge_id

        t0 = time.perf_counter()
        applied = 0
        for name, delta in deltas.items():
            mod = self._resolve_module(model, name)
            w = mod.weight
            self._backups[name] = w.detach().cpu().clone()
            w_new = w.detach().float() + delta.to(device=w.device, dtype=torch.float32) * float(gain)
            w.data.copy_(w_new.to(dtype=w.dtype))
            applied += 1

        self._active_id = cid
        return {
            "cartridge_id": cid,
            "tensors_injected": applied,
            "gain": gain,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @torch.no_grad()
    def eject(self, model: nn.Module) -> bool:
        """装着中カートリッジを外し、ベース重みをビット完全一致で復元する."""
        if not self._backups:
            self._active_id = None
            return False
        for name, orig in self._backups.items():
            mod = self._resolve_module(model, name)
            mod.weight.data.copy_(orig.to(device=mod.weight.device, dtype=mod.weight.dtype))
        self._backups.clear()
        self._active_id = None
        return True


class CartridgeRegistry:
    """ディスク上の `.aether1b` メモリカートリッジを管理し、1-of-N 自動ルーティングを行う."""

    def __init__(self, directory: Path | str = "checkpoints/cartridges") -> None:
        self.directory = Path(directory)
        self._metas: dict[str, CartridgeMeta] = {}
        self.refresh()

    def refresh(self) -> list[CartridgeMeta]:
        self._metas.clear()
        if not self.directory.is_dir():
            return []
        for p in sorted(self.directory.glob("*.aether1b")):
            try:
                meta = read_cartridge_meta(p)
                self._metas[meta.cartridge_id] = meta
            except Exception:
                # Skip legacy LoRA .aether1b files (AETH1BL0) or corrupt files cleanly
                continue
        return list(self._metas.values())

    def list_cartridges(self) -> list[dict[str, Any]]:
        return [m.to_dict() for m in self._metas.values()]

    def get(self, cartridge_id: str) -> CartridgeMeta | None:
        return self._metas.get(cartridge_id)

    def route_query(self, query: str, min_score: float = 0.20) -> tuple[CartridgeMeta | None, float, list[dict[str, Any]]]:
        """クエリに対し最も関連度の高いカートリッジを 1 枚だけ選択する (1-of-N Routing).

        OOD クエリ（一般常識や無関係なコーディング質問）ではスコアが `min_score` 未満となり `None` を返すため、
        不要な記憶装着による干渉を 0% に防ぐ。
        """
        q_terms = extract_routing_terms(query)
        if not q_terms or not self._metas:
            return None, 0.0, []

        # Compute IDF across registered cartridges so unique project/entity tokens dominate!
        n_docs = len(self._metas)
        doc_freq: dict[str, int] = {}
        cart_term_sets: dict[str, set[str]] = {}
        for cid, meta in self._metas.items():
            tset = set(k.lower() for k in meta.keywords) | set(extract_routing_terms(meta.title))
            cart_term_sets[cid] = tset
            for t in tset:
                doc_freq[t] = doc_freq.get(t, 0) + 1

        q_set = set(q_terms)
        ranked: list[tuple[float, CartridgeMeta, list[str]]] = []
        for cid, meta in self._metas.items():
            tset = cart_term_sets[cid]
            matched = sorted(q_set & tset)
            if not matched:
                ranked.append((0.0, meta, []))
                continue
            idf_sum = 0.0
            for t in matched:
                df = doc_freq.get(t, 1)
                # Unique entity/code tokens (with digits or hyphens or title matches) get 1.8x boost
                idf = math.log((n_docs + 1.5) / (df + 0.5)) + 0.5
                is_specific = bool(re.search(r"[\d\-]", t)) or (t in meta.title.lower())
                idf_sum += idf * (1.8 if is_specific else 1.0)
            score = round(idf_sum / math.sqrt(len(q_set) + 1.0), 4)
            ranked.append((score, meta, matched))

        ranked.sort(key=lambda x: x[0], reverse=True)
        debug = [
            {"cartridge_id": m.cartridge_id, "title": m.title, "score": sc, "matched": mt[:8]}
            for sc, m, mt in ranked
        ]
        best_score, best_meta, _ = ranked[0]
        if best_score < min_score:
            return None, best_score, debug
        return best_meta, best_score, debug


def compute_nullspace_penalty(
    deltas: dict[str, torch.Tensor],
    ood_inputs: dict[str, torch.Tensor],
) -> torch.Tensor:
    """活性化 Null-Space ゲーティング項: mean_l ||ΔW_l @ H_ood_l^T||_F^2 / d_out.

    他ドメイン入力 `H_ood` に対する出力残差への書き込みをゼロへ押し潰し、
    一般常識・汎用コーディングおよび他カートリッジとの活性化干渉を抑止する。
    """
    pen = torch.tensor(0.0, device=next(iter(deltas.values())).device, dtype=torch.float32)
    count = 0
    for name, dw in deltas.items():
        if name not in ood_inputs:
            continue
        h = ood_inputs[name].to(device=dw.device, dtype=torch.float32)
        proj = F.linear(h, dw.float())
        pen = pen + proj.pow(2).sum() / max(1, dw.shape[0] * h.shape[0])
        count += 1
    return pen / max(1, count)


def train_nullspace_downproj_delta(
    target_layers: Iterable[tuple[str, nn.Linear]],
    loss_fn: Any,
    ood_inputs: dict[str, torch.Tensor] | None = None,
    *,
    steps: int = 16,
    lr: float = 4e-4,
    null_lambda: float = 2.0,
    anchor_lambda: float = 0.05,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """汎用 PyTorch モジュール群に対し Null-Space 制約付き IP-TTCD 差分 ΔW を高速学習する."""
    mods = list(target_layers)
    anchors: dict[str, torch.Tensor] = {}
    orig_dtypes: dict[str, torch.dtype] = {}
    params: list[nn.Parameter] = []

    for name, m in mods:
        orig_dtypes[name] = m.weight.dtype
        m.weight.data = m.weight.data.float()
        m.weight.requires_grad_(True)
        anchors[name] = m.weight.detach().clone()
        params.append(m.weight)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    ce_start = 0.0
    ce_end = 0.0
    null_end = 0.0

    for st in range(steps):
        opt.zero_grad(set_to_none=True)
        ce = loss_fn()
        if st == 0:
            ce_start = float(ce.item())
        ce_end = float(ce.item())

        deltas_live = {name: m.weight - anchors[name] for name, m in mods}
        total = ce
        if ood_inputs and null_lambda > 0:
            np_val = compute_nullspace_penalty(deltas_live, ood_inputs)
            null_end = float(np_val.item())
            total = total + null_lambda * np_val
        if anchor_lambda > 0:
            anc = sum(dw.pow(2).mean() for dw in deltas_live.values()) / max(1, len(deltas_live))
            total = total + anchor_lambda * anc
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    out_deltas: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, m in mods:
            out_deltas[name] = (m.weight.detach() - anchors[name]).cpu().float()
            # Restore original clean weight so caller can inject the 1-bit packed cartridge cleanly
            m.weight.data = anchors[name].to(dtype=orig_dtypes[name])
            m.weight.requires_grad_(False)

    return out_deltas, {
        "ce_start": round(ce_start, 5),
        "ce_end": round(ce_end, 5),
        "null_end": round(null_end, 6),
    }


# =============================================================================
# S^2-OrthoSlot: Dual-Orthogonal Sparse Ternary Continual Learning Engine
#   (1) Weight-Space Non-Collision: Frozen committed coordinate slots (0.0% overlap)
#   (2) Activation-Space Null-Space Projection: P_null = I - U U^T from prior rounds
#   (3) Spectral De-Spiking + Row-RMS Ternary Regulation
# =============================================================================
def project_to_nullspace(mat: torch.Tensor, u_basis: torch.Tensor | None) -> torch.Tensor:
    """行列 mat [d_out, d_in] の各行を直交基底 u_basis [d_in, r] の直交補空間へ射影する."""
    if u_basis is None:
        return mat
    u = u_basis.to(device=mat.device, dtype=mat.dtype)
    return mat - (mat @ u) @ u.T


def update_orthonormal_basis(
    prev_basis: torch.Tensor | None,
    activations: torch.Tensor,
    *,
    rank_per_round: int = 48,
    max_rank: int = 256,
) -> torch.Tensor:
    """新ラウンドの入力活性 [N, d_in] から主要右特異ベクトルを抽出し、既存直交基底へ QR 統合する."""
    h = activations.detach().float()
    if h.ndim > 2:
        h = h.reshape(-1, h.shape[-1])
    min_dim = min(h.shape[0], h.shape[1])
    k_new = max(1, min(rank_per_round, min_dim - 1)) if min_dim > 1 else 1
    if min_dim > max(k_new * 3, 128):
        # 大きい行列では svd_lowrank により CPU でも 100x+ 高速かつ高精度に上位特異空間を抽出
        q_svd = min(k_new + 12, min_dim)
        _, _, v_mat = torch.svd_lowrank(h, q=q_svd, niter=3)
        v_new = v_mat[:, :k_new]  # [d_in, k_new]
    else:
        _, _, vh = torch.linalg.svd(h, full_matrices=False)
        v_new = vh[:k_new].T  # [d_in, k_new]

    if prev_basis is None:
        u_cat = v_new
    else:
        u_prev = prev_basis.to(device=h.device, dtype=torch.float32)
        v_orth = v_new - u_prev @ (u_prev.T @ v_new)
        u_cat = torch.cat([u_prev, v_orth], dim=1)

    q, _ = torch.linalg.qr(u_cat, mode="reduced")
    if q.shape[1] > max_rank:
        q = q[:, :max_rank]
    return q.cpu()


def compute_adaptive_spectral_gate(
    top_svd_energy_frac: float,
    *,
    tau_low: float = 0.18,
    tau_high: float = 0.30,
    max_alpha: float = 1.0,
) -> float:
    """上位特異値エネルギー比 rho から安全低ランクチャネルの開放ゲート alpha in [0, max_alpha] を計算する.

    - rho <= tau_low  (個別事実型: 高ランク座標支配) -> alpha = 0.0 (従来の S^2-OrthoSlot と完全一致)
    - rho >= tau_high (共通書式スキル型: 低ランク支配) -> alpha = max_alpha (安全射影済み Low-Rank + Sparse)
    """
    if tau_high <= tau_low:
        return max_alpha if top_svd_energy_frac >= tau_high else 0.0
    if top_svd_energy_frac <= tau_low:
        return 0.0
    if top_svd_energy_frac >= tau_high:
        return float(max_alpha)
    return float(max_alpha * (top_svd_energy_frac - tau_low) / (tau_high - tau_low))


def apply_s2_orthoslot_transform(
    raw_deltas: dict[str, torch.Tensor],
    *,
    frozen_masks: dict[str, torch.Tensor] | None = None,
    null_bases: dict[str, torch.Tensor | None] | None = None,
    ood_anchor_bases: dict[str, torch.Tensor | None] | None = None,
    drop_top_svd: int = 2,
    keep_frac: float = 0.10,
    iso_gain: float = 0.85,
    adaptive_spectral_gate: bool = False,
    gate_tau_low: float = 0.18,
    gate_tau_high: float = 0.30,
    gate_max_alpha: float = 1.0,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, float]]:
    """二重直交スパース 3 値変換（S^2-OrthoSlot / S^2-AdaptiveOrthoSlot）を差分辞書へ適用する.

    `adaptive_spectral_gate=True` のとき:
      - 事実型更新（Top-r SVD エネルギー比 <= gate_tau_low）では alpha=0 となり上位特異スパイクを完全除去。
      - 書式スキル型更新（Top-r SVD エネルギー比 > gate_tau_low）では、過去ラウンド＋OOD アンカー空間の
        直交補空間へ射影した「安全な低ランク成分 L_safe」を alpha だけ開き、非衝突スパース 3 値座標へ加算する。

    Returns:
        (step_deltas, chosen_masks, stats)
    """
    out: dict[str, torch.Tensor] = {}
    chosen: dict[str, torch.Tensor] = {}
    collision_rates: list[float] = []
    zero_fracs: list[float] = []
    top_svd_fracs: list[float] = []
    gate_alphas: list[float] = []

    for name, d_cpu in raw_deltas.items():
        d0 = d_cpu.detach().float()
        if d0.ndim != 2:
            d0 = d0.reshape(d0.shape[0], -1)
        orig_norm = d0.norm().clamp(min=1e-12)
        d = d0.clone()

        top_comp: torch.Tensor | None = None
        rho = 0.0
        alpha = 0.0
        if drop_top_svd > 0 and min(d.shape[0], d.shape[1]) > drop_top_svd + 2:
            q_svd = min(drop_top_svd + 4, min(d.shape[0], d.shape[1]))
            u_s, s_s, v_s = torch.svd_lowrank(d, q=q_svd, niter=3)
            top_comp = (u_s[:, :drop_top_svd] * s_s[:drop_top_svd]) @ v_s[:, :drop_top_svd].T
            rho = float((s_s[:drop_top_svd].pow(2).sum() / d.pow(2).sum().clamp(min=1e-12)).item())
            d = d - top_comp
            if adaptive_spectral_gate:
                alpha = compute_adaptive_spectral_gate(
                    rho, tau_low=gate_tau_low, tau_high=gate_tau_high, max_alpha=gate_max_alpha
                )
        top_svd_fracs.append(rho)
        gate_alphas.append(alpha)

        res_norm = d.norm().clamp(min=1e-12)
        u_basis = null_bases.get(name) if null_bases is not None else None
        if u_basis is not None:
            d = project_to_nullspace(d, u_basis)

        fmask = None
        if frozen_masks is not None and name in frozen_masks:
            fmask = frozen_masks[name].to(device=d.device, dtype=torch.bool)
            d = torch.where(fmask, torch.zeros_like(d), d)

        abs_d = d.abs().flatten()
        k = max(1, int(keep_frac * abs_d.numel()))
        thresh = torch.topk(abs_d, k, largest=True, sorted=False).values.min().clamp(min=1e-12)
        mask = d.abs() >= thresh
        if fmask is not None:
            mask = mask & (~fmask)
            denom = float(mask.sum().item())
            collision_rates.append(float((mask & fmask).sum().item()) / max(1.0, denom))
        else:
            collision_rates.append(0.0)

        active_f = mask.float()
        row_sq = (d.pow(2) * active_f).sum(dim=1, keepdim=True)
        row_cnt = active_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        row_rms = (row_sq / row_cnt).sqrt()
        sgn = torch.where(d >= 0.0, torch.ones_like(d), -torch.ones_like(d))
        t_sparse = sgn * active_f * row_rms

        if alpha > 0.0 and top_comp is not None:
            # 安全化された低ランク・スキルチャネル: 過去ラウンド基底 + 汎用 OOD アンカー基底の直交補空間へ射影
            l_safe = top_comp
            if u_basis is not None:
                l_safe = project_to_nullspace(l_safe, u_basis)
            u_ood = ood_anchor_bases.get(name) if ood_anchor_bases is not None else None
            if u_ood is not None:
                l_safe = project_to_nullspace(l_safe, u_ood)
            # スパース残差を元の残差ノルムへ合わせたうえで安全低ランク成分を加算
            if t_sparse.norm() > 1e-12:
                t_sparse_scaled = t_sparse * (res_norm / t_sparse.norm())
            else:
                t_sparse_scaled = t_sparse
            t = alpha * l_safe + t_sparse_scaled
        else:
            t = t_sparse

        if t.norm() > 1e-12:
            t = t * (orig_norm * iso_gain / t.norm())

        zero_fracs.append(float((t_sparse == 0.0).float().mean().item()))
        out[name] = t.cpu()
        chosen[name] = mask.cpu()

    return out, chosen, {
        "collision_rate": round(sum(collision_rates) / max(1, len(collision_rates)), 5),
        "mean_zero_frac": round(sum(zero_fracs) / max(1, len(zero_fracs)), 4),
        "mean_top_svd_energy": round(sum(top_svd_fracs) / max(1, len(top_svd_fracs)), 4),
        "mean_gate_alpha": round(sum(gate_alphas) / max(1, len(gate_alphas)), 4),
        "keep_frac": float(keep_frac),
        "iso_gain": float(iso_gain),
    }


class ContinualOrthoSlotSession:
    """Zero-Replay で多段階の知識・スキルを継ぎ足し続ける永続継続学習セッション（S^2-OrthoSlot）.

    各ラウンドの学習後に以下を自動管理する:
      - `cum_deltas`: ベース重みからの累積差分
      - `frozen_masks`: 過去ラウンドに割り当て済みの物理凍結座標マスク（衝突率 0.0%）
      - `null_bases`: 過去ラウンドの学習入力活性部分空間の正規直交基底 U
    `save_state()` / `load_state()` でセッションをディスクに永続化し、後日さらに新しいラウンドを
    Zero-Replay のまま追加学習・`.aether1b` カートリッジ出力できる。
    """

    def __init__(
        self,
        layer_shapes: dict[str, tuple[int, int]],
        *,
        drop_top_svd: int = 2,
        keep_frac: float = 0.10,
        iso_gain: float = 0.85,
        rank_per_round: int = 48,
        max_basis_rank: int = 256,
        adaptive_spectral_gate: bool = False,
        gate_tau_low: float = 0.18,
        gate_tau_high: float = 0.30,
        gate_max_alpha: float = 1.0,
        layer_shard_groups: int = 1,
    ) -> None:
        self.layer_shapes = {k: (int(v[0]), int(v[1])) for k, v in layer_shapes.items()}
        self.drop_top_svd = drop_top_svd
        self.keep_frac = keep_frac
        self.iso_gain = iso_gain
        self.rank_per_round = rank_per_round
        self.max_basis_rank = max_basis_rank
        self.adaptive_spectral_gate = adaptive_spectral_gate
        self.gate_tau_low = gate_tau_low
        self.gate_tau_high = gate_tau_high
        self.gate_max_alpha = gate_max_alpha
        self.layer_shard_groups = max(1, int(layer_shard_groups))
        self.round_count = 0
        self.round_history: list[dict[str, Any]] = []
        self.cum_deltas: dict[str, torch.Tensor] = {
            k: torch.zeros(shape, dtype=torch.float32) for k, shape in self.layer_shapes.items()
        }
        self.frozen_masks: dict[str, torch.Tensor] = {
            k: torch.zeros(shape, dtype=torch.bool) for k, shape in self.layer_shapes.items()
        }
        self.null_bases: dict[str, torch.Tensor | None] = {k: None for k in self.layer_shapes}
        self.ood_anchor_bases: dict[str, torch.Tensor | None] = {k: None for k in self.layer_shapes}

    def active_layer_names_for_next_round(self) -> list[str]:
        """Layer-Sharded OrthoSlot: 次のラウンドが担当する層シャード名リストを返す."""
        names = list(self.layer_shapes.keys())
        g = min(self.layer_shard_groups, len(names))
        if g <= 1:
            return names
        # インターリーブ（層を均等分散）でシャード分割し、深さバイアスを最小化しつつ各層の更新頻度を 1/g に削減
        shard_idx = self.round_count % g
        return [n for i, n in enumerate(names) if i % g == shard_idx]

    def set_ood_anchor_activations(
        self,
        ood_activations: dict[str, torch.Tensor],
        *,
        rank: int = 64,
    ) -> None:
        """汎用 OOD アンカー活性から安全低ランク射影用の直交基底を事前登録する."""
        for name, acts in ood_activations.items():
            if name in self.ood_anchor_bases:
                self.ood_anchor_bases[name] = update_orthonormal_basis(
                    None, acts, rank_per_round=rank, max_rank=rank
                )

    @classmethod
    def from_layers(cls, target_layers: Iterable[tuple[str, nn.Linear]], **kwargs: Any) -> ContinualOrthoSlotSession:
        shapes = {name: (int(m.weight.shape[0]), int(m.weight.shape[1])) for name, m in target_layers}
        return cls(shapes, **kwargs)

    def commit_round_delta(
        self,
        raw_deltas: dict[str, torch.Tensor],
        *,
        round_activations: dict[str, torch.Tensor] | None = None,
        round_label: str = "",
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """1 ラウンド分の生差分を S^2-OrthoSlot 変換して累積・座標ロック・直交基底更新する."""
        step_deltas, chosen_masks, stats = apply_s2_orthoslot_transform(
            raw_deltas,
            frozen_masks=self.frozen_masks,
            null_bases=self.null_bases,
            ood_anchor_bases=self.ood_anchor_bases,
            drop_top_svd=self.drop_top_svd,
            keep_frac=self.keep_frac,
            iso_gain=self.iso_gain,
            adaptive_spectral_gate=self.adaptive_spectral_gate,
            gate_tau_low=self.gate_tau_low,
            gate_tau_high=self.gate_tau_high,
            gate_max_alpha=self.gate_max_alpha,
        )
        for name in self.cum_deltas:
            if name in step_deltas:
                self.cum_deltas[name] = self.cum_deltas[name] + step_deltas[name]
                self.frozen_masks[name] |= chosen_masks[name]

        if round_activations is not None:
            for name, acts in round_activations.items():
                if name in self.null_bases:
                    self.null_bases[name] = update_orthonormal_basis(
                        self.null_bases[name],
                        acts,
                        rank_per_round=self.rank_per_round,
                        max_rank=self.max_basis_rank,
                    )

        self.round_count += 1
        occ = round(
            sum(float(m.float().mean().item()) for m in self.frozen_masks.values()) / max(1, len(self.frozen_masks)),
            4,
        )
        info = {
            "round": self.round_count,
            "label": round_label or f"round_{self.round_count}",
            "cum_slot_occupancy": occ,
            **stats,
        }
        self.round_history.append(info)
        return step_deltas, info

    def train_and_commit_round(
        self,
        target_layers: Iterable[tuple[str, nn.Linear]],
        loss_fn: Any,
        *,
        round_activations: dict[str, torch.Tensor] | None = None,
        steps: int = 16,
        lr: float = 4e-4,
        anchor_lambda: float = 0.02,
        round_label: str = "",
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """凍結スロット＆Null-Space 勾配射影付きで 1 ラウンド学習し、そのままコミット・反映する."""
        mods = list(target_layers)
        start_w: dict[str, torch.Tensor] = {}
        orig_dtypes: dict[str, torch.dtype] = {}
        params: list[nn.Parameter] = []
        dev_frozen: dict[str, torch.Tensor] = {}
        dev_bases: dict[str, torch.Tensor | None] = {}

        for name, m in mods:
            orig_dtypes[name] = m.weight.dtype
            m.weight.data = m.weight.data.float()
            m.weight.requires_grad_(True)
            start_w[name] = m.weight.detach().clone()
            params.append(m.weight)
            dev_frozen[name] = self.frozen_masks[name].to(device=m.weight.device)
            u = self.null_bases.get(name)
            dev_bases[name] = u.to(device=m.weight.device, dtype=torch.float32) if u is not None else None

        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        loss_start = 0.0
        loss_end = 0.0
        for st in range(steps):
            opt.zero_grad(set_to_none=True)
            ce = loss_fn()
            if st == 0:
                loss_start = float(ce.item())
            loss_end = float(ce.item())
            total = ce
            if anchor_lambda > 0:
                anc = sum(((m.weight - start_w[name]) ** 2).mean() for name, m in mods) / max(1, len(mods))
                total = total + anchor_lambda * anc
            total.backward()
            with torch.no_grad():
                for name, m in mods:
                    if m.weight.grad is None:
                        continue
                    if dev_bases[name] is not None:
                        m.weight.grad.copy_(project_to_nullspace(m.weight.grad, dev_bases[name]))
                    m.weight.grad.masked_fill_(dev_frozen[name], 0.0)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            with torch.no_grad():
                for name, m in mods:
                    m.weight.data = torch.where(dev_frozen[name], start_w[name], m.weight.data)

        raw_deltas: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, m in mods:
                d = (m.weight.detach() - start_w[name]).float()
                if dev_bases[name] is not None:
                    d = project_to_nullspace(d, dev_bases[name])
                    d = torch.where(dev_frozen[name], torch.zeros_like(d), d)
                raw_deltas[name] = d.cpu()
                m.weight.requires_grad_(False)

        step_deltas, info = self.commit_round_delta(
            raw_deltas, round_activations=round_activations, round_label=round_label
        )
        # Apply the committed S^2-OrthoSlot step cleanly on top of start_w
        with torch.no_grad():
            for name, m in mods:
                new_w = start_w[name] + step_deltas[name].to(device=start_w[name].device, dtype=torch.float32)
                m.weight.data = new_w.to(dtype=orig_dtypes[name])

        info["loss_start"] = round(loss_start, 5)
        info["loss_end"] = round(loss_end, 5)
        return step_deltas, info

    def save_state(self, path: Path) -> Path:
        """永続継続学習セッション（累積差分・凍結マスク・直交基底）を保存する."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "version": 1,
                "layer_shapes": self.layer_shapes,
                "drop_top_svd": self.drop_top_svd,
                "keep_frac": self.keep_frac,
                "iso_gain": self.iso_gain,
                "rank_per_round": self.rank_per_round,
                "max_basis_rank": self.max_basis_rank,
                "adaptive_spectral_gate": self.adaptive_spectral_gate,
                "gate_tau_low": self.gate_tau_low,
                "gate_tau_high": self.gate_tau_high,
                "gate_max_alpha": self.gate_max_alpha,
                "layer_shard_groups": self.layer_shard_groups,
                "round_count": self.round_count,
                "round_history": self.round_history,
                "cum_deltas": self.cum_deltas,
                "frozen_masks": self.frozen_masks,
                "null_bases": self.null_bases,
                "ood_anchor_bases": self.ood_anchor_bases,
            },
            p,
        )
        return p

    @classmethod
    def load_state(cls, path: Path) -> ContinualOrthoSlotSession:
        d = torch.load(Path(path), map_location="cpu", weights_only=False)
        sess = cls(
            d["layer_shapes"],
            drop_top_svd=d["drop_top_svd"],
            keep_frac=d["keep_frac"],
            iso_gain=d["iso_gain"],
            rank_per_round=d["rank_per_round"],
            max_basis_rank=d["max_basis_rank"],
            adaptive_spectral_gate=d.get("adaptive_spectral_gate", False),
            gate_tau_low=d.get("gate_tau_low", 0.18),
            gate_tau_high=d.get("gate_tau_high", 0.30),
            gate_max_alpha=d.get("gate_max_alpha", 1.0),
            layer_shard_groups=d.get("layer_shard_groups", 1),
        )
        sess.round_count = int(d["round_count"])
        sess.round_history = list(d["round_history"])
        sess.cum_deltas = d["cum_deltas"]
        sess.frozen_masks = d["frozen_masks"]
        sess.null_bases = d["null_bases"]
        sess.ood_anchor_bases = d.get("ood_anchor_bases", {k: None for k in sess.layer_shapes})
        return sess

    def export_cartridge(
        self,
        out_path: Path,
        *,
        cartridge_id: str,
        title: str,
        model_id: str = "Qwen/Qwen3.5-4B",
        keywords: list[str] | None = None,
        source_text: str = "",
    ) -> CartridgeMeta:
        """累積差分をそのまま S^2-Ternary 圧縮 `.aether1b` カートリッジとして書き出す."""
        return pack_s2_ternary_cartridge(
            self.cum_deltas,
            out_path,
            cartridge_id=cartridge_id,
            title=title,
            model_id=model_id,
            drop_top_svd=0,  # Already de-spiked per round
            keep_frac=min(1.0, max(self.keep_frac * max(1, self.round_count), 0.15)),
            iso_norm=False,
            keywords=keywords,
            source_text=source_text,
            num_facts=self.round_count,
            extra={"continual_rounds": self.round_count, "method": "s2_orthoslot"},
        )
