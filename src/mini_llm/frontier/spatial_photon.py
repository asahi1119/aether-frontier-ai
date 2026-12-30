"""Spatial PHOTON: 既存 VLM を「再学習なし」で高速化する粗→密 階層視覚エンコードエンジン.

着想: Fujitsu Kozuchi PHOTON / Spatial PHOTON（既存 VLM の視覚エンコーダを再学習せずに
人間の中心窩視覚のように重要領域へ計算を集中させる階層処理）。

仕組み（2 段階・再学習ゼロ）:
  Stage 1 [Coarse Global Scan]:
    4K 等の高解像度画像を軽量な粗解像度（長辺 ~480px）へ落とし、局所エッジ密度・高周波
    分散（文字・コード・数値・図表に強く反応、余白や背景はほぼ 0）から空間重要度マップ
    S(y, x) を数ミリ秒で算出。空間 NMS で重ならない重要領域（ROI）を上位 K 個抽出。
  Stage 2 [Foveated High-Res Packing]:
    - 全体文脈用の軽量グローバル画像（低トークン数）
    - 重要領域（ROI）を元画像の 1:1 高解像度（または予算内最大解像度）で切り出した高精細タイル
    を組み合わせて既存 VLM へ入力。4K 画像（そのままなら ~8,160 視覚トークン）を
    600〜1,100 トークン（約 7〜13 倍削減、ViT の O(N^2) 計算を劇的短縮）へ圧縮しつつ、
    細かい文字・コード・数値の可読性を維持・向上させる。

付帯機能:
  - `build_qwen35_vlm_inputs`: `torchvision` 非依存で `Qwen3.5-4B` 等の公式 `pixel_values` /
    `image_grid_thw` / `mm_token_type_ids` をビット互換生成。
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


@dataclass
class SpatialROI:
    """粗スキャンで検出された高情報領域（元画像ピクセル座標）."""

    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    visual_tokens: int = 0

    @property
    def width(self) -> int:
        return max(1, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(1, self.y2 - self.y1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "width": self.width,
            "height": self.height,
            "score": round(self.score, 4),
            "visual_tokens": self.visual_tokens,
        }


@dataclass
class SpatialPhotonPlan:
    """Spatial PHOTON の 1 画像に対する圧縮計画と実測統計."""

    orig_width: int
    orig_height: int
    naive_visual_tokens: int
    global_size: tuple[int, int]
    global_visual_tokens: int
    rois: list[SpatialROI]
    total_visual_tokens: int
    token_reduction_ratio: float
    attention_flops_reduction: float
    scan_ms: float
    images: list[Image.Image]  # [global_thumb, roi_1, roi_2, ...]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "orig_size": [self.orig_width, self.orig_height],
            "naive_visual_tokens": self.naive_visual_tokens,
            "global_size": list(self.global_size),
            "global_visual_tokens": self.global_visual_tokens,
            "num_rois": len(self.rois),
            "rois": [r.to_dict() for r in self.rois],
            "total_visual_tokens": self.total_visual_tokens,
            "token_reduction_ratio": round(self.token_reduction_ratio, 2),
            "attention_flops_reduction": round(self.attention_flops_reduction, 1),
            "scan_ms": round(self.scan_ms, 2),
        }


def align_dim(val: int, factor: int = 32, minimum: int = 32) -> int:
    """VLM パッチ統合単位（Qwen3.5 は patch=16 * merge=2 = 32）へ丸める."""
    return max(minimum, int(round(val / factor)) * factor)


def smart_resize_dims(
    height: int,
    width: int,
    *,
    factor: int = 32,
    min_pixels: int = 32 * 32 * 4,
    max_pixels: int = 32 * 32 * 256,
) -> tuple[int, int]:
    """アスペクト比を保ちつつ `factor` の倍数かつ指定ピクセル予算内にリサイズ寸法を計算."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / max(1, height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return int(h_bar), int(w_bar)


def count_visual_tokens(width: int, height: int, *, patch_size: int = 16, merge_size: int = 2) -> int:
    factor = patch_size * merge_size
    return max(1, (align_dim(width, factor) // factor) * (align_dim(height, factor) // factor))


class SpatialPhotonEngine:
    """再学習ゼロで高解像度画像を粗→密（Global + Foveated ROI）圧縮する Spatial PHOTON エンジン."""

    def __init__(
        self,
        *,
        patch_size: int = 16,
        merge_size: int = 2,
        global_max_tokens: int = 256,
        max_rois: int = 3,
        roi_max_tokens_each: int = 256,
        coarse_scan_max_edge: int = 480,
        grid_cells_x: int = 24,
        grid_cells_y: int = 14,
        saliency_threshold_quantile: float = 0.72,
    ) -> None:
        self.patch_size = patch_size
        self.merge_size = merge_size
        self.factor = patch_size * merge_size
        self.global_max_tokens = global_max_tokens
        self.max_rois = max_rois
        self.roi_max_tokens_each = roi_max_tokens_each
        self.coarse_scan_max_edge = coarse_scan_max_edge
        self.grid_cells_x = grid_cells_x
        self.grid_cells_y = grid_cells_y
        self.saliency_threshold_quantile = saliency_threshold_quantile

    def _compute_saliency_grid(self, img: Image.Image) -> np.ndarray:
        """粗解像度画像から文字・コード・図表の高周波エッジ＋コントラスト重要度グリッドを高速計算."""
        w, h = img.size
        scale = min(1.0, self.coarse_scan_max_edge / max(w, h))
        sw = max(32, int(round(w * scale)))
        sh = max(32, int(round(h * scale)))
        gray = np.asarray(img.convert("L").resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

        # 縦横エッジ勾配 + 2次微分（細かい文字ストロークに極めて高感度、単色背景・滑らかなグラデーションは ~0）
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        lap = np.abs(
            4.0 * gray
            - np.roll(gray, 1, axis=0)
            - np.roll(gray, -1, axis=0)
            - np.roll(gray, 1, axis=1)
            - np.roll(gray, -1, axis=1)
        )
        # 端のラップアラウンド除去
        lap[0, :] = 0.0
        lap[-1, :] = 0.0
        lap[:, 0] = 0.0
        lap[:, -1] = 0.0

        energy = 0.45 * (gx + gy) + 0.55 * lap

        # グリッドセル単位に集約（最大値 + 平均値 + エッジ密度で文字塊を的確に捕捉）
        gy_n, gx_n = self.grid_cells_y, self.grid_cells_x
        grid = np.zeros((gy_n, gx_n), dtype=np.float32)
        ys = np.linspace(0, sh, gy_n + 1, dtype=int)
        xs = np.linspace(0, sw, gx_n + 1, dtype=int)
        for iy in range(gy_n):
            y0, y1 = ys[iy], max(ys[iy] + 1, ys[iy + 1])
            for ix in range(gx_n):
                x0, x1 = xs[ix], max(xs[ix] + 1, xs[ix + 1])
                patch = energy[y0:y1, x0:x1]
                high_density = float((patch > 0.06).mean())
                grid[iy, ix] = float(patch.mean()) * 2.0 + high_density * 0.8 + float(patch.std()) * 0.6
        return grid

    def _detect_rois(self, img: Image.Image, grid: np.ndarray) -> list[SpatialROI]:
        """連結成分クラスタリング + 空間 NMS で元画像上の重要領域 (ROI) バウンディングボックスを抽出."""
        w, h = img.size
        gy_n, gx_n = grid.shape
        pos_vals = grid[grid > 1e-4]
        if pos_vals.size == 0 or self.max_rois <= 0:
            return []

        thresh = max(float(np.quantile(pos_vals, self.saliency_threshold_quantile)), float(pos_vals.max()) * 0.28)
        active = grid >= thresh

        # 8近傍 BFS で重要セルの塊（文字ブロック・コードペイン・図表パネル）を抽出
        visited = np.zeros_like(active, dtype=bool)
        candidates: list[tuple[float, int, int, int, int]] = []  # (score, c_x1, c_y1, c_x2, c_y2)
        for iy in range(gy_n):
            for ix in range(gx_n):
                if not active[iy, ix] or visited[iy, ix]:
                    continue
                stack = [(iy, ix)]
                visited[iy, ix] = True
                cells: list[tuple[int, int]] = []
                while stack:
                    cy, cx = stack.pop()
                    cells.append((cy, cx))
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < gy_n and 0 <= nx < gx_n and active[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = True
                                stack.append((ny, nx))
                y_min = min(c[0] for c in cells)
                y_max = max(c[0] for c in cells) + 1
                x_min = min(c[1] for c in cells)
                x_max = max(c[1] for c in cells) + 1
                sub = grid[y_min:y_max, x_min:x_max]
                # 総情報量と密度のバランススコア（小さすぎるノイズと画像全体を除外）
                area_frac = ((y_max - y_min) * (x_max - x_min)) / float(gy_n * gx_n)
                if area_frac > 0.72:
                    continue
                score = float(sub.sum()) * (0.5 + 0.5 * float(sub.mean()))
                candidates.append((score, x_min, y_min, x_max, y_max))

        # もし連結成分が広すぎて除外された場合は、スライディングウィンドウ（5x3セル）で最も濃い領域を拾う
        if not candidates:
            win_y, win_x = min(4, gy_n), min(7, gx_n)
            best_list: list[tuple[float, int, int, int, int]] = []
            for iy in range(0, max(1, gy_n - win_y + 1)):
                for ix in range(0, max(1, gx_n - win_x + 1)):
                    s = float(grid[iy : iy + win_y, ix : ix + win_x].sum())
                    best_list.append((s, ix, iy, ix + win_x, iy + win_y))
            candidates = best_list

        candidates.sort(key=lambda t: t[0], reverse=True)

        # ピクセル座標へ戻し、マージン追加 + IoU NMS で上位 K 個を選択
        rois: list[SpatialROI] = []
        pad_x = max(24, int(w / gx_n * 0.65))
        pad_y = max(24, int(h / gy_n * 0.65))

        for score, cx1, cy1, cx2, cy2 in candidates:
            if len(rois) >= self.max_rois:
                break
            x1 = max(0, int(cx1 * w / gx_n) - pad_x)
            y1 = max(0, int(cy1 * h / gy_n) - pad_y)
            x2 = min(w, int(cx2 * w / gx_n) + pad_x)
            y2 = min(h, int(cy2 * h / gy_n) + pad_y)
            if (x2 - x1) < 64 or (y2 - y1) < 64:
                continue
            # IoU 重複チェック
            overlap = False
            for r in rois:
                ix1, iy1 = max(x1, r.x1), max(y1, r.y1)
                ix2, iy2 = min(x2, r.x2), min(y2, r.y2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                union = (x2 - x1) * (y2 - y1) + r.width * r.height - inter
                if union > 0 and (inter / union) > 0.25:
                    overlap = True
                    break
            if overlap:
                continue
            rois.append(SpatialROI(x1=x1, y1=y1, x2=x2, y2=y2, score=score))
        return rois

    def compress(self, image: Image.Image | str | Path) -> SpatialPhotonPlan:
        """1 枚の高解像度画像を Spatial PHOTON 階層表現（Global + 高精細 ROI 群）へ変換する."""
        t0 = time.perf_counter()
        img = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
        orig_w, orig_h = img.size
        naive_tokens = count_visual_tokens(orig_w, orig_h, patch_size=self.patch_size, merge_size=self.merge_size)

        # Stage 1: Coarse Scan -> ROI 検出
        grid = self._compute_saliency_grid(img)
        rois = self._detect_rois(img, grid)

        # Stage 2a: Global low-res context thumbnail
        gh, gw = smart_resize_dims(
            orig_h,
            orig_w,
            factor=self.factor,
            min_pixels=self.factor * self.factor * 16,
            max_pixels=self.factor * self.factor * self.global_max_tokens,
        )
        global_img = img.resize((gw, gh), Image.Resampling.BICUBIC)
        global_tokens = (gh // self.factor) * (gw // self.factor)

        # Stage 2b: High-res Foveated ROI crops (元解像度 1:1 を極力維持、予算超過時のみ最小縮小)
        out_images: list[Image.Image] = [global_img]
        roi_tokens_total = 0
        for roi in rois:
            crop = img.crop((roi.x1, roi.y1, roi.x2, roi.y2))
            ch, cw = smart_resize_dims(
                crop.height,
                crop.width,
                factor=self.factor,
                min_pixels=self.factor * self.factor * 16,
                max_pixels=self.factor * self.factor * self.roi_max_tokens_each,
            )
            # 元解像度より無理に拡大はしない（1:1 上限、ただし factor の倍数に揃える）
            if cw > align_dim(crop.width, self.factor):
                cw = align_dim(crop.width, self.factor)
            if ch > align_dim(crop.height, self.factor):
                ch = align_dim(crop.height, self.factor)
            crop_resized = crop.resize((cw, ch), Image.Resampling.BICUBIC)
            roi.visual_tokens = (ch // self.factor) * (cw // self.factor)
            roi_tokens_total += roi.visual_tokens
            out_images.append(crop_resized)

        total_tokens = global_tokens + roi_tokens_total
        token_red = float(naive_tokens) / max(1.0, float(total_tokens))
        # ViT self-attention は各画像内パッチ数の2乗和に比例: naive^2 / sum(img_i^2)
        sum_sq = (global_tokens ** 2) + sum(r.visual_tokens ** 2 for r in rois)
        flops_red = float(naive_tokens ** 2) / max(1.0, float(sum_sq))
        scan_ms = (time.perf_counter() - t0) * 1000.0

        return SpatialPhotonPlan(
            orig_width=orig_w,
            orig_height=orig_h,
            naive_visual_tokens=naive_tokens,
            global_size=(gw, gh),
            global_visual_tokens=global_tokens,
            rois=rois,
            total_visual_tokens=total_tokens,
            token_reduction_ratio=token_red,
            attention_flops_reduction=flops_red,
            scan_ms=scan_ms,
            images=out_images,
        )


def patchify_pil_for_qwen35(
    img: Image.Image,
    *,
    patch_size: int = 16,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
    max_tokens: int | None = None,
) -> tuple[torch.Tensor, list[int], int]:
    """PIL.Image を `torchvision` 非依存で Qwen3.5 VLM 公式仕様の (pixel_values, [1, gh, gw], n_tokens) へ変換."""
    rgb = img.convert("RGB")
    factor = patch_size * merge_size
    if max_tokens is not None:
        th, tw = smart_resize_dims(
            rgb.height, rgb.width, factor=factor, min_pixels=factor * factor * 4, max_pixels=factor * factor * max_tokens
        )
    else:
        th = align_dim(rgb.height, factor)
        tw = align_dim(rgb.width, factor)
    if (rgb.width, rgb.height) != (tw, th):
        rgb = rgb.resize((tw, th), Image.Resampling.BICUBIC)

    arr = np.asarray(rgb, dtype=np.float32) / 255.0  # [H, W, 3]
    arr = (arr - 0.5) / 0.5  # Qwen3.5 image_mean=0.5, image_std=0.5
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]

    grid_h, grid_w = th // patch_size, tw // patch_size
    patches = tensor.reshape(
        1, 3, grid_h // merge_size, merge_size, patch_size, grid_w // merge_size, merge_size, patch_size
    )
    patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)
    flat = (
        patches.unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, temporal_patch_size, -1, -1)
        .reshape(grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size)
    )
    n_visual_tokens = (grid_h // merge_size) * (grid_w // merge_size)
    return flat, [1, grid_h, grid_w], n_visual_tokens


def build_qwen35_vlm_inputs(
    tokenizer: Any,
    images: list[Image.Image],
    question: str,
    *,
    system_prompt: str = "You are a precise visual assistant. Answer concisely with ONLY the requested exact text, code, or value.",
    image_labels: list[str] | None = None,
    max_tokens_per_image: int | None = None,
    device: str | torch.device = "cuda",
) -> dict[str, torch.Tensor]:
    """複数画像 + 質問テキストから Qwen3.5-4B 用の完全な推論入力辞書（M-RoPE 用 mm_token_type_ids 含む）を構築."""
    pix_list: list[torch.Tensor] = []
    grid_list: list[list[int]] = []
    vision_blocks: list[str] = []

    for idx, im in enumerate(images):
        pv, thw, n_tok = patchify_pil_for_qwen35(im, max_tokens=max_tokens_per_image)
        pix_list.append(pv)
        grid_list.append(thw)
        label_prefix = f"{image_labels[idx]}: " if (image_labels and idx < len(image_labels)) else ""
        vision_blocks.append(f"{label_prefix}<|vision_start|>" + ("<|image_pad|>" * n_tok) + "<|vision_end|>")

    user_content = "\n".join(vision_blocks) + f"\n{question}"
    prompt_text = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n"
    )
    enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]

    image_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    mm_token_type_ids = (input_ids == image_token_id).to(dtype=torch.int32)

    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "pixel_values": torch.cat(pix_list, dim=0).to(device),
        "image_grid_thw": torch.tensor(grid_list, dtype=torch.long, device=device),
        "mm_token_type_ids": mm_token_type_ids.to(device),
    }


# =============================================================================
# 新発明②: Query-Guided Spatial PHOTON v2 (Foveated Scout-and-Sniper, 再学習ゼロ)
#   画面全体がびっしり情報パネルで埋まり「エッジ密度だけ（v1）」では選べない
#   超高密度 4K 画面を突破する 2 段階・質問誘導ズーム方式:
#     Stage 1 [Scout]: 低解像度グローバル画像に薄い座標グリッド (A1..C4) を重ねて
#                      既存 VLM 自身に「質問に答えるために拡大すべきセル」を狙撃指定させる。
#     Stage 2 [Sniper]: 指定された 1〜2 セルだけをクリーンな元 4K から 1:1 高精細で
#                       切り出して回答（4K の 1/18 トークンで超高密度画面を精密読解）。
# =============================================================================
import re as _re
from PIL import ImageDraw as _ImageDraw
from PIL import ImageFont as _ImageFont


class QueryGuidedSpatialPhoton:
    """再学習ゼロ・質問誘導ズーム（Scout-and-Sniper Spatial PHOTON v2）."""

    def __init__(
        self,
        *,
        grid_rows: int = 3,
        grid_cols: int = 4,
        scout_max_tokens: int = 224,
        sniper_max_tokens_each: int = 288,
        crop_margin_frac: float = 0.12,
        patch_size: int = 16,
        merge_size: int = 2,
    ) -> None:
        self.grid_rows = max(2, min(6, int(grid_rows)))
        self.grid_cols = max(2, min(6, int(grid_cols)))
        self.scout_max_tokens = scout_max_tokens
        self.sniper_max_tokens_each = sniper_max_tokens_each
        self.crop_margin_frac = crop_margin_frac
        self.factor = patch_size * merge_size
        self.row_letters = [chr(ord("A") + r) for r in range(self.grid_rows)]

    def valid_cells(self) -> list[str]:
        return [f"{rl}{c + 1}" for rl in self.row_letters for c in range(self.grid_cols)]

    def build_scout_image(self, image: Image.Image) -> tuple[Image.Image, int]:
        """Stage 1 用: 低解像度グローバル画像に視認性の高い薄いグリッド線とセル番号 (A1..C4) を描画."""
        img = image.convert("RGB")
        gh, gw = smart_resize_dims(
            img.height,
            img.width,
            factor=self.factor,
            min_pixels=self.factor * self.factor * 16,
            max_pixels=self.factor * self.factor * self.scout_max_tokens,
        )
        scout = img.resize((gw, gh), Image.Resampling.BICUBIC)
        draw = _ImageDraw.Draw(scout)
        try:
            font = _ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", size=max(14, gw // 36))
        except Exception:
            font = _ImageFont.load_default()

        cell_w = gw / self.grid_cols
        cell_h = gh / self.grid_rows
        for c in range(1, self.grid_cols):
            x = int(round(c * cell_w))
            draw.line([(x, 0), (x, gh)], fill=(255, 220, 60), width=2)
        for r in range(1, self.grid_rows):
            y = int(round(r * cell_h))
            draw.line([(0, y), (gw, y)], fill=(255, 220, 60), width=2)

        for r, rl in enumerate(self.row_letters):
            for c in range(self.grid_cols):
                label = f"{rl}{c + 1}"
                lx = int(round(c * cell_w)) + 4
                ly = int(round(r * cell_h)) + 4
                # 小さな高コントラストバッジを各セル左上に描画（背景文字を極力隠さない）
                draw.rectangle([lx - 2, ly - 1, lx + 28, ly + 17], fill=(20, 20, 20), outline=(255, 220, 60), width=1)
                draw.text((lx + 1, ly), label, fill=(255, 235, 90), font=font)

        scout_tokens = (gh // self.factor) * (gw // self.factor)
        return scout, scout_tokens

    def build_scout_prompt(self, question: str, max_cells: int = 2) -> str:
        cells = ", ".join(self.valid_cells())
        return (
            f"This image is divided into a {self.grid_rows}x{self.grid_cols} labeled grid ({cells}). "
            f"To answer the question: \"{question}\", which 1 to {max_cells} grid cell(s) should we zoom into? "
            f"Output ONLY the cell ID(s) separated by commas (for example: B3 or A1, C4)."
        )

    def parse_scout_cells(self, scout_response: str, max_cells: int = 2) -> list[str]:
        """VLM の Stage 1 応答から有効なセル ID (例: ['B3', 'C4']) を順序保存で抽出."""
        valid = set(self.valid_cells())
        found: list[str] = []
        for m in _re.finditer(r"\b([A-F][1-6])\b", scout_response.upper()):
            cid = m.group(1)
            if cid in valid and cid not in found:
                found.append(cid)
                if len(found) >= max_cells:
                    break
        if not found:
            # フォールバック: 中央セルを選択
            mid_r = self.row_letters[self.grid_rows // 2]
            mid_c = (self.grid_cols // 2) + 1
            found = [f"{mid_r}{mid_c}"]
        return found

    def crop_sniper_cells(
        self,
        image: Image.Image,
        cell_ids: list[str],
    ) -> tuple[list[Image.Image], list[SpatialROI], int]:
        """Stage 2 用: 指定セル群をクリーンな元 4K 画像から余白マージン付き 1:1 高精細で切り出す."""
        img = image.convert("RGB")
        w, h = img.size
        cell_w = w / self.grid_cols
        cell_h = h / self.grid_rows
        mx = int(round(cell_w * self.crop_margin_frac))
        my = int(round(cell_h * self.crop_margin_frac))

        crops: list[Image.Image] = []
        rois: list[SpatialROI] = []
        total_tok = 0
        for cid in cell_ids:
            r = ord(cid[0].upper()) - ord("A")
            c = int(cid[1:]) - 1
            if not (0 <= r < self.grid_rows and 0 <= c < self.grid_cols):
                continue
            x1 = max(0, int(round(c * cell_w)) - mx)
            y1 = max(0, int(round(r * cell_h)) - my)
            x2 = min(w, int(round((c + 1) * cell_w)) + mx)
            y2 = min(h, int(round((r + 1) * cell_h)) + my)
            raw_crop = img.crop((x1, y1, x2, y2))
            ch, cw = smart_resize_dims(
                raw_crop.height,
                raw_crop.width,
                factor=self.factor,
                min_pixels=self.factor * self.factor * 16,
                max_pixels=self.factor * self.factor * self.sniper_max_tokens_each,
            )
            if cw > align_dim(raw_crop.width, self.factor):
                cw = align_dim(raw_crop.width, self.factor)
            if ch > align_dim(raw_crop.height, self.factor):
                ch = align_dim(raw_crop.height, self.factor)
            resized = raw_crop.resize((cw, ch), Image.Resampling.BICUBIC)
            n_tok = (ch // self.factor) * (cw // self.factor)
            total_tok += n_tok
            crops.append(resized)
            rois.append(SpatialROI(x1=x1, y1=y1, x2=x2, y2=y2, score=1.0, visual_tokens=n_tok))
        return crops, rois, total_tok

    _vlm_cache: dict[str, tuple[Any, Any]] = {}

    @classmethod
    def unload_cached_qwen35(cls) -> bool:
        """保持中の Qwen3.5 VLM キャッシュを解放して VRAM を空ける."""
        import gc

        if not cls._vlm_cache:
            return False
        cls._vlm_cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True

    def answer_with_qwen35(
        self,
        image: Image.Image,
        question: str,
        *,
        model_id: str = "Qwen/Qwen3.5-4B",
        max_cells: int = 2,
        max_new_tokens: int = 64,
        unload_after: bool = True,
    ) -> dict[str, Any]:
        """既存 Qwen3.5-4B VLM（再学習ゼロ）を使って Scout→Sniper 2 段階で 4K 画像の質問へ回答する."""
        import gc

        from transformers import AutoModelForImageTextToText, AutoTokenizer

        t0 = time.perf_counter()
        cached = self._vlm_cache.get(model_id)
        if cached is not None:
            model, tokenizer = cached
            reused_cache = True
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
            )
            model.eval()
            reused_cache = False
            if not unload_after:
                self._vlm_cache[model_id] = (model, tokenizer)
        try:
            scout_img, _ = self.build_scout_image(image)
            scout_prompt = self.build_scout_prompt(question, max_cells=max_cells)
            inp1 = build_qwen35_vlm_inputs(tokenizer, [scout_img], scout_prompt, device=model.device)
            inp1["pixel_values"] = inp1["pixel_values"].to(dtype=model.dtype)
            scout_tok = int(inp1["mm_token_type_ids"].sum().item())
            with torch.no_grad():
                out1 = model.generate(**inp1, max_new_tokens=12, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            scout_raw = tokenizer.decode(out1[0, inp1["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            picked_cells = self.parse_scout_cells(scout_raw, max_cells=max_cells)
            del inp1, out1
            torch.cuda.empty_cache()

            crops, rois, _ = self.crop_sniper_cells(image, picked_cells)
            labels = [f"Zoomed region {cid}" for cid in picked_cells]
            inp2 = build_qwen35_vlm_inputs(tokenizer, crops, question, image_labels=labels, device=model.device)
            inp2["pixel_values"] = inp2["pixel_values"].to(dtype=model.dtype)
            sniper_tok = int(inp2["mm_token_type_ids"].sum().item())
            with torch.no_grad():
                out2 = model.generate(**inp2, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            answer = tokenizer.decode(out2[0, inp2["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            del inp2, out2

            naive_tok = count_visual_tokens(image.width, image.height)
            tot_tok = scout_tok + sniper_tok
            return {
                "ok": True,
                "model_id": model_id,
                "answer": answer,
                "picked_cells": picked_cells,
                "scout_raw": scout_raw,
                "scout_tokens": scout_tok,
                "sniper_tokens": sniper_tok,
                "total_visual_tokens": tot_tok,
                "naive_visual_tokens": naive_tok,
                "token_reduction_ratio": round(float(naive_tok) / max(1.0, float(tot_tok)), 2),
                "rois": [r.to_dict() for r in rois],
                "reused_cache": reused_cache,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
        finally:
            if unload_after:
                self._vlm_cache.pop(model_id, None)
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


