"""新発明② 実測対決: Query-Guided Spatial PHOTON v2 (Scout-and-Sniper, 再学習ゼロ) vs v1 (エッジのみ) vs 単純縮小.

4K（3840x2160）画面いっぱいに「12 個の情報パネル」がぎっしり敷き詰められた超高密度ダッシュボード
（エッジ密度だけでは 12 パネル全てが同等に高く、質問非依存の v1 では歯が立たない最難関環境）で、
手元の Qwen/Qwen3.5-4B（clean BF16・再学習ゼロ！）を用いて 3 方式を直接対決させる:

  1. Naive-Downscale-256   : 単純縮小（約 252 tok）— 細かい数値が潰れて読めない
  2. Spatial-PHOTON v1     : ボトムアップ・エッジ密度のみ（質問を知らないため別パネルを拡大してしまう）
  3. Query-Guided v2 (NEW) : Stage 1 Scout (薄いグリッド A1..C4 の粗画像 ~200tok で VLM 自身が狙撃)
                             -> Stage 2 Sniper (狙撃セルだけ元 4K から 1:1 高精細読解 ~250tok)
"""

from __future__ import annotations

import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mini_llm.frontier.spatial_photon import (  # noqa: E402
    QueryGuidedSpatialPhoton,
    SpatialPhotonEngine,
    build_qwen35_vlm_inputs,
)

OUT_DIR = ROOT / "checkpoints" / "Spatial-PHOTON-v2-Invention"
SAMPLES_DIR = OUT_DIR / "samples"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "spatial_photon_v2_report.json"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/consola.ttf"]
        if bold
        else ["C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for cand in cands:
        if Path(cand).is_file():
            return ImageFont.truetype(cand, size=size)
    return ImageFont.load_default()


PANELS = [
    # Row A (y=0)
    ("A1", "AUTH-GATEWAY", (70, 150, 255), ["REGION: AP-EAST-1", "SECRET_PIN: 4821", "P99_MS: 14.2ms", "STATUS: ACTIVE"]),
    ("A2", "PAYMENT-CORE", (60, 200, 130), ["LEDGER: VER-9", "BATCH_COUNT: 37", "RETRY_LIMIT: 5", "STATUS: ACTIVE"]),
    ("A3", "SEARCH-INDEX", (170, 110, 255), ["SHARDS: 128", "QUERY_CODE: SX-774", "HIT_RATE: 98.4%", "STATUS: ACTIVE"]),
    ("A4", "GPU-CLUSTER", (250, 150, 60), ["NODES: 64x H200", "TEMP_PEAK: 71.5C", "JOB_ID: GPU-6092", "STATUS: BUSY"]),
    # Row B (y=1)
    ("B1", "MAIL-RELAY", (60, 200, 230), ["QUEUE_DEPTH: 142", "SMTP_PORT: 2587", "BOUNCE: 0.02%", "STATUS: ACTIVE"]),
    ("B2", "STORAGE-S3", (50, 185, 165), ["BUCKETS: 410", "REPLICA_KEY: ST-339", "FREE_TB: 812TB", "STATUS: ACTIVE"]),
    ("B3", "ML-TRAINER", (245, 105, 175), ["MODEL: PHOTON-35B", "LR_VAL: 3.75e-4", "STEP_NO: 94210", "STATUS: RUNNING"]),
    ("B4", "EDGE-CDN", (245, 195, 65), ["POPS: 94", "CACHE_TAG: ED-5519", "BW_GBPS: 412.6", "STATUS: ACTIVE"]),
    # Row C (y=2)
    ("C1", "BILLING-DB", (115, 125, 255), ["PRIMARY: DB-03", "AUDIT_NUM: 8830", "LOCK_WAIT: 2.1ms", "STATUS: ACTIVE"]),
    ("C2", "LOG-INGEST", (150, 220, 70), ["STREAMS: 1024", "DROP_RATE: 0.00%", "SINK_ID: LG-1904", "STATUS: ACTIVE"]),
    ("C3", "DNS-RESOLVER", (250, 95, 105), ["ZONES: 520", "DELTA_SCORE: 26", "TTL_SEC: 300", "STATUS: ACTIVE"]),
    ("C4", "QUANTUM-SYNC", (65, 225, 165), ["LINK: FIBER-09", "PHASE_ID: QS-8127", "DRIFT_NS: 0.41ns", "STATUS: LOCKED"]),
]


def generate_dense_12panel_4k() -> tuple[Path, list[dict[str, Any]]]:
    """4K (3840x2160) 全面に 12 パネルがぎっしり詰まった超高密度監視ダッシュボードを生成."""
    img = Image.new("RGB", (3840, 2160), color=(14, 17, 24))
    draw = ImageDraw.Draw(img)
    f_hdr = _load_font(56, bold=True)  # 大見出しは粗グローバルでも読める
    f_body = _load_font(22, bold=False)  # 中身の細かい値は高解像度でないと読めない！

    cols, rows = 4, 3
    cw, ch = 3840 // cols, 2160 // rows
    pad = 26

    for idx, (cell_id, title, accent, lines) in enumerate(PANELS):
        r, c = divmod(idx, cols)
        x1 = c * cw + pad
        y1 = r * ch + pad
        x2 = (c + 1) * cw - pad
        y2 = (r + 1) * ch - pad

        draw.rectangle([x1, y1, x2, y2], fill=(24, 29, 40), outline=accent, width=4)
        # ヘッダー帯
        draw.rectangle([x1 + 4, y1 + 4, x2 - 4, y1 + 110], fill=(34, 42, 58))
        draw.text((x1 + 36, y1 + 24), title, fill=accent, font=f_hdr)

        # 細かいメトリクス群（10行分ぎっしり描いて全パネルのエッジ密度を均一化！）
        y_cur = y1 + 145
        for ln in lines:
            draw.text((x1 + 38, y_cur), ln, fill=(225, 232, 242), font=f_body)
            y_cur += 44
        # 全パネルに均等なダミーログ行を追加してエッジ密度差を完全に消す
        for k in range(6):
            draw.text(
                (x1 + 38, y_cur + k * 36),
                f"[tick {100 + idx*10 + k}] worker_{k:02d} heartbeat ok | mem=64.2% | crc=0xA{k}F{idx:X}",
                fill=(135, 148, 168),
                font=f_body,
            )

    img_path = SAMPLES_DIR / "dense_12panel_4k.png"
    img.save(img_path)

    questions = [
        {
            "id": "q1_ml_trainer_step",
            "target_cells": ["B3"],
            "question": "In the ML-TRAINER panel, what is the exact integer value of STEP_NO? Output ONLY the number.",
            "answer_regex": r"\b94210\b",
            "expected": "94210",
            "max_cells": 1,
        },
        {
            "id": "q2_quantum_phase",
            "target_cells": ["C4"],
            "question": "In the QUANTUM-SYNC panel, what is the exact PHASE_ID? Output ONLY the ID.",
            "answer_regex": r"QS-8127",
            "expected": "QS-8127",
            "max_cells": 1,
        },
        {
            "id": "q3_auth_pin",
            "target_cells": ["A1"],
            "question": "In the AUTH-GATEWAY panel, what is the exact SECRET_PIN? Output ONLY the 4-digit number.",
            "answer_regex": r"\b4821\b",
            "expected": "4821",
            "max_cells": 1,
        },
        {
            "id": "q4_edge_cache_tag",
            "target_cells": ["B4"],
            "question": "In the EDGE-CDN panel, what is the exact CACHE_TAG? Output ONLY the tag.",
            "answer_regex": r"ED-5519",
            "expected": "ED-5519",
            "max_cells": 1,
        },
        {
            "id": "q5_billing_audit",
            "target_cells": ["C1"],
            "question": "In the BILLING-DB panel, what is the exact AUDIT_NUM? Output ONLY the number.",
            "answer_regex": r"\b8830\b",
            "expected": "8830",
            "max_cells": 1,
        },
        {
            "id": "q6_cross_panel_sum",
            "target_cells": ["A2", "C3"],
            "question": "Add BATCH_COUNT from PAYMENT-CORE and DELTA_SCORE from DNS-RESOLVER. Output ONLY the integer sum.",
            "answer_regex": r"\b63\b",
            "expected": "63 (37+26)",
            "max_cells": 2,
        },
    ]
    return img_path, questions


@torch.no_grad()
def infer_vlm(
    model: Any,
    tokenizer: Any,
    images: list[Image.Image],
    question: str,
    *,
    image_labels: list[str] | None = None,
    max_tokens_per_image: int | None = None,
    max_new_tokens: int = 16,
) -> dict[str, Any]:
    inputs = build_qwen35_vlm_inputs(
        tokenizer,
        images,
        question,
        image_labels=image_labels,
        max_tokens_per_image=max_tokens_per_image,
        device=model.device,
    )
    inputs["pixel_values"] = inputs["pixel_values"].to(dtype=model.dtype)
    n_tok = int(inputs["mm_token_type_ids"].sum().item())

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = model.model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"], return_dict=True)
    torch.cuda.synchronize()
    vit_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    torch.cuda.synchronize()
    e2e_ms = (time.perf_counter() - t1) * 1000.0
    ans = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    del inputs, out
    torch.cuda.empty_cache()
    return {"answer": ans, "visual_tokens": n_tok, "vit_ms": round(vit_ms, 1), "e2e_ms": round(e2e_ms, 1)}


def main() -> None:
    print("=" * 76)
    print("INVENTION #2: QUERY-GUIDED SPATIAL PHOTON v2 (DENSE 12-PANEL 4K DASHBOARD)")
    print("=" * 76, flush=True)

    img_path, questions = generate_dense_12panel_4k()
    img = Image.open(img_path).convert("RGB")

    model_id = "Qwen/Qwen3.5-4B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model.eval()
    print(f"  Loaded {model_id} (clean BF16, zero retraining, VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB)", flush=True)

    # Warmup
    _ = infer_vlm(model, tokenizer, [Image.new("RGB", (256, 256), (30, 30, 30))], "Say OK.", max_new_tokens=4)

    v1_engine = SpatialPhotonEngine(global_max_tokens=160, max_rois=2, roi_max_tokens_each=224)
    v2_engine = QueryGuidedSpatialPhoton(grid_rows=3, grid_cols=4, scout_max_tokens=224, sniper_max_tokens_each=256)

    # Stage 1 Scout 画像と v1 圧縮計画は事前作成（どちらも質問前または超軽量）
    v1_plan = v1_engine.compress(img)
    scout_img, scout_tok = v2_engine.build_scout_image(img)
    scout_img.save(SAMPLES_DIR / "scout_grid_preview.png")

    report: dict[str, Any] = {"model_id": model_id, "image": str(img_path), "modes": {}}

    # --- Mode 1: Naive Downscale (256 tok) ---
    print("\n--- MODE 1: Naive-Downscale-256 ---", flush=True)
    m1_rows, m1_hits = [], 0
    for q in questions:
        r = infer_vlm(model, tokenizer, [img], q["question"], max_tokens_per_image=256)
        ok = bool(re.search(q["answer_regex"], r["answer"], re.I))
        m1_hits += int(ok)
        r.update({"id": q["id"], "expected": q["expected"], "correct": ok})
        m1_rows.append(r)
        print(f"  [{q['id']:20s}] {'OK ' if ok else 'NG '} | tok={r['visual_tokens']:4d} | ViT={r['vit_ms']:6.1f}ms | ans={r['answer']!r}", flush=True)
    report["modes"]["downscale"] = {
        "hits": m1_hits, "total": len(questions),
        "mean_visual_tokens": round(sum(r["visual_tokens"] for r in m1_rows) / len(m1_rows), 1),
        "mean_vit_ms": round(sum(r["vit_ms"] for r in m1_rows) / len(m1_rows), 1),
        "cases": m1_rows,
    }

    # --- Mode 2: Spatial-PHOTON v1 (Bottom-Up Edge-Only — query-blind!) ---
    print("\n--- MODE 2: Spatial-PHOTON v1 (Edge-Only, Query-Blind) ---", flush=True)
    m2_rows, m2_hits = [], 0
    v1_labels = ["Global overview"] + [f"Auto ROI {i+1}" for i in range(len(v1_plan.rois))]
    for q in questions:
        r = infer_vlm(model, tokenizer, v1_plan.images, q["question"], image_labels=v1_labels)
        ok = bool(re.search(q["answer_regex"], r["answer"], re.I))
        m2_hits += int(ok)
        r.update({"id": q["id"], "expected": q["expected"], "correct": ok})
        m2_rows.append(r)
        print(f"  [{q['id']:20s}] {'OK ' if ok else 'NG '} | tok={r['visual_tokens']:4d} | ViT={r['vit_ms']:6.1f}ms | ans={r['answer']!r}", flush=True)
    report["modes"]["spatial_v1"] = {
        "hits": m2_hits, "total": len(questions),
        "mean_visual_tokens": round(sum(r["visual_tokens"] for r in m2_rows) / len(m2_rows), 1),
        "mean_vit_ms": round(sum(r["vit_ms"] for r in m2_rows) / len(m2_rows), 1),
        "cases": m2_rows,
    }

    # --- Mode 3: ★ NEW INVENTION: Query-Guided Spatial PHOTON v2 (Scout -> Sniper, Zero-Retrain!) ---
    print("\n--- MODE 3: Query-Guided Spatial PHOTON v2 (NEW: Scout -> Sniper, Zero-Retrain) ---", flush=True)
    m3_rows, m3_hits, scout_exact = [], 0, 0
    for q in questions:
        # Stage 1: Scout (low-res labeled grid -> VLM self-selects cell(s))
        scout_prompt = v2_engine.build_scout_prompt(q["question"], max_cells=q["max_cells"])
        r_scout = infer_vlm(model, tokenizer, [scout_img], scout_prompt, max_new_tokens=10)
        picked_cells = v2_engine.parse_scout_cells(r_scout["answer"], max_cells=q["max_cells"])
        cell_hit = all(tc in picked_cells for tc in q["target_cells"])
        scout_exact += int(cell_hit)

        # Stage 2: Sniper (1:1 high-res clean crops of ONLY the picked cells)
        sniper_crops, _, _ = v2_engine.crop_sniper_cells(img, picked_cells)
        sniper_labels = [f"Zoomed region {cid}" for cid in picked_cells]
        r_sniper = infer_vlm(model, tokenizer, sniper_crops, q["question"], image_labels=sniper_labels, max_new_tokens=16)

        ok = bool(re.search(q["answer_regex"], r_sniper["answer"], re.I))
        m3_hits += int(ok)
        tot_tok = r_scout["visual_tokens"] + r_sniper["visual_tokens"]
        tot_vit = round(r_scout["vit_ms"] + r_sniper["vit_ms"], 1)
        row = {
            "id": q["id"],
            "expected": q["expected"],
            "target_cells": q["target_cells"],
            "picked_cells": picked_cells,
            "scout_raw": r_scout["answer"],
            "scout_hit": cell_hit,
            "answer": r_sniper["answer"],
            "correct": ok,
            "scout_tokens": r_scout["visual_tokens"],
            "sniper_tokens": r_sniper["visual_tokens"],
            "visual_tokens": tot_tok,
            "vit_ms": tot_vit,
            "e2e_ms": round(r_scout["e2e_ms"] + r_sniper["e2e_ms"], 1),
        }
        m3_rows.append(row)
        print(
            f"  [{q['id']:20s}] {'OK ' if ok else 'NG '} | scout={picked_cells} (tgt={q['target_cells']}) | "
            f"tok={tot_tok:4d} ({r_scout['visual_tokens']}+{r_sniper['visual_tokens']}) | "
            f"ViT={tot_vit:6.1f}ms | ans={r_sniper['answer']!r}",
            flush=True,
        )

    report["modes"]["query_guided_v2"] = {
        "hits": m3_hits,
        "total": len(questions),
        "scout_targeting_hits": scout_exact,
        "mean_visual_tokens": round(sum(r["visual_tokens"] for r in m3_rows) / len(m3_rows), 1),
        "mean_vit_ms": round(sum(r["vit_ms"] for r in m3_rows) / len(m3_rows), 1),
        "token_reduction_vs_4k_8160": round(8160.0 / (sum(r["visual_tokens"] for r in m3_rows) / len(m3_rows)), 2),
        "cases": m3_rows,
    }
    print(
        f"\nSUMMARY (Dense 12-Panel 4K): Downscale={m1_hits}/6 | Spatial-v1(EdgeOnly)={m2_hits}/6 | "
        f"★ Query-Guided v2={m3_hits}/6 (Scout狙撃={scout_exact}/6, MeanTok={report['modes']['query_guided_v2']['mean_visual_tokens']}, "
        f"4K比 {report['modes']['query_guided_v2']['token_reduction_vs_4k_8160']}x削減!)",
        flush=True,
    )

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE -> {OUT_JSON}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
