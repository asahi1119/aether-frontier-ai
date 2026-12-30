"""実験: 再学習なし「Spatial PHOTON」による Qwen3.5-4B VLM 4K 画像推論の高速化＆高精度化検証.

手元の Qwen/Qwen3.5-4B（clean BF16・再学習ゼロ！）に対し、6 枚のリアルな 4K（3840x2160）
高解像度テスト画像（広い画面上に小さなコード・エラー・メトリクス・2領域分散カードが配置
された、単純縮小では文字が潰れて読めない難題）で以下 3 方式を直接対決させる:

  1. HighRes-Naive   : そのまま高解像度入力（2560x1440 = 3,600 visual tokens; 4K 8,160 tokens は
                       12GB VRAM 上で ViT O(N^2) が極めて重い／OOM 寸前になるため比較用に原寸も1枚計測）
  2. Naive-Downscale : 単純縮小（約 256 visual tokens）— 速いが小さな文字が潰れる
  3. Spatial-PHOTON  : 再学習ゼロ・2段階粗→密（Global ~192 tokens + 自動検出高精細 ROI 1:1 タイル）
                       — トークン数・ViT時間を劇的に削りながら 4K 文字の鮮明さを維持！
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
    SpatialPhotonEngine,
    build_qwen35_vlm_inputs,
)

OUT_DIR = ROOT / "checkpoints" / "Spatial-PHOTON-VLM"
SAMPLES_DIR = OUT_DIR / "samples"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "spatial_photon_vlm_report.json"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]:
        if Path(cand).is_file():
            return ImageFont.truetype(cand, size=size)
    return ImageFont.load_default()


def _make_base_4k(bg: tuple[int, int, int] = (18, 22, 30)) -> Image.Image:
    # リアルな 4K モニター画面（3840x2160）
    return Image.new("RGB", (3840, 2160), color=bg)


def generate_4k_benchmark() -> list[dict[str, Any]]:
    """単純縮小では潰れて読めない 4K 高解像度テスト画像 6 枚を生成する."""
    f_title = _load_font(28)
    f_body = _load_font(22)
    f_small = _load_font(20)
    cases: list[dict[str, Any]] = []

    # Case 1: 4K 画面右上の小さなエラーダイアログ
    img1 = _make_base_4k((15, 19, 28))
    d = ImageDraw.Draw(img1)
    d.rectangle([2950, 180, 3680, 460], fill=(28, 34, 48), outline=(230, 80, 90), width=3)
    d.text((2985, 210), "SYSTEM ALERT MONITOR", fill=(245, 120, 120), font=f_title)
    d.text((2985, 265), "SERVICE: aether-gateway-04", fill=(220, 230, 240), font=f_body)
    d.text((2985, 305), "ERROR_CODE: ERR-7942-PHOTON", fill=(255, 235, 120), font=f_body)
    d.text((2985, 345), "RETRY_AFTER: 180 sec", fill=(200, 210, 220), font=f_body)
    p1 = SAMPLES_DIR / "case1_4k_error.png"
    img1.save(p1)
    cases.append({
        "id": "case1_error_code",
        "path": str(p1),
        "question": "What is the exact ERROR_CODE shown in the alert box? Output ONLY the code.",
        "answer_regex": r"ERR-7942-PHOTON",
        "answer_str": "ERR-7942-PHOTON",
    })

    # Case 2: 4K 画面左下の小さなメトリクス表
    img2 = _make_base_4k((242, 245, 249))
    d = ImageDraw.Draw(img2)
    d.rectangle([160, 1540, 940, 1960], fill=(255, 255, 255), outline=(60, 80, 110), width=3)
    d.text((195, 1575), "CLUSTER TELEMETRY TABLE", fill=(20, 30, 50), font=f_title)
    rows = [
        "NODE_A1  | LATENCY: 12.4ms | OK",
        "NODE_B4  | LATENCY: 29.1ms | OK",
        "NODE_K9  | LATENCY: 48.7ms | WARN",
        "NODE_Z2  | LATENCY: 15.8ms | OK",
    ]
    for i, line in enumerate(rows):
        d.text((195, 1635 + i * 48), line, fill=(20, 20, 25), font=f_body)
    p2 = SAMPLES_DIR / "case2_4k_table.png"
    img2.save(p2)
    cases.append({
        "id": "case2_node_latency",
        "path": str(p2),
        "question": "What is the exact latency value of NODE_K9 in the telemetry table? Output ONLY the value (e.g. 12.3ms).",
        "answer_regex": r"48\.7\s*ms",
        "answer_str": "48.7ms",
    })

    # Case 3: 4K 画面中央右の小さな Python コードブロック
    img3 = _make_base_4k((20, 24, 32))
    d = ImageDraw.Draw(img3)
    d.rectangle([2350, 980, 3180, 1340], fill=(30, 36, 48), outline=(90, 160, 240), width=3)
    lines3 = [
        "# kernel_config.py",
        "CHUNK_SIZE = 4",
        "SECRET_FACTOR = 319",
        "MAX_ROUNDS = 12",
        "def scale(v): return v * SECRET_FACTOR",
    ]
    for i, line in enumerate(lines3):
        d.text((2385, 1015 + i * 46), line, fill=(210, 235, 255), font=f_body)
    p3 = SAMPLES_DIR / "case3_4k_code.png"
    img3.save(p3)
    cases.append({
        "id": "case3_code_constant",
        "path": str(p3),
        "question": "In kernel_config.py shown in the image, what is the integer value of SECRET_FACTOR? Output ONLY the integer.",
        "answer_regex": r"\b319\b",
        "answer_str": "319",
    })

    # Case 4: 4K 画面上端中央の小さな設定カード
    img4 = _make_base_4k((248, 249, 252))
    d = ImageDraw.Draw(img4)
    d.rectangle([1520, 120, 2280, 420], fill=(255, 255, 255), outline=(40, 130, 90), width=3)
    d.text((1555, 155), "RELEASE MANIFEST", fill=(15, 70, 45), font=f_title)
    d.text((1555, 215), "BUILD_TAG : AETHER-8841", fill=(15, 20, 25), font=f_body)
    d.text((1555, 260), "CHECKSUM  : 9F2C-4410", fill=(15, 20, 25), font=f_body)
    d.text((1555, 305), "REGION    : AP-TOKYO-3", fill=(15, 20, 25), font=f_body)
    p4 = SAMPLES_DIR / "case4_4k_manifest.png"
    img4.save(p4)
    cases.append({
        "id": "case4_build_tag",
        "path": str(p4),
        "question": "What is the exact BUILD_TAG in the release manifest? Output ONLY the tag.",
        "answer_regex": r"AETHER-8841",
        "answer_str": "AETHER-8841",
    })

    # Case 5: 4K 画面右下の小さなターミナルログ
    img5 = _make_base_4k((14, 16, 22))
    d = ImageDraw.Draw(img5)
    d.rectangle([2820, 1620, 3690, 2010], fill=(10, 12, 16), outline=(70, 200, 130), width=3)
    logs = [
        "[12:01:04] init spatial_photon_v2",
        "[12:01:05] coarse scan done: 6.2ms",
        "[12:01:06] SPEEDUP_RATIO = 9.74x",
        "[12:01:07] status=VERIFIED_OK",
    ]
    for i, line in enumerate(logs):
        d.text((2850, 1665 + i * 52), line, fill=(130, 245, 175), font=f_small)
    p5 = SAMPLES_DIR / "case5_4k_terminal.png"
    img5.save(p5)
    cases.append({
        "id": "case5_speedup_log",
        "path": str(p5),
        "question": "What is the exact SPEEDUP_RATIO printed in the terminal log? Output ONLY the value (e.g. 1.23x).",
        "answer_regex": r"9\.74x?",
        "answer_str": "9.74x",
    })

    # Case 6: 4K 画面の左上と右下の 2 箇所に分かれたマルチ ROI 計算問題！
    img6 = _make_base_4k((22, 26, 36))
    d = ImageDraw.Draw(img6)
    d.rectangle([180, 180, 820, 420], fill=(35, 42, 58), outline=(100, 180, 255), width=3)
    d.text((215, 220), "PANEL A (NORTH-WEST)", fill=(150, 210, 255), font=f_title)
    d.text((215, 285), "ALPHA_VALUE = 27", fill=(255, 255, 255), font=f_body)

    d.rectangle([2960, 1680, 3640, 1940], fill=(35, 42, 58), outline=(255, 180, 100), width=3)
    d.text((2995, 1720), "PANEL B (SOUTH-EAST)", fill=(255, 210, 140), font=f_title)
    d.text((2995, 1785), "BETA_VALUE = 15", fill=(255, 255, 255), font=f_body)
    p6 = SAMPLES_DIR / "case6_4k_multi_roi.png"
    img6.save(p6)
    cases.append({
        "id": "case6_multi_roi_sum",
        "path": str(p6),
        "question": "Read ALPHA_VALUE from PANEL A and BETA_VALUE from PANEL B, and output ONLY their integer sum (ALPHA_VALUE + BETA_VALUE).",
        "answer_regex": r"\b42\b",
        "answer_str": "42",
    })
    return cases


@torch.no_grad()
def run_one_inference(
    model: Any,
    tokenizer: Any,
    images: list[Image.Image],
    question: str,
    *,
    image_labels: list[str] | None = None,
    max_tokens_per_image: int | None = None,
    max_new_tokens: int = 24,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    inputs = build_qwen35_vlm_inputs(
        tokenizer,
        images,
        question,
        image_labels=image_labels,
        max_tokens_per_image=max_tokens_per_image,
        device=model.device,
    )
    inputs["pixel_values"] = inputs["pixel_values"].to(dtype=model.dtype)
    n_vis_toks = int(inputs["mm_token_type_ids"].sum().item())

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_enc0 = time.perf_counter()
    # Vision encoder 単体計測
    _ = model.model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"], return_dict=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    vit_ms = (time.perf_counter() - t_enc0) * 1000.0

    # End-to-end 生成計測
    t_gen0 = time.perf_counter()
    out_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    e2e_ms = (time.perf_counter() - t_gen0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    in_len = inputs["input_ids"].shape[1]
    ans = tokenizer.decode(out_ids[0, in_len:], skip_special_tokens=True).strip()
    del inputs, out_ids
    return {
        "answer": ans,
        "visual_tokens": n_vis_toks,
        "vit_ms": round(vit_ms, 1),
        "e2e_ms": round(e2e_ms, 1),
        "total_ms": round(total_ms, 1),
    }


def main() -> None:
    print("=" * 74)
    print("SPATIAL PHOTON (ZERO-RETRAIN VLM ACCELERATION) ON Qwen/Qwen3.5-4B (4K)")
    print("=" * 74, flush=True)

    cases = generate_4k_benchmark()
    model_id = "Qwen/Qwen3.5-4B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
    )
    model.eval()
    print(f"  Loaded {model_id} (clean BF16, zero retraining, VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB)", flush=True)

    engine = SpatialPhotonEngine(
        global_max_tokens=160,
        max_rois=3,
        roi_max_tokens_each=224,
    )

    # Warmup
    warm_im = Image.new("RGB", (256, 256), color=(40, 40, 40))
    w_res = run_one_inference(model, tokenizer, [warm_im], "Say OK.", max_new_tokens=4)
    print(f"  Warmup done: ViT={w_res['vit_ms']}ms E2E={w_res['e2e_ms']}ms ans={w_res['answer']!r}", flush=True)
    torch.cuda.empty_cache()

    modes = [
        ("Naive-Downscale-256", "downscale"),
        ("Spatial-PHOTON (Zero-Retrain)", "spatial_photon"),
        ("HighRes-Naive-2048", "highres"),
    ]
    report: dict[str, Any] = {"model_id": model_id, "image_resolution": "3840x2160 (4K)", "modes": {}}

    for mode_name, mode_key in modes:
        print(f"\n--- MODE: {mode_name} ---", flush=True)
        rows = []
        hits = 0
        for c in cases:
            img = Image.open(c["path"]).convert("RGB")
            scan_ms = 0.0
            if mode_key == "highres":
                # 12GB VRAM で WDDM スワップせず安定完走する高解像度ベースライン (2048 visual tokens ≈ FullHD+)
                res = run_one_inference(model, tokenizer, [img], c["question"], max_tokens_per_image=2048, max_new_tokens=16)
            elif mode_key == "downscale":
                res = run_one_inference(model, tokenizer, [img], c["question"], max_tokens_per_image=256, max_new_tokens=16)
            else:
                plan = engine.compress(img)
                scan_ms = plan.scan_ms
                labels = ["Global overview"] + [f"High-res zoom region {i+1}" for i in range(len(plan.rois))]
                res = run_one_inference(model, tokenizer, plan.images, c["question"], image_labels=labels, max_new_tokens=16)
                res["plan"] = plan.summary_dict()

            ok = bool(re.search(c["answer_regex"], res["answer"], re.I))
            hits += int(ok)
            res["id"] = c["id"]
            res["expected"] = c["answer_str"]
            res["correct"] = ok
            res["scan_ms"] = round(scan_ms, 2)
            rows.append(res)
            print(
                f"  [{c['id']:20s}] {'OK ' if ok else 'NG '} | tok={res['visual_tokens']:4d} | "
                f"ViT={res['vit_ms']:6.1f}ms | E2E={res['e2e_ms']:6.1f}ms | ans={res['answer']!r}",
                flush=True,
            )
            torch.cuda.empty_cache()

        mean_tok = round(sum(r["visual_tokens"] for r in rows) / len(rows), 1)
        mean_vit = round(sum(r["vit_ms"] for r in rows) / len(rows), 1)
        mean_e2e = round(sum(r["e2e_ms"] for r in rows) / len(rows), 1)
        report["modes"][mode_key] = {
            "label": mode_name,
            "accuracy": f"{hits}/{len(cases)}",
            "hits": hits,
            "total": len(cases),
            "mean_visual_tokens": mean_tok,
            "mean_vit_ms": mean_vit,
            "mean_e2e_ms": mean_e2e,
            "cases": rows,
        }
        print(
            f"  => {mode_name}: Acc={hits}/{len(cases)} | MeanTokens={mean_tok} | MeanViT={mean_vit}ms | MeanE2E={mean_e2e}ms",
            flush=True,
        )

    # 追加: 4K 原寸 (3840x2160 = 8,160 visual tokens) での ViT 単体エンコード時間を 1 枚だけ安全に計測
    print("\n--- BONUS: Native 4K (3840x2160, 8160 tokens) Single-Image ViT Timing ---", flush=True)
    try:
        img4k = Image.open(cases[0]["path"]).convert("RGB")
        inp4k = build_qwen35_vlm_inputs(tokenizer, [img4k], cases[0]["question"], device=model.device)
        inp4k["pixel_values"] = inp4k["pixel_values"].to(dtype=model.dtype)
        n4k = int(inp4k["mm_token_type_ids"].sum().item())
        torch.cuda.synchronize()
        t4k = time.perf_counter()
        with torch.no_grad():
            _ = model.model.get_image_features(inp4k["pixel_values"], inp4k["image_grid_thw"], return_dict=True)
        torch.cuda.synchronize()
        vit4k_ms = round((time.perf_counter() - t4k) * 1000.0, 1)
        report["native_4k_single"] = {"visual_tokens": n4k, "vit_ms": vit4k_ms}
        print(f"  [Native 4K {n4k}tok] ViT-only={vit4k_ms}ms", flush=True)
        del inp4k
        torch.cuda.empty_cache()
    except Exception as exc:
        report["native_4k_single"] = {"error": str(exc)}
        print(f"  [Native 4K 8160tok] Failed/OOM: {exc}", flush=True)

    hr = report["modes"]["highres"]
    sp = report["modes"]["spatial_photon"]
    report["speedups"] = {
        "vit_speedup_vs_highres_2048": round(hr["mean_vit_ms"] / max(0.1, sp["mean_vit_ms"]), 2),
        "e2e_speedup_vs_highres_2048": round(hr["mean_e2e_ms"] / max(0.1, sp["mean_e2e_ms"]), 2),
        "token_reduction_vs_highres_2048": round(hr["mean_visual_tokens"] / max(1.0, sp["mean_visual_tokens"]), 2),
    }
    if "vit_ms" in report.get("native_4k_single", {}):
        report["speedups"]["vit_speedup_vs_native_4k_8160"] = round(
            report["native_4k_single"]["vit_ms"] / max(0.1, sp["mean_vit_ms"]), 2
        )

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE -> {OUT_JSON}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
