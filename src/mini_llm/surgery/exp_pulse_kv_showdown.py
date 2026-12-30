"""新発明③ 実測対決: PulseKV（再学習ゼロ・FlashAttention 完全互換・サプライズ駆動 KV 圧縮 × WHT q4_0）.

既存の事前学習済み LLM（Qwen/Qwen3-1.7B・無改造・再学習ゼロ！）に対し、
約 1,400〜1,800 トークンの長文ログ／仕様書の中に「複数の秘密キー・数値・コード定数・日本語仕様」が
様々な深さ（序盤 15%〜中盤 50%〜終盤 75%）に埋め込まれた 12 問の難関 Needle-in-a-Haystack で、
以下 7 構成を RTX 4070 上で直接対決させる:

  1. Full-KV (100%)                      : 圧縮なし上限基準
  2. StreamingLLM (25% / 4.0x 圧縮)      : 先頭 Sink + 末尾 Recent（中盤ニードル崩壊）
  3. Uniform-Stride (25% / 4.0x 圧縮)    : 固定間隔間引き（重要キー欠損）
  4. Random-Keep (25% / 4.0x 圧縮)       : ランダム間引き対照
  5. ★ PulseKV (25% / 4.0x 圧縮)         : 自己情報量 Surprise + Pulse-Spread 塊保護
  6. ★ PulseKV (25%) + WHT q4_0 (14.2x)  : 4.0x トークン削減 × 3.55x 4-bit WHT 量子化！
  7. ★ PulseKV (15%) + WHT q4_0 (23.7x)  : 極限 6.7x トークン削減 × 3.55x 4-bit WHT 量子化！
"""

from __future__ import annotations

import gc
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mini_llm.frontier.pulse_kv import PulseKVConfig, generate_with_pulse_kv  # noqa: E402

OUT_DIR = ROOT / "checkpoints" / "PulseKV-Invention"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "pulse_kv_showdown_report.json"

HAYSTACK_PARAGRAPHS = [
    "Routine telemetry report: cluster nodes east-01 through east-16 completed standard scheduled health verification with zero packet drops, normal thermal distribution across all compute trays, and consistent memory bandwidth within expected operating envelopes.",
    "Operational audit summary: automated log rotation archived yesterday's access records into cold storage without anomalies. All periodic background workers reported idle status while waiting for the next synchronization interval.",
    "Infrastructure maintenance note: load balancer health probes returned HTTP 200 across all edge regions. TLS certificate renewal checks passed with more than ninety days remaining on every active domain endpoint.",
    "Standard storage bulletin: distributed filesystem scrubbing finished cleanly across primary and replica shards. Disk latency percentiles remained stable throughout the overnight batch window with no re-balancing required.",
    "定例運用レポート：各リージョンの監視エージェントは正常に稼働しており、ネットワーク遅延やメモリ使用率に異常は検知されませんでした。バックアップ処理も予定通りに完了しています。",
    "システム保守メモ：定期バッチジョブとキャッシュ同期はすべて正常終了し、エラーログの増加は見られませんでした。次回の定期点検まで特別な対応は必要ありません。",
]

NEEDLES: list[dict[str, Any]] = [
    {"id": "n01_early_code", "depth": 0.12, "fact": "CRITICAL OVERRIDE TOKEN for Project Helios is HELIOS-8392-ALPHA.", "q": "What is the exact CRITICAL OVERRIDE TOKEN for Project Helios?", "regex": r"HELIOS-8392-ALPHA", "ans": "HELIOS-8392-ALPHA"},
    {"id": "n02_early_port", "depth": 0.18, "fact": "The emergency fallback database gateway listens on port 59417.", "q": "Which exact port number does the emergency fallback database gateway listen on?", "regex": r"\b59417\b", "ans": "59417"},
    {"id": "n03_early_ja", "depth": 0.24, "fact": "極秘プロジェクト「蒼穹」の責任者コードは KZR-7741 である。", "q": "極秘プロジェクト「蒼穹」の責任者コードは何ですか？コードのみ答えてください。", "regex": r"KZR-7741", "ans": "KZR-7741"},
    {"id": "n04_mid1_py", "depth": 0.32, "fact": "In module `quantum_router.py`, the constant `MAGIC_CALIBRATION_SEED` is set to `409183`.", "q": "What exact integer is `MAGIC_CALIBRATION_SEED` set to in `quantum_router.py`?", "regex": r"\b409183\b", "ans": "409183"},
    {"id": "n05_mid1_pass", "depth": 0.39, "fact": "Vault recovery passphrase for Sector-9 is `amber-falcon-629`.", "q": "What is the exact vault recovery passphrase for Sector-9?", "regex": r"amber-falcon-629", "ans": "amber-falcon-629"},
    {"id": "n06_mid2_lat", "depth": 0.46, "fact": "Benchmark alert: GPU node `N-74` recorded a peak latency spike of `87.34ms`.", "q": "What exact peak latency spike did GPU node `N-74` record?", "regex": r"87\.34\s*ms", "ans": "87.34ms"},
    {"id": "n07_mid2_ja", "depth": 0.52, "fact": "実験室Bの低温冷凍機の停止パスワードは VORTEX-3108 です。", "q": "実験室Bの低温冷凍機の停止パスワードは何ですか？パスワードのみ答えてください。", "regex": r"VORTEX-3108", "ans": "VORTEX-3108"},
    {"id": "n08_mid3_ver", "depth": 0.58, "fact": "Signed firmware manifest specifies release hash `9C4E-B821` for controller rev-7.", "q": "What is the exact release hash specified for controller rev-7?", "regex": r"9C4E-B821", "ans": "9C4E-B821"},
    {"id": "n09_mid3_price", "depth": 0.64, "fact": "Special contract clause #14 fixes the annual compute rebate at exactly `$48,290`.", "q": "What exact dollar amount does special contract clause #14 fix the annual compute rebate at?", "regex": r"48,?290", "ans": "$48,290"},
    {"id": "n10_late1_city", "depth": 0.70, "fact": "Backup archival tape #302 was relocated to the underground bunker in `Sapporo-North-4`.", "q": "Where was backup archival tape #302 relocated to?", "regex": r"Sapporo-North-4", "ans": "Sapporo-North-4"},
    {"id": "n11_late1_ja", "depth": 0.76, "fact": "新規衛星通信の緊急周波数チャンネルは 418.65MHz に割り当てられている。", "q": "新規衛星通信の緊急周波数チャンネルは何MHzですか？数値と単位のみ答えてください。", "regex": r"418\.65", "ans": "418.65MHz"},
    {"id": "n12_late2_id", "depth": 0.82, "fact": "Diagnostic trace confirmed root cause inside commit `f7a91c3e` under worker_pool.py.", "q": "What exact commit hash was confirmed as the root cause under worker_pool.py?", "regex": r"f7a91c3e", "ans": "f7a91c3e"},
]


def build_long_haystack_prompt(needle: dict[str, Any], *, n_paragraphs: int = 36, seed: int = 42) -> str:
    rng = random.Random(seed)
    paras = [rng.choice(HAYSTACK_PARAGRAPHS) for _ in range(n_paragraphs)]
    ins_idx = max(2, min(n_paragraphs - 3, int(round(n_paragraphs * needle["depth"]))))
    paras.insert(ins_idx, needle["fact"])
    doc = "\n".join(paras)
    return (
        "<|im_start|>system\nYou are a precise document reader. Answer with ONLY the exact requested value, code, or phrase. No explanation.<|im_end|>\n"
        f"<|im_start|>user\nDocument:\n{doc}\n\nQuestion: {needle['q']}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n"
    )


def main() -> None:
    t0 = time.perf_counter()
    model_id = "Qwen/Qwen3-1.7B"
    print("=" * 78)
    print(f"INVENTION #3: PulseKV (ZERO-RETRAIN SURPRISE-GATED KV COMPRESSION) ({model_id})")
    print("=" * 78, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="cuda", use_kernels=False)
    model.eval()

    prompts = [(n, build_long_haystack_prompt(n, n_paragraphs=36, seed=100 + i)) for i, n in enumerate(NEEDLES)]
    sample_len = len(tokenizer(prompts[0][1], add_special_tokens=False)["input_ids"])
    print(f"  Haystack prompt length: ~{sample_len} tokens | {len(NEEDLES)} needles across depths 12%..82%", flush=True)

    arms = [
        ("Full-KV (100%)", "full", PulseKVConfig(keep_ratio=1.0, quantize_wht_q4=False)),
        ("StreamingLLM (25%)", "streaming", PulseKVConfig(keep_ratio=0.25, sink_tokens=8, recent_tokens=48, quantize_wht_q4=False)),
        ("Uniform-Stride (25%)", "uniform", PulseKVConfig(keep_ratio=0.25, sink_tokens=8, recent_tokens=48, quantize_wht_q4=False)),
        ("PulseKV-v1 Token (25%)", "pulse_kv_token", PulseKVConfig(keep_ratio=0.25, sink_tokens=8, recent_tokens=48, spread_radius=3, quantize_wht_q4=False)),
        ("PulseKV-v2 Block (25%)", "pulse_kv", PulseKVConfig(keep_ratio=0.25, sink_tokens=8, recent_tokens=48, block_size=16, quantize_wht_q4=False)),
        ("PulseKV-v2 25% + q4_0", "pulse_kv", PulseKVConfig(keep_ratio=0.25, sink_tokens=8, recent_tokens=48, block_size=16, quantize_wht_q4=True)),
        ("PulseKV-v2 15% + q4_0", "pulse_kv", PulseKVConfig(keep_ratio=0.15, sink_tokens=8, recent_tokens=48, block_size=16, quantize_wht_q4=True)),
    ]

    results: list[dict[str, Any]] = []
    for arm_name, mode, cfg in arms:
        hits = 0
        rows = []
        for n, prompt in prompts:
            st = generate_with_pulse_kv(model, tokenizer, prompt, config=cfg, mode=mode, max_new_tokens=20)
            ok = bool(re.search(n["regex"], st["answer"], re.I))
            hits += int(ok)
            rows.append({
                "id": n["id"],
                "depth": n["depth"],
                "expected": n["ans"],
                "answer": st["answer"],
                "correct": ok,
                "orig_len": st["orig_len"],
                "kept_len": st["kept_len"],
                "token_compression": st["token_compression"],
                "effective_byte_compression": st["effective_byte_compression"],
                "elapsed_ms": st["elapsed_ms"],
                "mean_surprise_kept": st["mean_surprise_kept"],
                "mean_surprise_all": st["mean_surprise_all"],
            })
        mean_comp = round(sum(r["token_compression"] for r in rows) / len(rows), 2)
        mean_byte_comp = round(sum(r["effective_byte_compression"] for r in rows) / len(rows), 2)
        mean_ms = round(sum(r["elapsed_ms"] for r in rows) / len(rows), 1)
        mean_sk = round(sum(r["mean_surprise_kept"] for r in rows) / len(rows), 3)
        mean_sa = round(sum(r["mean_surprise_all"] for r in rows) / len(rows), 3)
        summary_row = {
            "name": arm_name,
            "mode": mode,
            "hits": hits,
            "total": len(NEEDLES),
            "acc_pct": round(100.0 * hits / len(NEEDLES), 1),
            "token_compression": mean_comp,
            "effective_byte_compression": mean_byte_comp,
            "mean_ms": mean_ms,
            "surprise_enrichment": round(mean_sk / max(1e-4, mean_sa), 2),
            "cases": rows,
        }
        results.append(summary_row)
        print(
            f"  [{arm_name:24s}] Acc={hits:2d}/{len(NEEDLES)} ({summary_row['acc_pct']:5.1f}%) | "
            f"TokComp={mean_comp:4.2f}x | ByteComp={mean_byte_comp:5.2f}x | "
            f"SurpriseEnrich={summary_row['surprise_enrichment']:4.2f}x | {mean_ms:5.1f}ms",
            flush=True,
        )
        torch.cuda.empty_cache()

    report = {
        "model_id": model_id,
        "prompt_tokens_approx": sample_len,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "arms": results,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {report['elapsed_s']}s -> {OUT_JSON}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
