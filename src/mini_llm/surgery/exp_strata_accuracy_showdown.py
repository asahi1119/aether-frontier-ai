"""Strata Accuracy vs Speed Showdown on HARD_BENCHMARK (12 Hard Python Problems, Unit-Test Verified)

同一モデル (Qwen3.6-35B-A3B-UD-IQ3_S.gguf)・同一 PC (RTX 4070 12GB + 32GB RAM)・同一12難問で
3 アームを厳密比較する:
  1. Strata (ADAPT_FETCH=1, 既定高速モード)
  2. Strata (ADAPT_FETCH=0, 厳密再現モード)
  3. llama.cpp (既存 AetherGGUFBackend 基準)

計測項目:
  - 12 難問の自動単体テスト正答数 (PASS / 12) とカテゴリ別内訳
  - 純生成速度 (predicted tok/s) & 壁時計スループット (wall tok/s) & 合計所要時間
  - 出力一致度（ADAPT_FETCH=1 vs 0、および Strata vs llama.cpp）
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from mini_llm.frontier.benchmark import HARD_BENCHMARK
from mini_llm.frontier.sandbox import extract_python_blocks, run_python_sandbox
from mini_llm.frontier.server import instantiate_model_by_id
from mini_llm.frontier.strata_backend import StrataBackend, detect_local_strata

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "checkpoints" / "Strata-Accuracy-Showdown"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "strata_accuracy_report.json"

MODEL_DIR = ROOT / "checkpoints" / "Qwen3.6-35B-A3B" / "gguf"
SYS_PROMPT = (
    "あなたは熟練したアルゴリズムエンジニアです。"
    "与えられた仕様とエッジケースをすべて満たす Python 3 の実装を、"
    "1つの ```python ... ``` コードブロックで正確かつ簡潔に出力してください。説明は不要です。"
)


def _strata_cmd() -> str:
    cand = Path(os.environ.get("LOCALAPPDATA", "")) / "Strata" / "terminal" / "current" / "bin" / "strata.cmd"
    return str(cand) if cand.is_file() else "strata"


def _launch_strata(adapt_fetch: int) -> None:
    cmd = [
        _strata_cmd(),
        "launch",
        "--model-path",
        str(MODEL_DIR),
        "--custom-label",
        "Qwen3.6-35B-A3B",
        "--context",
        "32k",
        "--vision",
        "off",
        "--tune",
        "skip",
        "--access",
        "local",
        "--port",
        "8080",
        "--set",
        f"STRATA_ADAPT_FETCH={adapt_fetch}",
        "--restart",
        "--yes",
        "--no-tui",
    ]
    print(f"\n[Launcher] Starting Strata (STRATA_ADAPT_FETCH={adapt_fetch})...")
    res = subprocess.run(cmd, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"Strata launch failed with code {res.returncode}")


def _stop_strata() -> None:
    subprocess.run([_strata_cmd(), "launch", "--stop"], text=True, encoding="utf-8", errors="replace")
    time.sleep(2.0)


def _eval_strata_arm(arm_name: str, adapt_fetch: int) -> dict[str, Any]:
    _launch_strata(adapt_fetch)
    try:
        det = detect_local_strata(timeout_s=3.0)
        if not det["online"]:
            raise RuntimeError("Strata did not come online on port 8080")
        url = det["base_url"]
        model = det["models"][0] if det["models"] else "auto"

        # Warmup
        req_w = urllib.request.Request(
            f"{url}/chat/completions",
            data=json.dumps({
                "model": model,
                "messages": [{"role": "user", "content": "Reply OK."}],
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": False,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer strata-local"},
            method="POST",
        )
        with urllib.request.urlopen(req_w, timeout=60) as resp:
            _ = resp.read()

        details: list[dict[str, Any]] = []
        passed = 0
        tot_toks = 0
        tot_wall = 0.0
        pred_tps_list: list[float] = []

        print(f"\n=== ARM: {arm_name} (12 Hard Problems) ===")
        for idx, prob in enumerate(HARD_BENCHMARK, 1):
            body = {
                "model": model,
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": prob.prompt},
                ],
                "max_tokens": 1024,
                "temperature": 0.0,
                "seed": 42,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            req = urllib.request.Request(
                f"{url}/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer strata-local"},
                method="POST",
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=180) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - t0

            text = (raw["choices"][0]["message"].get("content") or "").strip()
            comp_toks = int(raw.get("usage", {}).get("completion_tokens", 0))
            timings = raw.get("timings") or {}
            pred_tps = float(timings.get("predicted_per_second", 0.0))

            blocks = extract_python_blocks(text)
            code = blocks[-1] if blocks else text
            sbx = run_python_sandbox(code + "\n\n" + prob.test, timeout_s=8.0)
            ok = bool(sbx.passed)
            passed += int(ok)
            tot_toks += comp_toks
            tot_wall += dt
            if pred_tps > 0:
                pred_tps_list.append(pred_tps)

            details.append(
                {
                    "id": prob.id,
                    "category": prob.category,
                    "passed": ok,
                    "tokens": comp_toks,
                    "wall_s": round(dt, 2),
                    "wall_tps": round(comp_toks / max(0.01, dt), 1),
                    "pred_tps": round(pred_tps, 1),
                    "code": code,
                    "error": "" if ok else (sbx.stderr or sbx.stdout)[:240],
                }
            )
            print(
                f"  [{idx:2d}/12] {prob.id:22s} | {'PASS' if ok else 'FAIL'} | "
                f"{comp_toks:3d}t | {dt:5.2f}s | pred={pred_tps:5.1f} tok/s"
            )

        summary = {
            "arm": arm_name,
            "passed": passed,
            "total": len(HARD_BENCHMARK),
            "accuracy_pct": round(100.0 * passed / len(HARD_BENCHMARK), 1),
            "total_tokens": tot_toks,
            "total_wall_s": round(tot_wall, 2),
            "avg_wall_tps": round(tot_toks / max(0.01, tot_wall), 1),
            "avg_pred_tps": round(sum(pred_tps_list) / max(1, len(pred_tps_list)), 1),
            "details": details,
        }
        print(
            f"  >>> {arm_name}: {passed}/12 ({summary['accuracy_pct']}%) | "
            f"total={summary['total_wall_s']}s | wall={summary['avg_wall_tps']} tok/s | pred={summary['avg_pred_tps']} tok/s"
        )
        return summary
    finally:
        _stop_strata()


def _eval_llamacpp_arm() -> dict[str, Any]:
    backend, label = instantiate_model_by_id("qwen36-35b-a3b", ROOT)
    print(f"\n=== ARM: llama.cpp ({label}) (12 Hard Problems) ===")
    try:
        _ = backend.generate([{"role": "user", "content": "Reply OK."}], max_tokens=8, temperature=0.0, enable_thinking=False)
        details: list[dict[str, Any]] = []
        passed = 0
        tot_toks = 0
        tot_wall = 0.0
        pred_tps_list: list[float] = []

        for idx, prob in enumerate(HARD_BENCHMARK, 1):
            res = backend.generate(
                [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": prob.prompt},
                ],
                max_tokens=1024,
                temperature=0.0,
                seed=42,
                enable_thinking=False,
            )
            raw = res.raw or {}
            comp_toks = int(raw.get("usage", {}).get("completion_tokens", res.tokens))
            timings = raw.get("timings") or {}
            pred_tps = float(timings.get("predicted_per_second", 0.0))

            blocks = extract_python_blocks(res.text)
            code = blocks[-1] if blocks else res.text
            sbx = run_python_sandbox(code + "\n\n" + prob.test, timeout_s=8.0)
            ok = bool(sbx.passed)
            passed += int(ok)
            tot_toks += comp_toks
            tot_wall += res.elapsed_s
            if pred_tps > 0:
                pred_tps_list.append(pred_tps)

            details.append(
                {
                    "id": prob.id,
                    "category": prob.category,
                    "passed": ok,
                    "tokens": comp_toks,
                    "wall_s": round(res.elapsed_s, 2),
                    "wall_tps": round(comp_toks / max(0.01, res.elapsed_s), 1),
                    "pred_tps": round(pred_tps, 1),
                    "code": code,
                    "error": "" if ok else (sbx.stderr or sbx.stdout)[:240],
                }
            )
            print(
                f"  [{idx:2d}/12] {prob.id:22s} | {'PASS' if ok else 'FAIL'} | "
                f"{comp_toks:3d}t | {res.elapsed_s:5.2f}s | pred={pred_tps:5.1f} tok/s"
            )

        summary = {
            "arm": "llama.cpp",
            "passed": passed,
            "total": len(HARD_BENCHMARK),
            "accuracy_pct": round(100.0 * passed / len(HARD_BENCHMARK), 1),
            "total_tokens": tot_toks,
            "total_wall_s": round(tot_wall, 2),
            "avg_wall_tps": round(tot_toks / max(0.01, tot_wall), 1),
            "avg_pred_tps": round(sum(pred_tps_list) / max(1, len(pred_tps_list)), 1),
            "details": details,
        }
        print(
            f"  >>> llama.cpp: {passed}/12 ({summary['accuracy_pct']}%) | "
            f"total={summary['total_wall_s']}s | wall={summary['avg_wall_tps']} tok/s | pred={summary['avg_pred_tps']} tok/s"
        )
        return summary
    finally:
        backend.close()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    t0 = time.perf_counter()

    arm_s1 = _eval_strata_arm("Strata (ADAPT_FETCH=1)", adapt_fetch=1)
    arm_s0 = _eval_strata_arm("Strata (ADAPT_FETCH=0)", adapt_fetch=0)
    arm_lc = _eval_llamacpp_arm()

    # Exact code match counts across arms
    exact_s1_s0 = sum(1 for a, b in zip(arm_s1["details"], arm_s0["details"]) if a["code"].strip() == b["code"].strip())
    exact_s0_lc = sum(1 for a, b in zip(arm_s0["details"], arm_lc["details"]) if a["code"].strip() == b["code"].strip())
    pass_agree_s1_lc = sum(1 for a, b in zip(arm_s1["details"], arm_lc["details"]) if a["passed"] == b["passed"])

    report = {
        "model": "Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "arms": {
            "strata_adapt_on": {k: v for k, v in arm_s1.items() if k != "details"},
            "strata_adapt_off": {k: v for k, v in arm_s0.items() if k != "details"},
            "llama_cpp": {k: v for k, v in arm_lc.items() if k != "details"},
        },
        "agreement": {
            "exact_code_strata_on_vs_off": f"{exact_s1_s0}/12",
            "exact_code_strata_off_vs_llamacpp": f"{exact_s0_lc}/12",
            "pass_fail_agreement_strata_on_vs_llamacpp": f"{pass_agree_s1_lc}/12",
        },
        "details": {
            "strata_adapt_on": arm_s1["details"],
            "strata_adapt_off": arm_s0["details"],
            "llama_cpp": arm_lc["details"],
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 76)
    print(f"SHOWDOWN COMPLETE in {report['elapsed_s']}s -> {OUT_JSON}")
    print(json.dumps(report["arms"], indent=2, ensure_ascii=False))
    print(json.dumps(report["agreement"], indent=2, ensure_ascii=False))
    print("=" * 76)


if __name__ == "__main__":
    main()
