"""魔改造①＋③ 実機検証: Strata 35B × Overdrive 自己修復 (HARD_BENCHMARK 12問) → SleepEvolution L3 自動焼き込み.

単発 1 回生成で 8/12 (66.7%) だった `Qwen3.6-35B-A3B` on Strata 0.1.97 に対し、
外部テストを一切見ない「完全ブラインド敵対的テスト合成＋Traceback 自己修復」(`StrataOverdriveSolver`) を適用。
その後、外部公式テストで厳密採点し、修復によって突破した教訓を `SleepEvolutionEngine` で
ゼロ忘却 L3 (`S²-AdaptiveOrthoSlot`) へ自動焼き込みする E2E パイプラインを RTX 4070 実機で実証する。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from mini_llm.frontier.benchmark import HARD_BENCHMARK
from mini_llm.frontier.overdrive import StrataOverdriveSolver
from mini_llm.frontier.sandbox import run_python_sandbox
from mini_llm.frontier.server import instantiate_model_by_id
from mini_llm.frontier.sleep_evolution import SleepEvolutionEngine
from mini_llm.frontier.strata_backend import StrataBackend, detect_local_strata

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "checkpoints" / "Overdrive-v5-Showdown"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "overdrive_v5_report.json"
MODEL_DIR = ROOT / "checkpoints" / "Qwen3.6-35B-A3B" / "gguf"


def _strata_cmd() -> str:
    cand = Path(os.environ.get("LOCALAPPDATA", "")) / "Strata" / "terminal" / "current" / "bin" / "strata.cmd"
    return str(cand) if cand.is_file() else "strata"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    no_launch = "--no-launch" in sys.argv
    use_llamacpp = "--llamacpp" in sys.argv
    t0 = time.perf_counter()

    backend = None
    model_desc = "Qwen3.6-35B-A3B-UD-IQ3_S (Strata 0.1.97)"
    baseline_passed = 8

    if use_llamacpp:
        backend, lbl = instantiate_model_by_id("qwen36-35b-a3b", ROOT)
        model_desc = f"{lbl} [llama.cpp]"
        baseline_passed = 7
        print(f"[Overdrive v5] Using llama.cpp backend: {lbl}")
    elif not no_launch:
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
            "STRATA_ADAPT_FETCH=1",
            "--restart",
            "--yes",
            "--no-tui",
        ]
        print("[Overdrive v5] Launching Strata 35B (32k ctx)...")
        rc = subprocess.run(cmd, text=True, encoding="utf-8", errors="replace", timeout=180).returncode
        if rc != 0:
            raise RuntimeError(f"Strata launch failed ({rc})")

    try:
        if backend is None:
            det = detect_local_strata(timeout_s=3.0)
            assert det["online"], "Strata offline"
            model_name = det["models"][0] if det["models"] else "auto"
            backend = StrataBackend(base_url=det["base_url"], model=model_name, use_stream=False)
        _ = backend.generate([{"role": "user", "content": "OK"}], max_tokens=8, temperature=0.0)

        # 専用テスト用睡眠ワークスペース（本番 data/app を汚さず E2E 実証）
        sleep_ws = OUT_DIR / "sleep_workspace"
        solver = StrataOverdriveSolver(
            backend,
            max_repairs=2,
            max_tokens=1024,
            enable_thinking_on_repair=False,
            sleep_workspace=sleep_ws,
        )

        print(f"\n=== 35B MoE x OVERDRIVE BLIND SELF-REPAIR ({model_desc}, 12 HARD PROBLEMS) ===")
        passed = 0
        repaired_wins = 0
        details: list[dict[str, Any]] = []

        for idx, prob in enumerate(HARD_BENCHMARK, 1):
            # 厳密ブラインド: external_test は一切見せず、モデル自身の敵対的テストのみで自己修復！
            od = solver.solve(prob.prompt, problem_id=prob.id, use_external_as_oracle=False)
            # 公式の外部テストで厳密採点
            sbx = run_python_sandbox(od.code + "\n\n" + prob.test, timeout_s=8.0)
            ok = bool(sbx.passed)
            passed += int(ok)
            if ok and od.repairs_used > 0:
                repaired_wins += 1

            details.append(
                {
                    "id": prob.id,
                    "category": prob.category,
                    "official_passed": ok,
                    "self_tests_passed": od.self_tests_passed,
                    "repairs_used": od.repairs_used,
                    "elapsed_s": od.total_elapsed_s,
                    "recorded_to_sleep": od.recorded_to_sleep,
                    "error": "" if ok else (sbx.stderr or sbx.stdout)[:240],
                }
            )
            print(
                f"  [{idx:2d}/12] {prob.id:22s} | {'PASS' if ok else 'FAIL'} | "
                f"repairs={od.repairs_used} | self_ok={str(od.self_tests_passed):5s} | "
                f"sleep={str(od.recorded_to_sleep):5s} | {od.total_elapsed_s:5.1f}s"
            )

        # 睡眠自己進化サイクルを実走（修復で学んだ教訓を L3 S²-AdaptiveOrthoSlot へ自動焼き込み）
        sleep_eng = SleepEvolutionEngine(sleep_ws)
        sleep_res = sleep_eng.run_sleep_cycle(mode="fast_session", label="overdrive_v5_sleep")
        print(f"\n[SleepEvolution] result = {json.dumps(sleep_res, ensure_ascii=False)}")

        report = {
            "model": model_desc,
            "baseline_single_shot": {
                "passed": baseline_passed,
                "total": 12,
                "accuracy_pct": round(100.0 * baseline_passed / 12, 1),
            },
            "overdrive_blind": {
                "passed": passed,
                "total": len(HARD_BENCHMARK),
                "accuracy_pct": round(100.0 * passed / len(HARD_BENCHMARK), 1),
                "repaired_wins": repaired_wins,
            },
            "sleep_evolution": sleep_res,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "details": details,
        }
        OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("=" * 78)
        print(
            f"OVERDRIVE V5 RESULT: Single-Shot {baseline_passed}/12 -> Overdrive Blind {passed}/12 "
            f"({report['overdrive_blind']['accuracy_pct']}%, {passed - baseline_passed:+d} problems!) | Saved -> {OUT_JSON}"
        )
        print("=" * 78)
    finally:
        if use_llamacpp and backend is not None:
            backend.close()
        elif not no_launch and not use_llamacpp:
            subprocess.run([_strata_cmd(), "launch", "--stop"], text=True, encoding="utf-8", errors="replace")


if __name__ == "__main__":
    main()
