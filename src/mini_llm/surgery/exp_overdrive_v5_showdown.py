"""Overdrive v5.2 厳密ブラインド実機検証: HARD_BENCHMARK 12問 初稿(単発) vs Overdrive修復 同一条件対決.

旧版で固定値だった単発ベースラインを廃止し、12難問すべてについて同一実行内で
  - 初稿 (draft_code: 単発 1 回生成) の公式外部テスト合否
  - Overdrive 最終コード (code) の公式外部テスト合否
  - 純増正解数 (draft=FAIL -> final=PASS) / 改悪数 (draft=PASS -> final=FAIL)
  - 自己判定 verdict 内訳 (PASS / INCONCLUSIVE / FAIL / NO_TESTS)
  - 偽合格率 (verdict==PASS なのに外部テスト不合格) / 偽陰性率 (verdict!=PASS なのに外部テスト合格)
を完全ブラインド（外部テスト一切非開示・クリーン睡眠ワークスペース）で厳密計測する。
"""

from __future__ import annotations

import json
import os
import shutil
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
OUT_JSON = OUT_DIR / "overdrive_v52_report.json"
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

    if use_llamacpp:
        backend, lbl = instantiate_model_by_id("qwen36-35b-a3b", ROOT)
        model_desc = f"{lbl} [llama.cpp]"
        print(f"[Overdrive v5.2] Using llama.cpp backend: {lbl}")
    elif not no_launch:
        cmd = [
            _strata_cmd(),
            "launch",
            "--model-path",
            str(MODEL_DIR),
            "--custom-label",
            "Qwen3.6-35B-A3B",
            "--context",
            "16k",
            "--kv",
            "q4_0",
            "--vram-reserve-mib",
            "1024",
            "--vision",
            "off",
            "--tune",
            "skip",
            "--access",
            "local",
            "--port",
            "8080",
            "--restart",
            "--yes",
            "--no-tui",
        ]
        print("[Overdrive v5.2] Launching Strata 35B (16k q4_0 vision-off)...")
        rc = subprocess.run(cmd, text=True, encoding="utf-8", errors="replace", timeout=180).returncode
        if rc != 0:
            raise RuntimeError(f"Strata launch failed ({rc})")

    try:
        if backend is None:
            det = detect_local_strata(timeout_s=3.0)
            assert det["online"], "Strata offline"
            model_name = det["models"][0] if det["models"] else "auto"
            backend = StrataBackend(base_url=det["base_url"], model=model_name, use_stream=False)
        _ = backend.generate([{"role": "user", "content": "OK"}], max_tokens=8, temperature=0.0, enable_thinking=False)

        # クリーンな専用睡眠ワークスペース（過去ベンチ結果のリークゼロで厳密ブラインド計測）
        sleep_ws = OUT_DIR / "sleep_workspace_v52"
        if sleep_ws.exists():
            shutil.rmtree(sleep_ws, ignore_errors=True)
        sleep_ws.mkdir(parents=True, exist_ok=True)

        solver = StrataOverdriveSolver(
            backend,
            max_repairs=2,
            max_tokens=1024,
            enable_thinking_on_repair=True,
            adaptive_repair_thinking=True,
            sleep_workspace=sleep_ws,
        )

        print(f"\n=== OVERDRIVE v5.2 RIGOROUS BLIND SHOWDOWN ({model_desc}, 12 HARD PROBLEMS) ===")
        draft_passed = 0
        final_passed = 0
        net_gains = 0
        regressions = 0
        verdict_counts = {"PASS": 0, "INCONCLUSIVE": 0, "FAIL": 0, "NO_TESTS": 0}
        self_pass_total = 0
        false_positives = 0
        self_nonpass_total = 0
        false_negatives = 0
        total_quarantined = 0
        total_repairs = 0
        details: list[dict[str, Any]] = []

        for idx, prob in enumerate(HARD_BENCHMARK, 1):
            # 厳密ブラインド: external_test は一切見せず、モデル自身のテスト合成＋自己修復のみで解決
            od = solver.solve(prob.prompt, problem_id=prob.id, use_external_as_oracle=False)

            # 同一実行の初稿 (単発) と最終コードの両方を公式外部テストで厳密採点
            sbx_draft = run_python_sandbox(od.draft_code + "\n\n" + prob.test, timeout_s=8.0)
            sbx_final = run_python_sandbox(od.code + "\n\n" + prob.test, timeout_s=8.0)
            d_ok = bool(sbx_draft.passed)
            f_ok = bool(sbx_final.passed)

            draft_passed += int(d_ok)
            final_passed += int(f_ok)
            if (not d_ok) and f_ok:
                net_gains += 1
            elif d_ok and (not f_ok):
                regressions += 1

            v = od.verdict if od.verdict in verdict_counts else "FAIL"
            verdict_counts[v] += 1
            if od.verdict == "PASS":
                self_pass_total += 1
                if not f_ok:
                    false_positives += 1
            else:
                self_nonpass_total += 1
                if f_ok:
                    false_negatives += 1

            total_quarantined += od.quarantined_count
            total_repairs += od.repairs_used

            details.append(
                {
                    "id": prob.id,
                    "category": prob.category,
                    "draft_official_passed": d_ok,
                    "final_official_passed": f_ok,
                    "verdict": od.verdict,
                    "self_tests_passed": od.self_tests_passed,
                    "quarantined_count": od.quarantined_count,
                    "repairs_used": od.repairs_used,
                    "elapsed_s": od.total_elapsed_s,
                    "recorded_to_sleep": od.recorded_to_sleep,
                    "error": "" if f_ok else (sbx_final.stderr or sbx_final.stdout)[:240],
                }
            )
            tag = "GAIN!" if (not d_ok and f_ok) else ("REGR!" if (d_ok and not f_ok) else "     ")
            print(
                f"  [{idx:2d}/12] {prob.id:22s} | draft={'PASS' if d_ok else 'FAIL'} -> final={'PASS' if f_ok else 'FAIL'} {tag} | "
                f"verdict={od.verdict:12s} | rep={od.repairs_used} q={od.quarantined_count} | "
                f"sleep={str(od.recorded_to_sleep):5s} | {od.total_elapsed_s:5.1f}s"
            )

        # 睡眠自己進化サイクル（厳密 PASS のみ登録された教訓を非回帰検証→L3 統合）
        sleep_eng = SleepEvolutionEngine(sleep_ws)
        sleep_res = sleep_eng.run_sleep_cycle(mode="fast_session", label="overdrive_v52_sleep")
        print(f"\n[SleepEvolution] result = {json.dumps(sleep_res, ensure_ascii=False)}")

        fpr = round(100.0 * false_positives / max(1, self_pass_total), 1)
        fnr = round(100.0 * false_negatives / max(1, self_nonpass_total), 1)
        n_tot = len(HARD_BENCHMARK)
        report = {
            "version": "v5.2-rigorous",
            "model": model_desc,
            "draft_single_shot": {
                "passed": draft_passed,
                "total": n_tot,
                "accuracy_pct": round(100.0 * draft_passed / n_tot, 1),
            },
            "overdrive_blind": {
                "passed": final_passed,
                "total": n_tot,
                "accuracy_pct": round(100.0 * final_passed / n_tot, 1),
                "net_gains": net_gains,
                "regressions": regressions,
                "avg_repairs": round(total_repairs / n_tot, 2),
                "total_quarantined": total_quarantined,
            },
            "self_eval_calibration": {
                "verdict_counts": verdict_counts,
                "false_positive_count": false_positives,
                "self_pass_count": self_pass_total,
                "false_positive_rate_pct": fpr,
                "false_negative_count": false_negatives,
                "self_nonpass_count": self_nonpass_total,
                "false_negative_rate_pct": fnr,
            },
            "sleep_evolution": sleep_res,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "details": details,
        }
        OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("=" * 84)
        print(
            f"OVERDRIVE v5.2 RESULT: Draft {draft_passed}/12 ({report['draft_single_shot']['accuracy_pct']}%) "
            f"-> Overdrive {final_passed}/12 ({report['overdrive_blind']['accuracy_pct']}%) "
            f"[+{net_gains} gain / -{regressions} regr] | FPR={fpr}% ({false_positives}/{self_pass_total}) | "
            f"FNR={fnr}% ({false_negatives}/{self_nonpass_total}) | {report['elapsed_s']}s"
        )
        print(f"Saved -> {OUT_JSON}")
        print("=" * 84)
    finally:
        if use_llamacpp and backend is not None:
            backend.close()
        elif not no_launch and not use_llamacpp:
            subprocess.run([_strata_cmd(), "launch", "--stop"], text=True, encoding="utf-8", errors="replace")


if __name__ == "__main__":
    main()

