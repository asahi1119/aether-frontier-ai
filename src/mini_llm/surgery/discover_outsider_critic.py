"""Discovery Lab — Experiment B: David-vs-Goliath Cross-Family Outsider Critic (8B Outsider vs 35B Self-Critique).

仮説（Correlated Blindspot Hypothesis）:
  35B 巨大モデル（Qwen3.6-35B-A3B）に「自分で実装し、自分でテストを書く」自己検証をさせると、
  実装時に見落としたエッジケースはテスト側でも同じバイアスで見落とされる（自己テストの盲点）。
  では、全く異なる学習系統の **4.4分の1サイズの異系統モデル（LLM-jp-4.2-8B-thinking, NII）** に
  「35B のコードを見せない完全ブラインド条件」で敵対的仕様テストを書かせて 35B のコードを叩くと、
  **8B の異邦人が 35B 巨人の見落としバグを暴き、35B の自己検証より高い正答率を引き出せるか？**

厳密な A/B 対照実験（Opus-16 の難関 5 問: lichao_cht, regex_nfa, cron_next, sql_where, unified_patch）:
  - Baseline : Qwen3.6-35B-A3B 単発（sandbox.py dedent 修正後）
  - Arm A    : Same-Family Self-Critique（35B 自身がブラインドテスト作成 → 35B が最大2回修復）
  - Arm B    : Cross-Family Outsider Critic（8B LLM-jp-4.2 がブラインド敵対テスト作成 → 35B が最大2回修復）
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from mini_llm.frontier.backends import AetherGGUFBackend
from mini_llm.frontier.council import CODE_SOLVER_SYS
from mini_llm.frontier.sandbox import extract_python_blocks, run_python_sandbox
from mini_llm.frontier.verifiers import DifferentialFuzzOracle, strip_think_blocks
from mini_llm.surgery.bench_opus_tier import OPUS_HARD_TASKS, grade_opus_task

TARGET_IDS = [
    "opus_algo_lichao_cht",
    "opus_algo_regex_nfa",
    "opus_swe_cron_next",
    "opus_swe_sql_where",
    "opus_swe_unified_patch",
]

MODEL_35B = Path("checkpoints/Qwen3.6-35B-A3B/gguf/Qwen3.6-35B-A3B-UD-IQ3_S.gguf")
MODEL_8B = Path("checkpoints/LLM-jp-4.2-8B-thinking/gguf/llm-jp-4.2-8b-thinking-Q4_K_M.gguf")
OUT_JSON = Path("checkpoints/discovery_outsider_critic.json")


def _gen_code(backend: AetherGGUFBackend, messages: list[dict[str, str]], use_think: bool, seed: int) -> str:
    r = backend.generate(
        messages=messages,
        max_tokens=4096 if use_think else 3072,
        temperature=0.0,
        seed=seed,
        enable_thinking=use_think,
    )
    clean = strip_think_blocks(r.text)
    blks = extract_python_blocks(clean) or extract_python_blocks(r.text)
    if not blks and use_think:
        r2 = backend.generate(
            messages=messages,
            max_tokens=3072,
            temperature=0.0,
            seed=seed + 17,
            enable_thinking=False,
        )
        clean = strip_think_blocks(r2.text)
        blks = extract_python_blocks(clean) or extract_python_blocks(r2.text)
    return blks[-1] if blks else ""


def _repair_loop(
    backend: AetherGGUFBackend,
    prompt: str,
    init_code: str,
    test_suite: str,
    oracle: DifferentialFuzzOracle,
    max_repairs: int = 2,
) -> tuple[str, bool, int, str]:
    """与えられたブラインドテストに対し、失敗時のみ最大 max_repairs 回 35B が自己修復する."""
    if not init_code or not test_suite.strip():
        return init_code, False, 0, "no_test"
    sbx = oracle.run_fuzz_check(init_code, test_suite)
    if sbx.passed:
        return init_code, False, 0, "test_passed_r0_no_bug_caught"

    caught_msg = sbx.stderr.strip().splitlines()[-1] if sbx.stderr.strip() else "timeout"
    messages = [
        {"role": "system", "content": CODE_SOLVER_SYS},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": f"```python\n{init_code}\n```"},
    ]
    cur_code = init_code
    for r in range(1, max_repairs + 1):
        messages.append(
            {
                "role": "user",
                "content": (
                    "独立テストであなたの実装のバグが検出されました:\n"
                    f"{sbx.feedback_text()}\n\n"
                    "テスト側が正しい仕様に基づいている前提で、バグの根本原因を修正した完全な実装を"
                    " 1 つの ```python ... ``` ブロックだけで出力してください。"
                ),
            }
        )
        cand = _gen_code(backend, messages, use_think=True, seed=200 + r * 37)
        if not cand:
            continue
        cur_code = cand
        sbx = oracle.run_fuzz_check(cur_code, test_suite)
        if sbx.passed:
            return cur_code, True, r, f"caught_and_fixed({caught_msg[:80]})"
        messages.append({"role": "assistant", "content": f"```python\n{cur_code}\n```"})
    return cur_code, True, max_repairs, f"caught_unfixed({caught_msg[:80]})"


def main() -> int:
    tasks = [t for t in OPUS_HARD_TASKS if t["id"] in TARGET_IDS]
    oracle = DifferentialFuzzOracle(timeout_s=8.0)

    # Phase 1: 8B Outsider (LLM-jp-4.2-8B-thinking) が 35B のコードを一切見ずに敵対的仕様テストを合成！
    print("=== Phase 1: 8B Outsider (LLM-jp-4.2) synthesizing blind adversarial tests ===", flush=True)
    outsider_tests: dict[str, str] = {}
    b8 = AetherGGUFBackend(model_gguf=MODEL_8B, lora_gguf=None, context=8192)
    try:
        for t in tasks:
            tc = oracle.synthesize_fuzz_suite(
                critic_backend=b8,
                problem_prompt=t["prompt"],
                candidate_code="(35B の実装は非公開。問題文の関数/クラス名に従って独立テストを作成)",
                enable_thinking=True,
                seed=777,
            )
            outsider_tests[t["id"]] = tc
            print(f"  [8B Outsider Test] {t['id']:25s}: {len(tc.splitlines())} lines", flush=True)
    finally:
        b8.close()

    # Phase 2: 35B Giant (Qwen3.6-35B-A3B) で Single-Shot + Arm A (Self-Test) + Arm B (8B Outsider Test) を同条件比較！
    print("\n=== Phase 2: 35B Giant Baseline vs Arm A (Self-Test) vs Arm B (8B Outsider Test) ===", flush=True)
    b35 = AetherGGUFBackend(
        model_gguf=MODEL_35B,
        lora_gguf=None,
        context=8192,
        kv_cache_type="q8_0",
        n_cpu_moe=28,
        timeout_s=300.0,
    )
    records: list[dict] = []
    t_all = time.perf_counter()
    try:
        for idx, t in enumerate(tasks, 1):
            tid = t["id"]
            t0 = time.perf_counter()
            base_code = _gen_code(
                b35,
                messages=[{"role": "system", "content": CODE_SOLVER_SYS}, {"role": "user", "content": t["prompt"]}],
                use_think=True,
                seed=42,
            )
            base_pass = grade_opus_task(t, f"```python\n{base_code}\n```")

            # Arm A: 35B Self-Synthesized Test -> 35B Repair
            self_test = oracle.synthesize_fuzz_suite(
                critic_backend=b35,
                problem_prompt=t["prompt"],
                candidate_code=base_code,
                enable_thinking=False,
                seed=101,
            )
            code_a, caught_a, r_a, note_a = _repair_loop(b35, t["prompt"], base_code, self_test, oracle, max_repairs=2)
            pass_a = grade_opus_task(t, f"```python\n{code_a}\n```")

            # Arm B: 8B Outsider Test -> 35B Repair
            out_test = outsider_tests.get(tid, "")
            code_b, caught_b, r_b, note_b = _repair_loop(b35, t["prompt"], base_code, out_test, oracle, max_repairs=2)
            pass_b = grade_opus_task(t, f"```python\n{code_b}\n```")

            rec = {
                "id": tid,
                "base_pass": base_pass,
                "arm_a_self_pass": pass_a,
                "arm_a_bug_caught": caught_a,
                "arm_a_note": note_a,
                "arm_a_test_lines": len(self_test.splitlines()),
                "arm_b_outsider_pass": pass_b,
                "arm_b_bug_caught": caught_b,
                "arm_b_note": note_b,
                "arm_b_test_lines": len(out_test.splitlines()),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            records.append(rec)
            print(
                f"  [{idx}/5] {tid:24s} | Base={'PASS' if base_pass else 'FAIL'} | "
                f"Self={'PASS' if pass_a else 'FAIL'} ({note_a}) | "
                f"8B-Outsider={'PASS' if pass_b else 'FAIL'} ({note_b})",
                flush=True,
            )
            OUT_JSON.write_text(json.dumps({"records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        b35.close()

    summary = {
        "base_passed": sum(r["base_pass"] for r in records),
        "arm_a_self_passed": sum(r["arm_a_self_pass"] for r in records),
        "arm_b_outsider_passed": sum(r["arm_b_outsider_pass"] for r in records),
        "arm_a_bugs_caught_on_failing_base": sum(1 for r in records if not r["base_pass"] and r["arm_a_bug_caught"]),
        "arm_b_bugs_caught_on_failing_base": sum(1 for r in records if not r["base_pass"] and r["arm_b_bug_caught"]),
        "total": len(records),
        "elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== Experiment B Summary ===\n{json.dumps(summary, ensure_ascii=False, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
