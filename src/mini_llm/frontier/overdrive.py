"""Aether v5.0 Overdrive Solver — 敵対的テスト合成 × Traceback 診断自己修復 × 自動睡眠学習記録.

単発 1 回生成ではエッジケースで落としがちな難問（パーサ・DP・グラフ等）に対し、
Strata 35B / Aether-9B 等の推論バックエンド上で次の 4 段自律ループを回す:

  1. 初稿生成 (Draft): 仕様・境界条件を整理したうえで実装コードを生成
  2. 敵対的テスト合成 (Adversarial Test & Edge-Case Synthesis):
       空入力・境界値・負数・ネスト・重複・大規模入力を突く独立 assert テストを自動合成
  3. サンドボックス検証＆Traceback 精密修復 (Traceback-Guided Repair, 最大 N 回):
       失敗した assert 行・実出力 vs 期待値・例外 Traceback を明示して修正（REFRAIN ループガード付き）
       ※合成テスト自体に構文エラー/明らかな誤りがある場合は安全に隔離して破綻を防ぐ
  4. 睡眠進化キュー自動連携 (Sleep-Evolution Hook):
       修復を経て突破した難問やエッジケースの教訓を `SleepEvolutionEngine` へ自動記録
"""

from __future__ import annotations

import ast
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mini_llm.frontier.backends import LLMBackend
from mini_llm.frontier.sandbox import extract_python_blocks, run_python_sandbox
from mini_llm.frontier_theories import EntropyAdaptiveController

DRAFT_SYS_PROMPT = (
    "あなたは競技プログラミングおよびソフトウェア設計の頂点に立つ Python エンジニアです。\n"
    "仕様・関数名・引数・戻り値型・エッジケース（空入力、境界値、負数、重複、0、ネスト、計算量）を\n"
    "すべて厳密に満たす Python 3 実装を、1 つの ```python ... ``` コードブロックで出力してください。"
)

TEST_SYNTH_SYS_PROMPT = (
    "あなたは厳格な QA エンジニアです。与えられた問題仕様だけに基づき、実装のバグやエッジケース漏れを\n"
    "暴くための Python `assert` テストを 5〜7 行作成し、1 つの ```python ... ``` ブロックで出力してください。\n"
    "ルール:\n"
    "- 暗算ミスしやすい複雑な大きい入力は避け、手で100%検算できる小さな入力（空入力・要素1個・簡単な2〜4要素の境界例・単項マイナス等）のみを書くこと。\n"
    "- 対象関数/クラスを直接呼び出す独立した `assert` 文（または短いセットアップ＋assert）のみを書くこと。"
)

REPAIR_SYS_PROMPT = (
    "あなたは熟練デバッガです。提供された Python 実装がテストで失敗しました。\n"
    "Traceback と失敗箇所を正確に診断し、すべての仕様・エッジケースを通過する完全な修正済み Python 3 実装を\n"
    "1 つの ```python ... ``` コードブロックで出力してください。部分的な差分ではなく完全なコードを書くこと。"
)


@dataclass
class OverdriveAttempt:
    round_idx: int
    stage: str
    passed_self_tests: bool
    passed_asserts: int
    total_asserts: int
    elapsed_s: float
    error_excerpt: str = ""


@dataclass
class OverdriveResult:
    code: str
    raw_text: str
    self_tests: str
    self_tests_passed: bool
    repairs_used: int
    attempts: list[OverdriveAttempt] = field(default_factory=list)
    total_elapsed_s: float = 0.0
    refrain_triggered: bool = False
    recorded_to_sleep: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "self_tests": self.self_tests,
            "self_tests_passed": self.self_tests_passed,
            "repairs_used": self.repairs_used,
            "attempts": [
                {
                    "round_idx": a.round_idx,
                    "stage": a.stage,
                    "passed_self_tests": a.passed_self_tests,
                    "passed_asserts": a.passed_asserts,
                    "total_asserts": a.total_asserts,
                    "elapsed_s": a.elapsed_s,
                    "error_excerpt": a.error_excerpt,
                }
                for a in self.attempts
            ],
            "total_elapsed_s": self.total_elapsed_s,
            "refrain_triggered": self.refrain_triggered,
            "recorded_to_sleep": self.recorded_to_sleep,
        }


def _extract_best_code(text: str) -> str:
    blocks = extract_python_blocks(text)
    if blocks:
        return blocks[-1].strip()
    # コードフェンスなしの生コードフォールバック
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return cleaned


def _extract_clean_assert_lines(test_code: str) -> list[str]:
    """合成テストから構文エラーのない独立実行可能な assert 文・セットアップ文を抽出する."""
    cleaned = _extract_best_code(test_code)
    try:
        ast.parse(cleaned)
        return [ln for ln in cleaned.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    except SyntaxError:
        # 行単位で構文正当な assert のみ救出
        valid: list[str] = []
        for ln in cleaned.splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            try:
                ast.parse(s)
                valid.append(s)
            except SyntaxError:
                continue
        return valid


def _batch_eval_asserts_single_process(
    code: str,
    test_lines: list[str],
    *,
    capture_values: bool = False,
    timeout_s: float = 6.0,
) -> dict[str, Any]:
    """全 assert 行を『たった 1 回の Python サブプロセス起動』で一括検証し、個別合否・出力値・エラーを JSON で返す.

    従来の「assert 1 行ごとにサブプロセス起動（Windows で最大 20 回 = ~7秒）」を 1 回 (~0.25秒) へ
    約 20 倍高速化する。
    """
    runner = (
        "import json, traceback\n"
        f"_TESTS = {json.dumps(test_lines, ensure_ascii=False)}\n"
        f"_CAPTURE = {bool(capture_values)!r}\n"
        "_ns = {}\n"
        "_res = {'all_ok': True, 'passed': 0, 'total': 0, 'per_line': [], 'first_err': ''}\n"
        "try:\n"
        f"    exec({json.dumps(code, ensure_ascii=False)}, _ns)\n"
        "except Exception:\n"
        "    _res['all_ok'] = False\n"
        "    _res['first_err'] = traceback.format_exc()[-500:]\n"
        "    print('__OD_JSON__' + json.dumps(_res, ensure_ascii=False))\n"
        "    raise SystemExit(0)\n"
        "for _idx, _ln in enumerate(_TESTS):\n"
        "    _s = _ln.strip()\n"
        "    _is_assert = _s.startswith('assert ')\n"
        "    if _is_assert:\n"
        "        _res['total'] += 1\n"
        "    try:\n"
        "        exec(_ln, _ns)\n"
        "        if _is_assert:\n"
        "            _res['passed'] += 1\n"
        "            _res['per_line'].append({'idx': _idx, 'ok': True, 'err_type': '', 'val': ''})\n"
        "    except Exception as _e:\n"
        "        _res['all_ok'] = False\n"
        "        _tb = traceback.format_exc()[-450:]\n"
        "        if not _res['first_err']:\n"
        "            _res['first_err'] = f'Failed on: {_s}\\n{_tb}'\n"
        "        _val = ''\n"
        "        if _CAPTURE and _is_assert and '==' in _s:\n"
        "            _lhs = _s[len('assert '):].split('==', 1)[0].strip()\n"
        "            try:\n"
        "                _val = repr(eval(_lhs, _ns))\n"
        "            except Exception:\n"
        "                _val = ''\n"
        "        _res['per_line'].append({'idx': _idx, 'ok': False, 'err_type': type(_e).__name__, 'val': _val})\n"
        "if _res['total'] == 0:\n"
        "    _res['total'] = 1\n"
        "    if _res['all_ok']:\n"
        "        _res['passed'] = 1\n"
        "print('__OD_JSON__' + json.dumps(_res, ensure_ascii=False))\n"
    )
    sbx = run_python_sandbox(runner, timeout_s=timeout_s)
    marker = "__OD_JSON__"
    for line in reversed((sbx.stdout or "").splitlines()):
        if marker in line:
            try:
                return json.loads(line.split(marker, 1)[1])
            except Exception:
                break
    return {
        "all_ok": False,
        "passed": 0,
        "total": max(1, sum(1 for ln in test_lines if ln.lstrip().startswith("assert "))),
        "per_line": [],
        "first_err": (sbx.stderr or sbx.stdout or "Sandbox execution timeout/error")[-500:],
    }


def _quarantine_miscomputed_asserts(
    code_a: str,
    code_b: str,
    test_lines: list[str],
    *,
    timeout_s: float = 5.0,
) -> tuple[list[str], int]:
    """2 つの独立実装 (初稿と修復稿) の両方で、例外ではなく同じ『期待値不一致(AssertionError)』を出す
    単独 assert 行を「合成テスト側の暗算ミス」と判定して隔離する（たった 2 サブプロセスで一括処理）."""
    ra = _batch_eval_asserts_single_process(code_a, test_lines, capture_values=True, timeout_s=timeout_s)
    rb = _batch_eval_asserts_single_process(code_b, test_lines, capture_values=True, timeout_s=timeout_s)
    map_a = {r["idx"]: r for r in ra.get("per_line", [])}
    map_b = {r["idx"]: r for r in rb.get("per_line", [])}

    kept: list[str] = []
    quarantined = 0
    for idx, ln in enumerate(test_lines):
        ea = map_a.get(idx)
        eb = map_b.get(idx)
        if (
            ea is not None
            and eb is not None
            and not ea["ok"]
            and not eb["ok"]
            and ea["err_type"] == "AssertionError"
            and eb["err_type"] == "AssertionError"
            and ea["val"]
            and ea["val"] == eb["val"]
        ):
            quarantined += 1
            continue
        kept.append(ln)
    return kept, quarantined


def _score_code_against_tests(code: str, test_lines: list[str], *, timeout_s: float = 6.0) -> tuple[bool, int, int, str]:
    """コードに対しテストを 1 サブプロセスで一括実行し、(全通過か, 通過assert数, 総assert数, エラー抜粋) を返す."""
    if not code.strip():
        return False, 0, max(1, len(test_lines)), "empty code"
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, 0, max(1, len(test_lines)), f"SyntaxError: {exc}"

    if not test_lines:
        sbx = run_python_sandbox(code, timeout_s=timeout_s)
        return sbx.passed, (1 if sbx.passed else 0), 1, "" if sbx.passed else (sbx.stderr or sbx.stdout)[:400]

    rep = _batch_eval_asserts_single_process(code, test_lines, capture_values=False, timeout_s=timeout_s)
    return bool(rep["all_ok"]), int(rep["passed"]), int(rep["total"]), str(rep.get("first_err", ""))


class StrataOverdriveSolver:
    """Strata 35B / 任意 LLMBackend を敵対的テスト合成＋Traceback 自己修復で魔改造するソルバー."""

    def __init__(
        self,
        backend: LLMBackend,
        *,
        max_repairs: int = 3,
        max_tokens: int = 1280,
        enable_thinking_on_repair: bool = True,
        adaptive_repair_thinking: bool = True,
        sleep_workspace: Path | None = None,
    ) -> None:
        self.backend = backend
        self.max_repairs = max(0, int(max_repairs))
        self.max_tokens = max_tokens
        self.enable_thinking_on_repair = enable_thinking_on_repair
        self.adaptive_repair_thinking = adaptive_repair_thinking
        self.sleep_workspace = sleep_workspace

    def solve(
        self,
        problem_prompt: str,
        *,
        external_test: str | None = None,
        problem_id: str = "task",
        use_external_as_oracle: bool = False,
    ) -> OverdriveResult:
        """難問を自律テスト＆自己修復ループで解決する.

        - `use_external_as_oracle=False` (既定・厳密ブラインド評価):
            モデル自身が合成した敵対的テストのみで自己検証＆修復を行い、外部テストは見ない！
        - `use_external_as_oracle=True` (実開発 TDD モード):
            ユーザーが渡した `external_test` を検証オラクルとして通過するまで修復する。
        """
        t0 = time.perf_counter()
        ctrl = EntropyAdaptiveController()
        attempts: list[OverdriveAttempt] = []

        # Stage 1: 初稿生成
        t_s1 = time.perf_counter()
        draft_res = self.backend.generate(
            messages=[
                {"role": "system", "content": DRAFT_SYS_PROMPT},
                {"role": "user", "content": problem_prompt},
            ],
            max_tokens=self.max_tokens,
            temperature=0.0,
            seed=42,
            enable_thinking=False,
        )
        best_code = _extract_best_code(draft_res.text)
        best_raw = draft_res.text
        refrain_hit = ctrl.detect_refrain_redundancy(draft_res.text)

        # Stage 2: 敵対的エッジケーステスト合成（TDD モード時は external_test を使用）
        if use_external_as_oracle and external_test:
            test_lines = [ln for ln in external_test.splitlines() if ln.strip()]
            self_tests_src = external_test
        else:
            t_res = self.backend.generate(
                messages=[
                    {"role": "system", "content": TEST_SYNTH_SYS_PROMPT},
                    {"role": "user", "content": f"以下の問題仕様に対する厳密なエッジケース assert テストを書いてください:\n\n{problem_prompt}"},
                ],
                max_tokens=280,
                temperature=0.0,
                seed=101,
                enable_thinking=False,
            )
            test_lines = _extract_clean_assert_lines(t_res.text)
            self_tests_src = "\n".join(test_lines)

        ok, p_cnt, t_cnt, err = _score_code_against_tests(best_code, test_lines)
        best_score = (1 if ok else 0, p_cnt)
        attempts.append(
            OverdriveAttempt(
                round_idx=0,
                stage="draft",
                passed_self_tests=ok,
                passed_asserts=p_cnt,
                total_asserts=t_cnt,
                elapsed_s=round(time.perf_counter() - t_s1, 2),
                error_excerpt=err,
            )
        )

        # Stage 3: Traceback 診断＆自己修復ループ
        cur_code = best_code
        cur_err = err
        repairs_used = 0
        had_initial_failure = not ok

        for r in range(1, self.max_repairs + 1):
            if ok:
                break
            repairs_used = r
            t_r = time.perf_counter()
            repair_prompt = (
                f"【問題仕様】\n{problem_prompt}\n\n"
                f"【現在の実装（テスト失敗）】\n```python\n{cur_code}\n```\n\n"
                f"【実行したテスト】\n```python\n{self_tests_src}\n```\n\n"
                f"【失敗時の Traceback / 出力】\n```\n{cur_err}\n```\n\n"
                "原因を特定し、エッジケース・仕様をすべて満たす完全な修正済みコードを出力してください。"
            )
            # 段階的エスカレーション: 初回修復 (r==1) は明確な Traceback があるので思考OFFで即答修復し、
            # それでも落ちた難問だけ r>=2 で深思考 (thinking) を解禁して速度と正解率を両立する。
            use_think = self.enable_thinking_on_repair and (not self.adaptive_repair_thinking or r >= 2)
            rep_res = self.backend.generate(
                messages=[
                    {"role": "system", "content": REPAIR_SYS_PROMPT},
                    {"role": "user", "content": repair_prompt},
                ],
                max_tokens=self.max_tokens,
                temperature=0.15 if r >= 2 else 0.0,
                seed=42 + r * 37,
                enable_thinking=use_think,
            )
            if ctrl.detect_refrain_redundancy(rep_res.text):
                refrain_hit = True
            cand_code = _extract_best_code(rep_res.text)
            # ブラインドモード時は、初稿と修復稿が同じ出力を返して両方落ちる「暗算ミス合成テスト」を自動隔離！
            # 隔離と同時取得したバッチ実行結果からそのまま両スコアを再集計し、追加サブプロセス起動をゼロにする。
            scored_from_quarantine = False
            if not use_external_as_oracle and r == 1 and test_lines:
                ra = _batch_eval_asserts_single_process(best_code, test_lines, capture_values=True)
                rb = _batch_eval_asserts_single_process(cand_code, test_lines, capture_values=True)
                map_a = {item["idx"]: item for item in ra.get("per_line", [])}
                map_b = {item["idx"]: item for item in rb.get("per_line", [])}
                cleaned_lines: list[str] = []
                kept_indices: list[int] = []
                n_q = 0
                for idx, ln in enumerate(test_lines):
                    ea, eb = map_a.get(idx), map_b.get(idx)
                    if (
                        ea is not None
                        and eb is not None
                        and not ea["ok"]
                        and not eb["ok"]
                        and ea["err_type"] == "AssertionError"
                        and eb["err_type"] == "AssertionError"
                        and ea["val"]
                        and ea["val"] == eb["val"]
                    ):
                        n_q += 1
                        continue
                    cleaned_lines.append(ln)
                    kept_indices.append(idx)
                if n_q > 0 and cleaned_lines:
                    test_lines = cleaned_lines
                    self_tests_src = "\n".join(test_lines)
                    a_kept = [map_a[i] for i in kept_indices if i in map_a]
                    if a_kept:
                        p0 = sum(1 for item in a_kept if item["ok"])
                        ok0 = p0 == len(a_kept)
                        best_score = (1 if ok0 else 0, p0)
                b_kept = [map_b[i] for i in kept_indices if i in map_b]
                if b_kept and rb.get("per_line"):
                    c_t = len(b_kept)
                    c_p = sum(1 for item in b_kept if item["ok"])
                    c_ok = c_p == c_t
                    c_err = "" if c_ok else str(rb.get("first_err", ""))
                    scored_from_quarantine = True
            if not scored_from_quarantine:
                c_ok, c_p, c_t, c_err = _score_code_against_tests(cand_code, test_lines)
            attempts.append(
                OverdriveAttempt(
                    round_idx=r,
                    stage=f"repair_{r}",
                    passed_self_tests=c_ok,
                    passed_asserts=c_p,
                    total_asserts=c_t,
                    elapsed_s=round(time.perf_counter() - t_r, 2),
                    error_excerpt=c_err,
                )
            )
            cand_score = (1 if c_ok else 0, c_p)
            if cand_score >= best_score:
                best_score = cand_score
                best_code = cand_code
                best_raw = rep_res.text
            cur_code = cand_code
            cur_err = c_err
            ok = c_ok

        # Stage 4: 修復に成功した難問を睡眠自己進化キューへ自動記録
        recorded = False
        if self.sleep_workspace is not None and had_initial_failure and ok:
            try:
                from mini_llm.frontier.sleep_evolution import SleepEvolutionEngine

                eng = SleepEvolutionEngine(self.sleep_workspace)
                eng.record_solved_lesson(
                    problem_id=problem_id,
                    question=problem_prompt,
                    verified_code=best_code,
                    verification_tests=self_tests_src,
                    error_before=attempts[0].error_excerpt,
                )
                recorded = True
            except Exception:
                recorded = False

        return OverdriveResult(
            code=best_code,
            raw_text=best_raw,
            self_tests=self_tests_src,
            self_tests_passed=ok,
            repairs_used=repairs_used,
            attempts=attempts,
            total_elapsed_s=round(time.perf_counter() - t0, 2),
            refrain_triggered=refrain_hit,
            recorded_to_sleep=recorded,
        )
