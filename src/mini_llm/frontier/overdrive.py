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
    "暴くための Python `assert` テストを 6〜9 行作成し、1 つの ```python ... ``` ブロックで出力してください。\n"
    "ルール:\n"
    "- 問題文に明記されたすべての要件・演算子・記号・例外条件（空入力、要素1個、0、負数、単項演算子 + / -、ネスト、重複など該当するもの）を 1 つ残らずカバーすること。\n"
    "- 暗算ミスしやすい複雑な大きい入力は避け、手で100%検算できる小さな入力（1〜4要素の境界例）のみを書くこと。\n"
    "- 対象関数/クラスを直接呼び出す独立した `assert` 文（または短いセットアップ＋assert）のみを書くこと。"
)

CROSS_FAMILY_QA_SYS_PROMPT = (
    "あなたは別チーム所属の意地悪な仕様監査エンジニア（Cross-Family Adversarial QA）です。\n"
    "別の開発者が書いた実装には「仕様の細かい見落とし」が潜んでいます。実装コードは見ずに仕様文だけを読み、\n"
    "開発者がうっかり忘れがちな細かい仕様・コーナーケース（単項演算子、空文字・空配列、境界0/1、連続記号、優先順位など）を\n"
    "ピンポイントで突く Python `assert` テストを 5〜7 行だけ、1 つの ```python ... ``` ブロックで書いてください。\n"
    "必ず暗算ミスしない小さな入力のみを使い、確実に仕様通り正しい期待値だけを書くこと。"
)

REPAIR_SYS_PROMPT = (
    "あなたは熟練デバッガです。提供された Python 実装がテストで失敗しました。\n"
    "Traceback と失敗箇所を正確に診断し、すべての仕様・エッジケースを通過する完全な修正済み Python 3 実装を\n"
    "1 つの ```python ... ``` コードブロックで出力してください。部分的な差分ではなく完全なコードを書くこと。"
)

VRR_FRESH_ALT_SYS_PROMPT = (
    "あなたは競技プログラミングのグランドマスターです（LLM-as-an-Improver / Fresh-Approach モード）。\n"
    "以前の実装アプローチはテスト失敗により行き詰まりました。過去のコードには一切引きずられず、\n"
    "問題仕様と『何が落ちたか』の検証フィードバックだけを踏まえ、完全に別のアルゴリズム・データ構造\n"
    "（例: 再帰メモ化↔ボトムアップ区間DP、再帰下降パーサ↔Shunting-Yard、NFA/メモ化DPなど）で\n"
    "ゼロからクリーンな Python 3 実装を 1 つの ```python ... ``` ブロックで書いてください。"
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
    verdict: str = "FAIL"  # "PASS" | "FAIL" | "INCONCLUSIVE" | "NO_TESTS"
    quarantined_count: int = 0
    recalled_lessons: int = 0
    draft_code: str = ""
    vrr_fresh_used: bool = False
    vrr_fresh_won: bool = False
    candidates_evaluated: int = 1
    cross_family_tests_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "draft_code": self.draft_code,
            "self_tests": self.self_tests,
            "self_tests_passed": self.self_tests_passed,
            "verdict": self.verdict,
            "quarantined_count": self.quarantined_count,
            "recalled_lessons": self.recalled_lessons,
            "vrr_fresh_used": self.vrr_fresh_used,
            "vrr_fresh_won": self.vrr_fresh_won,
            "candidates_evaluated": self.candidates_evaluated,
            "cross_family_tests_count": self.cross_family_tests_count,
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


def _ast_equivalent(code_a: str, code_b: str) -> bool:
    """2 つの Python 実装が空白・コメントを除き AST 上で同一かを判定する."""
    if code_a.strip() == code_b.strip():
        return True
    try:
        return ast.dump(ast.parse(code_a)) == ast.dump(ast.parse(code_b))
    except SyntaxError:
        return False


def _extract_clean_assert_lines(test_code: str) -> list[str]:
    """合成テストから構文正当な AST トップレベル文（複数行 for/括弧 assert 対応）を安全に抽出する."""
    cleaned = _extract_best_code(test_code)
    if not cleaned:
        return []
    try:
        tree = ast.parse(cleaned)
        stmts: list[str] = []
        for node in tree.body:
            seg = ast.get_source_segment(cleaned, node)
            if seg and seg.strip():
                stmts.append(seg.strip())
            else:
                stmts.append(ast.unparse(node))
        return stmts
    except SyntaxError:
        # 全体パース失敗時は行単位で構文正当な文のみ救出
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
    """全テスト文 (単一行/複数行 AST 文) を『たった 1 回の Python サブプロセス起動』で一括検証する.

    - assert が 0 件の場合は `verdict='NO_TESTS'`, `all_ok=False` として誤合格を防止する。
    - `assert lhs == rhs` は AST 解析で左辺・右辺を 1 回ずつだけ評価し、副作用関数の二重評価バグを排除する。
    """
    runner = (
        "import ast, json, traceback\n"
        f"_TESTS = {json.dumps(test_lines, ensure_ascii=False)}\n"
        f"_CAPTURE = {bool(capture_values)!r}\n"
        "_ns = {}\n"
        "_res = {'all_ok': True, 'passed': 0, 'total': 0, 'per_line': [], 'first_err': '', 'verdict': 'PASS'}\n"
        "try:\n"
        f"    exec({json.dumps(code, ensure_ascii=False)}, _ns)\n"
        "except Exception:\n"
        "    _res['all_ok'] = False\n"
        "    _res['verdict'] = 'FAIL'\n"
        "    _res['first_err'] = traceback.format_exc()[-500:]\n"
        "    print('__OD_JSON__' + json.dumps(_res, ensure_ascii=False))\n"
        "    raise SystemExit(0)\n"
        "for _idx, _stmt in enumerate(_TESTS):\n"
        "    _is_assert = False\n"
        "    _eq_parts = None\n"
        "    try:\n"
        "        _mod = ast.parse(_stmt)\n"
        "        if len(_mod.body) == 1 and isinstance(_mod.body[0], ast.Assert):\n"
        "            _is_assert = True\n"
        "            _test = _mod.body[0].test\n"
        "            if (\n"
        "                _CAPTURE\n"
        "                and isinstance(_test, ast.Compare)\n"
        "                and len(_test.ops) == 1\n"
        "                and isinstance(_test.ops[0], ast.Eq)\n"
        "                and len(_test.comparators) == 1\n"
        "            ):\n"
        "                _eq_parts = (ast.unparse(_test.left), ast.unparse(_test.comparators[0]))\n"
        "        elif any(isinstance(_n, ast.Assert) for _n in ast.walk(_mod)):\n"
        "            _is_assert = True\n"
        "    except SyntaxError:\n"
        "        _is_assert = _stmt.lstrip().startswith('assert ')\n"
        "    if _is_assert:\n"
        "        _res['total'] += 1\n"
        "    try:\n"
        "        if _eq_parts is not None:\n"
        "            # 副作用防止: 左辺と右辺を 1 回ずつだけ評価して比較＆実測値記録\n"
        "            _lhs_v = eval(_eq_parts[0], _ns)\n"
        "            _rhs_v = eval(_eq_parts[1], _ns)\n"
        "            if _lhs_v != _rhs_v:\n"
        "                _res['all_ok'] = False\n"
        "                if not _res['first_err']:\n"
        "                    _res['first_err'] = f'Failed on: {_stmt}\\nAssertionError: actual={_lhs_v!r} != expected={_rhs_v!r}'\n"
        "                _res['per_line'].append({'idx': _idx, 'ok': False, 'err_type': 'AssertionError', 'val': repr(_lhs_v)})\n"
        "                continue\n"
        "        else:\n"
        "            exec(_stmt, _ns)\n"
        "        if _is_assert:\n"
        "            _res['passed'] += 1\n"
        "            _res['per_line'].append({'idx': _idx, 'ok': True, 'err_type': '', 'val': ''})\n"
        "    except Exception as _e:\n"
        "        _res['all_ok'] = False\n"
        "        _tb = traceback.format_exc()[-450:]\n"
        "        if not _res['first_err']:\n"
        "            _res['first_err'] = f'Failed on: {_stmt}\\n{_tb}'\n"
        "        _res['per_line'].append({'idx': _idx, 'ok': False, 'err_type': type(_e).__name__, 'val': ''})\n"
        "if _res['total'] == 0:\n"
        "    _res['all_ok'] = False\n"
        "    _res['verdict'] = 'NO_TESTS'\n"
        "    if not _res['first_err']:\n"
        "        _res['first_err'] = 'No executable assert statements found'\n"
        "else:\n"
        "    _res['verdict'] = 'PASS' if _res['all_ok'] else 'FAIL'\n"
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
        "verdict": "FAIL",
        "passed": 0,
        "total": max(0, sum(1 for ln in test_lines if "assert" in ln)),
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
    """AST 上で異なる 2 つの実装の両方で、例外ではなく同じ『期待値不一致(AssertionError)』を出す
    単独 assert 文を「合成テスト側の暗算ミス候補」として隔離する（同一コード時は隔離しない）."""
    if _ast_equivalent(code_a, code_b):
        return list(test_lines), 0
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
        return False, 0, len(test_lines), "empty code"
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, 0, len(test_lines), f"SyntaxError: {exc}"

    if not test_lines:
        return False, 0, 0, "No executable assert statements found"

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
        enable_vrr_fresh_branch: bool = True,
        test_backend: LLMBackend | None = None,
        extra_self_tests: list[str] | None = None,
        sleep_workspace: Path | None = None,
    ) -> None:
        self.backend = backend
        self.max_repairs = max(0, int(max_repairs))
        self.max_tokens = max_tokens
        self.enable_thinking_on_repair = enable_thinking_on_repair
        self.adaptive_repair_thinking = adaptive_repair_thinking
        self.enable_vrr_fresh_branch = enable_vrr_fresh_branch
        self.test_backend = test_backend
        self.extra_self_tests = list(extra_self_tests) if extra_self_tests else []
        self.sleep_workspace = sleep_workspace

    @staticmethod
    def synthesize_cross_family_tests(
        critic_backend: LLMBackend,
        problem_prompt: str,
        *,
        max_tokens: int = 360,
        enable_thinking: bool = False,
    ) -> list[str]:
        """異系統モデル（例: LLM-jp-4.2-8B）だけで独立して敵対的エッジケーステストを事前合成する.

        12GB VRAM 1 枚環境では、先に異系統モデルでテスト群を合成→`close()` で VRAM 解放してから、
        主モデル（35B MoE）へ `extra_self_tests` として渡す逐次方式により OOM ゼロで異系統合議を実現できる。
        """
        res = critic_backend.generate(
            messages=[
                {"role": "system", "content": CROSS_FAMILY_QA_SYS_PROMPT},
                {"role": "user", "content": f"以下の問題仕様で見落とされがちなコーナーケース assert テストを書いてください:\n\n{problem_prompt}"},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
            seed=2027,
            enable_thinking=enable_thinking,
        )
        return _extract_clean_assert_lines(res.text)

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
        initial_draft_code = best_code
        best_raw = draft_res.text
        refrain_hit = ctrl.detect_refrain_redundancy(draft_res.text)

        # Stage 2: 敵対的エッジケーステスト合成（TDD モード時は external_test を使用）
        cross_family_count = 0
        if use_external_as_oracle and external_test:
            test_lines = _extract_clean_assert_lines(external_test)
            self_tests_src = external_test
        else:
            t_res = self.backend.generate(
                messages=[
                    {"role": "system", "content": TEST_SYNTH_SYS_PROMPT},
                    {"role": "user", "content": f"以下の問題仕様に対する厳密なエッジケース assert テストを書いてください:\n\n{problem_prompt}"},
                ],
                max_tokens=320,
                temperature=0.0,
                seed=101,
                enable_thinking=False,
            )
            test_lines = _extract_clean_assert_lines(t_res.text)

            # 異系統テスト合成（同一モデルの「共倒れ盲点」を排除するため別系統モデル由来のテストを重複排除して統合）
            cf_lines: list[str] = list(self.extra_self_tests)
            if self.test_backend is not None:
                try:
                    cf_lines.extend(self.synthesize_cross_family_tests(self.test_backend, problem_prompt))
                except Exception:
                    pass
            if cf_lines:
                seen_norm = {" ".join(ln.split()) for ln in test_lines}
                for ln in cf_lines:
                    key = " ".join(ln.split())
                    if key and key not in seen_norm:
                        seen_norm.add(key)
                        test_lines.append(ln)
                        cross_family_count += 1

            self_tests_src = "\n".join(test_lines)

        # 初稿の評価結果を capture_values=True で 1 回取得してキャッシュ（r==1 の重複サブプロセス実行を削減）
        draft_rep: dict[str, Any] | None = None
        if not best_code.strip():
            ok, p_cnt, t_cnt, err, cur_verdict = False, 0, len(test_lines), "empty code", "FAIL"
        elif not test_lines:
            ok, p_cnt, t_cnt, err, cur_verdict = False, 0, 0, "No executable assert statements found", "NO_TESTS"
        else:
            try:
                ast.parse(best_code)
                draft_rep = _batch_eval_asserts_single_process(best_code, test_lines, capture_values=True)
                ok = bool(draft_rep["all_ok"])
                p_cnt = int(draft_rep["passed"])
                t_cnt = int(draft_rep["total"])
                err = str(draft_rep.get("first_err", ""))
                cur_verdict = str(draft_rep.get("verdict", "PASS" if ok else "FAIL"))
            except SyntaxError as exc:
                ok, p_cnt, t_cnt, err, cur_verdict = False, 0, len(test_lines), f"SyntaxError: {exc}", "FAIL"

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

        # 過去の検証・統合済み教訓（L3 睡眠記憶）を共通検索し、修復時に最大 2 件自動再利用する
        recalled_lessons_block = ""
        recalled_count = 0
        if self.sleep_workspace is not None:
            try:
                from mini_llm.frontier.l3_worker import retrieve_l3_knowledge_for_prompt

                hits = retrieve_l3_knowledge_for_prompt(
                    self.sleep_workspace,
                    problem_prompt,
                    top_k=2,
                    min_score=1.0,
                    include_pending=False,
                )
                if hits:
                    recalled_count = len(hits)
                    snippets = [f"- {h['q']}\n  {h['a'][:320]}" for h in hits]
                    recalled_lessons_block = "【過去に検証・統合済みの関連教訓（参考）】\n" + "\n".join(snippets) + "\n\n"
            except Exception:
                recalled_lessons_block = ""

        # Stage 3: Traceback 診断＆自己修復ループ
        cur_code = best_code
        cur_err = err
        repairs_used = 0
        had_initial_failure = not ok
        total_quarantined = 0
        vrr_fresh_used = False
        vrr_fresh_won = False
        candidates_evaluated = 1

        for r in range(1, self.max_repairs + 1):
            if ok or cur_verdict == "NO_TESTS":
                break
            repairs_used = r
            t_r = time.perf_counter()
            repair_prompt = (
                f"【問題仕様】\n{problem_prompt}\n\n"
                f"{recalled_lessons_block}"
                f"【現在の実装（テスト失敗）】\n```python\n{cur_code}\n```\n\n"
                f"【実行したテスト】\n```python\n{self_tests_src}\n```\n\n"
                f"【失敗時の Traceback / 出力】\n```\n{cur_err}\n```\n\n"
                "原因を特定し、エッジケース・仕様をすべて満たす完全な修正済みコードを出力してください。"
            )
            # 段階的エスカレーション: 初回修復 (r==1) は明確な Traceback があるので思考OFFで即答修復し、
            # それでも落ちた難問だけ r>=2 で深思考 (thinking) を解禁。思考でコードが途切れないよう予算を自動拡張。
            use_think = self.enable_thinking_on_repair and (not self.adaptive_repair_thinking or r >= 2)
            rep_budget = max(self.max_tokens * 2, 2048) if use_think else self.max_tokens
            rep_res = self.backend.generate(
                messages=[
                    {"role": "system", "content": REPAIR_SYS_PROMPT},
                    {"role": "user", "content": repair_prompt},
                ],
                max_tokens=rep_budget,
                temperature=0.15 if r >= 2 else 0.0,
                seed=42 + r * 37,
                enable_thinking=use_think,
            )
            if ctrl.detect_refrain_redundancy(rep_res.text):
                refrain_hit = True
            cand_code = _extract_best_code(rep_res.text)
            candidates_evaluated += 1
            # ブラインドモード時は、AST が異なる 2 実装が同じ実測値で落ちる assert を「隔離候補」として除外。
            # ※同一コード (ast.dump 一致) は隔離禁止。さらに隔離で通過した場合は INCONCLUSIVE 扱い（睡眠学習禁止）！
            scored_from_quarantine = False
            if not use_external_as_oracle and r == 1 and test_lines and not _ast_equivalent(best_code, cand_code):
                ra = draft_rep if draft_rep is not None else _batch_eval_asserts_single_process(best_code, test_lines, capture_values=True)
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
                    total_quarantined += n_q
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

            # ★ LLM-as-an-Improver (VRR: Verify-Repair-Reselect, arXiv:2609.19515):
            # 局所修復でも突破できない難問 (r >= 2 かつ未通過) では、初稿の袋小路コードを見せずに
            # 「問題仕様＋過去の検証失敗フィードバック」だけから完全別アルゴリズムでゼロから書き直して再選択！
            if self.enable_vrr_fresh_branch and (not ok) and r >= 2:
                vrr_fresh_used = True
                t_f = time.perf_counter()
                fresh_prompt = (
                    f"【問題仕様】\n{problem_prompt}\n\n"
                    f"{recalled_lessons_block}"
                    f"【通過させるべき検証テスト】\n```python\n{self_tests_src}\n```\n\n"
                    f"【別実装で起きた失敗ポイント（この落とし穴を回避すること）】\n```\n{c_err}\n```\n\n"
                    "上記の失敗を回避できるよう、完全に新しいアプローチ・アルゴリズムでゼロから実装してください。"
                )
                # Fresh Branch は思考トークン枯渇による空コードを防ぐため非思考＋高多様性で完全コードを生成
                fresh_res = self.backend.generate(
                    messages=[
                        {"role": "system", "content": VRR_FRESH_ALT_SYS_PROMPT},
                        {"role": "user", "content": fresh_prompt},
                    ],
                    max_tokens=self.max_tokens,
                    temperature=0.35,
                    seed=777 + r * 53,
                    enable_thinking=False,
                )
                if ctrl.detect_refrain_redundancy(fresh_res.text):
                    refrain_hit = True
                fresh_code = _extract_best_code(fresh_res.text)
                if fresh_code and not _ast_equivalent(fresh_code, best_code):
                    candidates_evaluated += 1
                    f_ok, f_p, f_t, f_err = _score_code_against_tests(fresh_code, test_lines)
                    attempts.append(
                        OverdriveAttempt(
                            round_idx=r,
                            stage=f"vrr_fresh_{r}",
                            passed_self_tests=f_ok,
                            passed_asserts=f_p,
                            total_asserts=f_t,
                            elapsed_s=round(time.perf_counter() - t_f, 2),
                            error_excerpt=f_err,
                        )
                    )
                    fresh_score = (1 if f_ok else 0, f_p)
                    if fresh_score > best_score or (f_ok and not ok):
                        best_score = fresh_score
                        best_code = fresh_code
                        best_raw = fresh_res.text
                        cur_code = fresh_code
                        cur_err = f_err
                        ok = f_ok
                        vrr_fresh_won = True

            cur_verdict = ("INCONCLUSIVE" if (ok and total_quarantined > 0) else ("PASS" if ok else "FAIL"))

        if cur_verdict != "NO_TESTS":
            if ok and total_quarantined > 0 and not use_external_as_oracle:
                cur_verdict = "INCONCLUSIVE"
            elif ok:
                cur_verdict = "PASS"
            else:
                cur_verdict = "FAIL"

        # Stage 4: 厳密 PASS（隔離なし全通過、または外部オラクル通過）の難問のみ睡眠自己進化キューへ自動記録
        recorded = False
        if self.sleep_workspace is not None and had_initial_failure and cur_verdict == "PASS":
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
            verdict=cur_verdict,
            quarantined_count=total_quarantined,
            recalled_lessons=recalled_count,
            draft_code=initial_draft_code,
            vrr_fresh_used=vrr_fresh_used,
            vrr_fresh_won=vrr_fresh_won,
            candidates_evaluated=candidates_evaluated,
            cross_family_tests_count=cross_family_count,
        )
