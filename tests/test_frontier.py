"""Frontier 思考エンジン（サンドボックス検証・自己修正・Best-of-N・PHOTON長文調査）の単体テスト."""

from __future__ import annotations

from typing import Callable

from mini_llm.frontier.backends import GenerationResult, LLMBackend, render_chatml
from mini_llm.frontier.engine import FrontierEngine
from mini_llm.frontier.sandbox import extract_final_answer, extract_python_blocks, run_python_sandbox


class _ScriptedBackend(LLMBackend):
    """テスト用の応答スクリプトを順に返すモックバックエンド."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 42,
        enable_thinking: bool = False,
        on_piece: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        self.calls.append([dict(m) for m in messages])
        text = self.responses.pop(0) if self.responses else ""
        if on_piece:
            on_piece(text)
        return GenerationResult(text=text, elapsed_s=0.01, tokens=len(text))


def test_sandbox_extract_and_execute() -> None:
    reply = "方針を説明します。\n```python\ndef add(a, b):\n    return a + b\nassert add(2, 3) == 5\nprint(add(10, 20))\n```\n#### 30"
    blocks = extract_python_blocks(reply)
    assert len(blocks) == 1
    assert extract_final_answer(reply) == "30"

    ok = run_python_sandbox(blocks[0], test_code="assert add(-1, 1) == 0")
    assert ok.passed is True
    assert "30" in ok.stdout

    ng = run_python_sandbox("def add(a, b):\n    return a - b", test_code="assert add(2, 3) == 5")
    assert ng.passed is False
    assert "AssertionError" in ng.stderr


def test_frontier_verify_self_correction_loop() -> None:
    """1回目バグ入りコード -> サンドボックスエラーフィードバック -> 2回目で自己修正して合格."""
    backend = _ScriptedBackend(
        [
            "```python\ndef square(x):\n    return x + x\n```\n#### buggy",
            "エラーを修正しました。\n```python\ndef square(x):\n    return x * x\n```\n#### 25",
        ]
    )
    engine = FrontierEngine(backend=backend)
    res = engine.solve_verify(
        question="square(x) を実装してください",
        test_code="assert square(5) == 25\nassert square(3) == 9",
        max_rounds=3,
    )
    assert res.verified is True
    assert res.candidates[0].rounds == 2
    assert res.final_extracted == "25"
    # 2回目の呼び出しに AssertionError のフィードバックが含まれていること
    assert "AssertionError" in backend.calls[1][-1]["content"]


def test_frontier_best_of_n_picks_verified_consensus() -> None:
    """Best-of-N: 失敗案を退け、テスト合格かつ多数決で一致する最良解を選出."""
    backend = _ScriptedBackend(
        [
            # 候補1: バグ入り (max_rounds=1 なので失敗)
            "```python\ndef f(x): return x + 1\n```\n#### 999",
            # 候補2: 合格 + 答え 42
            "```python\ndef f(x): return x * 2\n```\n#### 42",
            # 候補3: 合格 + 答え 42
            "```python\ndef f(x): return x + x\n```\n#### 42",
        ]
    )
    engine = FrontierEngine(backend=backend)
    res = engine.solve_best_of_n(
        question="2倍にする関数 f(x) を実装してください",
        n_candidates=3,
        test_code="assert f(21) == 42",
        max_rounds=1,
    )
    assert res.verified is True
    assert res.final_extracted == "42"
    assert len(res.candidates) == 3


def test_frontier_photon_research_search_turn_frame() -> None:
    """PHOTON + ARC 調査モード: _grep 実行 -> 新しい user ターンで結果返却 -> 行番号付き回答."""
    doc = "\n".join(
        [
            "記録001: 倉庫Aの照明を点検した。",
            "記録002: 非常口の前に段ボール箱が積まれていた。",
            "記録003: サーバー室の温度は22度だった。",
        ]
    )
    backend = _ScriptedBackend(
        [
            "_grep 非常口|段ボール",
            "根拠は [2] にあります。非常口の前に段ボール箱が積まれていました。\n#### 記録002",
        ]
    )
    engine = FrontierEngine(backend=backend)
    res = engine.solve_research(question="非常口が塞がれていた記録番号は？", document=doc)
    assert res.final_extracted == "記録002"
    assert any(t.get("event") == "search" and t.get("action") == "grep" for t in res.search_trace)
    # PHOTON 2026-12-11 知見: 検索結果は必ず新しい user メッセージとして渡されていること
    assert backend.calls[1][-1]["role"] == "user"
    assert "記録002" in backend.calls[1][-1]["content"]


def test_chatml_rendering() -> None:
    rendered = render_chatml([{"role": "user", "content": "hi"}], enable_thinking=False)
    assert "<|im_start|>user\nhi<|im_end|>" in rendered
    assert "<think>\n\n</think>" in rendered


def test_hard_benchmark_reference_solutions_all_pass() -> None:
    """12問の難問ベンチマーク自体のテストにバグがないことを参照実装で事前検算する."""
    from mini_llm.frontier.benchmark import HARD_BENCHMARK, verify_all_reference_solutions

    results = verify_all_reference_solutions()
    assert len(results) == len(HARD_BENCHMARK) == 12
    failures = [(pid, err) for pid, ok, err in results if not ok]
    assert not failures, f"参照実装が通らない問題があります: {failures}"


def test_adaptive_thinking_escalation() -> None:
    """1回目は non-thinking で高速試行し、失敗時のみ Round 2 で <think> モードへ昇格することを確認."""
    thinking_flags: list[bool] = []

    class _TrackingBackend(_ScriptedBackend):
        def generate(self, messages, max_tokens=1024, temperature=0.0, top_p=0.95, seed=42, enable_thinking=False, on_piece=None):
            thinking_flags.append(enable_thinking)
            return super().generate(messages, max_tokens, temperature, top_p, seed, enable_thinking, on_piece)

    backend = _TrackingBackend(
        [
            "```python\ndef f(x): return x + 1\n```",
            "```python\ndef f(x): return x * x\n```",
        ]
    )
    engine = FrontierEngine(backend=backend, enable_thinking=False)
    res = engine.solve_best_of_n(
        question="x^2 を返す関数 f(x)",
        n_candidates=2,
        test_code="assert f(5) == 25",
        max_rounds=2,
        early_stop_on_test=True,
        escalate_thinking=True,
    )
    assert res.verified is True
    assert thinking_flags == [False, True]
    assert res.candidates[0].used_thinking is True


def test_distill_pipeline_filters_only_verified(tmp_path) -> None:
    """自己蒸留データ生成がテスト合格トレースだけを JSONL に保存し、不合格を除外することを確認."""
    import json
    from mini_llm.frontier.benchmark import HARD_BENCHMARK
    from mini_llm.frontier.distill import build_synthetic_exact_tasks, generate_verified_traces

    ref_code = HARD_BENCHMARK[0].reference_solution
    synth = build_synthetic_exact_tasks(count=2, seed=42)
    backend = _ScriptedBackend(
        [
            f"```python\n{ref_code}\n```",  # code #1: PASS
            f"計算結果です。\n#### {synth[0]['answer']}",  # exact #1: PASS
            "間違えました。\n#### 999999",  # exact #2: REJECT
        ]
    )
    engine = FrontierEngine(backend=backend)
    out = tmp_path / "traces.jsonl"
    summary = generate_verified_traces(
        engine=engine,
        out_path=out,
        max_code_problems=1,
        synthetic_count=2,
        agent_task_count=0,
        n_candidates=1,
        max_rounds=1,
        escalate_thinking=False,
        seed=42,
    )
    assert summary["attempted"] == 3
    assert summary["verified"] == 2
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert all(r["verified"] is True for r in lines)


def test_frontier_solve_opus_synthesizes_edge_tests_and_verifies() -> None:
    """外部テスト未指定でも solve_opus が境界 assert を自動合成し、バグ修正まで完結することを検証."""
    backend = _ScriptedBackend(
        [
            # 1) 境界テスト合成
            "```python\nassert rev('') == ''\nassert rev('abc') == 'cba'\n```",
            # 2) 候補#1 Round1: バグ入り -> 合成テストで失敗
            "```python\ndef rev(s): return s\n```",
            # 3) 候補#1 Round2 (<think> 昇格): 修正して合格
            "```python\ndef rev(s): return s[::-1]\n```",
            # 4) 候補#2: 合格
            "```python\ndef rev(s): return ''.join(reversed(s))\n```",
        ]
    )
    engine = FrontierEngine(backend=backend)
    res = engine.solve_opus(question="文字列を逆順にする関数 rev(s) を実装してください", n_candidates=2, max_rounds=2)
    assert res.mode == "opus"
    assert res.verified is True
    assert any(c.rounds == 2 and c.used_thinking for c in res.candidates)
