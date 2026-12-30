"""Frontier v6.6 合意選抜器のテスト."""

from __future__ import annotations

from mini_llm.frontier.consensus import count_asserts, run_check_vector, select_by_consensus

GOOD = "def f(x):\n    return abs(x)\n"
BAD = "def f(x):\n    return x\n"
PAD = "\n" + "\n".join(f"assert f({k}) == {k}" for k in range(10, 18))  # assert 件数の下限を満たすための自明な検査


def test_vector_splits_asserts_inside_test_functions() -> None:
    suite = (
        "import math\n"
        "def helper(v):\n    return f(v)\n"
        "def test_a():\n    k = 2\n    assert helper(k) == 2\n    assert f(-1) == 1\n    assert f(0) == 0\n"
        "assert f(5) == 5\n"
        "test_a()\n"
    )
    v = run_check_vector(BAD, [suite])
    assert len(v.results) == 4
    assert sum(v.results.values()) == 3
    assert [v.sources[k] for k, ok in v.results.items() if not ok] == ["assert f(-1) == 1"]


def test_wrong_critic_assertion_does_not_become_repair_evidence() -> None:
    # 2 行目は Critic の期待値が誤り。正しい候補も落とすので suspect に隔離される
    suite = "assert f(-3) == 3\nassert f(-4) == -40\nassert f(2) == 2\n"
    vecs = [run_check_vector(c, [suite]) for c in (BAD, GOOD, GOOD)]
    res = select_by_consensus(vecs)
    assert res.best == 1
    assert {vecs[0].sources[c] for c in res.suspect} == {"assert f(-4) == -40"}
    assert res.supported_failures(1) == []
    assert [vecs[0].sources[c] for c in res.supported_failures(0)] == ["assert f(-3) == 3"]


def test_hang_keeps_partial_results_and_crash_is_not_selected() -> None:
    hang = "def f(x):\n    while x == 9:\n        pass\n    return x\n"
    suite = "assert f(1) == 1\nassert f(9) == 9\n"
    v = run_check_vector(hang, [suite], timeout_s=2.0)
    assert v.timed_out and list(v.results.values()) == [True, False]
    broken = run_check_vector("def f(:\n", [suite])
    assert broken.fatal
    assert select_by_consensus([broken, v]).best == 1


def test_council_consensus_ignores_wrong_critic_and_repairs_only_on_supported_evidence() -> None:
    from mini_llm.frontier.backends import GenerationResult, LLMBackend
    from mini_llm.frontier.council import FrontierCouncil, SpecialistPool

    class Scripted(LLMBackend):
        def __init__(self, responses: list[str]) -> None:
            self.responses, self.calls = list(responses), []

        def generate(self, messages, max_tokens=1024, temperature=0.0, top_p=0.95, seed=42,
                     enable_thinking=False, on_piece=None) -> GenerationResult:
            self.calls.append(messages)
            return GenerationResult(text=self.responses.pop(0), elapsed_s=0.01, tokens=1)

    def block(code: str) -> str:
        return f"```python\n{code}\n```"

    prompt = "式パーサ関数 `def f(x: int) -> int` を実装してください。\n- 絶対値を返すこと"
    critic = Scripted([block("assert f(-4) == -40\nassert f(3) == 3" + PAD)])  # 1 行目は誤った期待値
    good = Scripted([block("assert f(-3) == 3\nassert f(0) == 0" + PAD), block(BAD), block(GOOD), block(GOOD), block(GOOD)])
    council = FrontierCouncil(SpecialistPool(injected={"llm-jp-4.2": critic, "qwen-35b-moe": good}), consensus_k=3)
    tr = council.solve(prompt)
    assert "abs(x)" in tr.answer and tr.verified and tr.rounds == 1
    assert any("suspect=1" in n for n in tr.notes)
    assert [c["stage"] for c in tr.candidates] == ["think0", "think1", "think2", "nothink"]

    # 誤実装が多数派でも、修復依頼には「別候補が満たした検査」だけが載る
    critic = Scripted([block("assert f(-4) == -40\nassert f(3) == 3" + PAD)])
    big = Scripted([block("assert f(-3) == 3\nassert f(0) == 0" + PAD), block(BAD), block(BAD), block(GOOD), block(BAD), block(GOOD)])
    council = FrontierCouncil(SpecialistPool(injected={"llm-jp-4.2": critic, "qwen-35b-moe": big}), consensus_k=3)
    tr = council.solve(prompt)
    ask = big.calls[-1][-1]["content"]
    assert "f(-3) == 3" in ask and "-40" not in ask
    assert "abs(x)" in tr.answer and tr.verified


def test_suite_cannot_shadow_target_and_unusual_runner_names_are_executed() -> None:
    # 実際に sql_where で起きた形: 対象をダミーで上書きし、run_tests() が呼ばれないまま終わる
    suite = (
        "def f(x):\n    return None\n"
        "def run_tests():\n"
        "    def ref(v):\n        return -v if v < 0 else v\n"
        "    assert f(-2) == ref(-2)\n    assert f(4) == 4\n"
    )
    v = run_check_vector(GOOD, [suite], protected=["f"])
    assert len(v.results) == 2 and all(v.results.values())
    assert sum(run_check_vector(BAD, [suite], protected=["f"]).results.values()) == 1
    guarded = "def main():\n    assert f(-1) == 1\nif __name__ == '__main__':\n    main()\n"
    assert run_check_vector(GOOD, [guarded]).passed


def test_failed_setup_does_not_leave_stale_values_behind() -> None:
    suite = "r = 5\nr = f(None)\nassert r == 5\nassert f(-7) == 7\n"
    v = run_check_vector(GOOD, [suite])
    assert list(v.results.values()) == [False, True]


def test_count_asserts_ignores_the_word_in_comments() -> None:
    assert count_asserts("# used only for assertions\nx = 1\n") == 0
    assert count_asserts("def t():\n    assert x\nassert y\n") == 2


def test_suite_without_enough_asserts_is_regenerated() -> None:
    from mini_llm.frontier.backends import GenerationResult, LLMBackend
    from mini_llm.frontier.council import FrontierCouncil, SpecialistPool

    class Scripted(LLMBackend):
        def __init__(self, responses: list[str]) -> None:
            self.responses, self.calls = list(responses), []

        def generate(self, messages, max_tokens=1024, temperature=0.0, top_p=0.95, seed=42,
                     enable_thinking=False, on_piece=None) -> GenerationResult:
            self.calls.append(messages[-1]["content"])
            return GenerationResult(text=self.responses.pop(0), elapsed_s=0.01, tokens=1)

    b = Scripted(["```python\n# assertions\ndef ref(x):\n    assert x\n    return x\n```", f"```python{PAD}\n```"])
    council = FrontierCouncil(SpecialistPool(injected={"qwen-35b-moe": b}), consensus_k=3)
    suite, note = council._synth_checks(b, "`def f(x: int) -> int` を実装", False, 1)
    assert note == "1->8" and count_asserts(suite) == 8
    assert "参照実装" in b.calls[1]
