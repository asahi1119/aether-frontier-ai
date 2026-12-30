"""Frontier v6 (ConstraintVerifier, DifferentialFuzzOracle, FrontierCouncil, Council UI) 単体テスト."""

from __future__ import annotations

from pathlib import Path

from mini_llm.frontier.agent import UniversalAgent
from mini_llm.frontier.backends import GenerationResult, LLMBackend
from mini_llm.frontier.council import FrontierCouncil, SpecialistPool, classify_task
from mini_llm.frontier.memory import MemoryStore
from mini_llm.frontier.server import list_available_models
from mini_llm.frontier.verifiers import ConstraintVerifier


class _ScriptedBackend(LLMBackend):
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 42,
        enable_thinking: bool = False,
        on_piece=None,
    ) -> GenerationResult:
        self.calls.append(messages)
        txt = self._responses.pop(0) if self._responses else ""
        if on_piece is not None and txt:
            on_piece(txt)
        return GenerationResult(text=txt, elapsed_s=0.01, tokens=max(1, len(txt) // 4))


def test_constraint_verifier_catches_and_passes_strict_specs() -> None:
    prompt_len = (
        "日本の四季について、**ちょうど 1 段落（改行なし）**、かつ **文字数が 60 文字以上 120 文字以内** で説明文を書いてください。\n"
        "必ず「桜」と「紅葉」の両方の単語を含めること。"
    )
    assert ConstraintVerifier.has_strict_constraints(prompt_len)

    bad = ConstraintVerifier.verify(prompt_len, "春は桜が咲きます。")
    assert not bad.passed
    assert any("文字数" in v for v in bad.violations)
    assert any("紅葉" in v for v in bad.violations)

    good_text = "日本の四季は移ろいが美しく、春には満開の桜が街を彩り、夏には鮮やかな新緑が広がり、秋には山々が深い紅葉に染まり、冬には静かな雪景色が訪れます。"
    good = ConstraintVerifier.verify(prompt_len, good_text)
    assert good.passed, good.violations

    prompt_json = (
        "以下の条件をすべて満たす JSON オブジェクト **のみ** を出力してください（コードブロック禁止）。\n"
        '- キーはちょうど 4 つ、かつトップレベルキーをアルファベット昇順に並べること: "checksum", "items", "project", "version"\n'
        '- "project" (文字列で "Aether")\n'
        '- "version" (整数で 6)\n'
        '- "items" (要素数ちょうど 3 のオブジェクト配列)'
    )
    bad_json = '{"checksum": 10, "items": [{"name":"a","score":5},{"name":"b","score":6},{"name":"c","score":7}], "project": "Aether", "version": 6}'
    rep_bad = ConstraintVerifier.verify(prompt_json, bad_json)
    assert not rep_bad.passed
    assert any("checksum" in v for v in rep_bad.violations)

    ok_json = '{"checksum": 18, "items": [{"name":"a","score":5},{"name":"b","score":6},{"name":"c","score":7}], "project": "Aether", "version": 6}'
    assert ConstraintVerifier.verify(prompt_json, ok_json).passed


def test_frontier_council_auto_repairs_constraints_and_routes() -> None:
    prompt = (
        "ローカルAIを使うメリットを日本語でちょうど 3 行の箇条書き（各行の先頭を `- ` にする）で書いてください。\n"
        "制約:\n"
        "1. 前置きや結びの文は一切書かず、`- ` で始まる行をちょうど 3 行だけ出力すること\n"
        "2. 出力全体にアルファベット（A-Z, a-z）を 1 文字も含めないこと\n"
    )
    assert classify_task(prompt) == "strict_spec"

    mock_jp = _ScriptedBackend(
        [
            "- ローカルAIはオフラインで動く\n- 課金不要で安心\n- 応答が速い",  # AI が含まれ違反!
            "- 手元の計算機で完結し秘密を守れる\n- 毎月の利用料を気にせず使える\n- 通信遅延がなく応答が速い",
        ]
    )
    mock_code = _ScriptedBackend(["```python\ndef add(a, b): return a + b\n```"])
    pool = SpecialistPool(injected={"llm-jp-4.2": mock_jp, "aether-9b": mock_code})
    council = FrontierCouncil(pool)

    tr = council.solve(prompt)
    assert tr.task_kind == "strict_spec"
    assert tr.verified
    assert tr.rounds == 2
    assert "llm-jp-4.2" in tr.models_used
    assert "AI" not in tr.answer


def test_frontier_council_blind_fuzz_repairs_buggy_code() -> None:
    prompt = "2数の積を返す Python 関数 `def mul(a: int, b: int) -> int` を実装してください。"
    assert classify_task(prompt) == "code_swe"

    mock_aether = _ScriptedBackend(
        [
            "```python\ndef mul(a: int, b: int) -> int:\n    return a + b\n```",  # わざとバグ実装
            "```python\nassert mul(3, 4) == 12\nassert mul(0, 5) == 0\nprint('FUZZ_ORACLE_OK')\n```",  # ファズ合成
            "```python\ndef mul(a: int, b: int) -> int:\n    return a * b\n```",  # 自動修復版!
        ]
    )
    pool = SpecialistPool(injected={"aether-9b": mock_aether})
    council = FrontierCouncil(pool, enable_cross_model_escalation=False)

    tr = council.solve(prompt, use_fuzz_oracle=True)
    assert tr.task_kind == "code_swe"
    assert tr.verified
    assert tr.rounds == 2
    assert "return a * b" in tr.answer


def test_universal_agent_runs_v6_constraint_gate(tmp_path: Path) -> None:
    prompt = (
        "果物3種のデータを CSV 形式だけで出力してください（コードブロック禁止）。\n"
        "- 1行目のヘッダは必ず `name,price,color`\n"
        "- 2〜4行目はデータ行（合計ちょうど 4 行、各行カンマちょうど 2 個、price 列は正の整数）"
    )
    backend = _ScriptedBackend(
        [
            "```csv\nname,price,color\napple,100,red\nbanana,80,yellow\ngrape,200,purple\n```",
            "name,price,color\napple,100,red\nbanana,80,yellow\ngrape,200,purple",
        ]
    )
    agent = UniversalAgent(backend=backend, memory_store=MemoryStore(tmp_path / "mem.json"))
    events = list(agent.stream_turn(history=[], user_message=prompt, thinking_mode="fast", enable_web=False))
    tool_names = [e["name"] for e in events if e.get("type") == "tool_call"]
    assert "v6_constraint_verify" in tool_names
    done = [e for e in events if e.get("type") == "done"][-1]
    assert "```" not in done["answer"]
    assert done["answer"].splitlines()[0] == "name,price,color"


def test_server_detects_frontier_v6_council_model(tmp_path: Path) -> None:
    ckpt = tmp_path / "checkpoints"
    (ckpt / "Aether-Qwen3.5-9B-v1" / "gguf").mkdir(parents=True)
    (ckpt / "Aether-Qwen3.5-9B-v1" / "gguf" / "Qwen3.5-9B-Q4_K_M.gguf").write_bytes(b"1234")
    (ckpt / "LLM-jp-4.2-8B-thinking" / "gguf").mkdir(parents=True)
    (ckpt / "LLM-jp-4.2-8B-thinking" / "gguf" / "llm-jp-4.2-8b-thinking-Q4_K_M.gguf").write_bytes(b"5678")

    models = list_available_models(tmp_path)
    ids = [m["id"] for m in models]
    assert "frontier-v6-council" in ids
    assert ids[0] == "frontier-v6-council"


def test_1bit_sign_lora_pack_and_exact_roundtrip(tmp_path: Path) -> None:
    import torch
    from mini_llm.surgery.surgical_lora_v63 import pack_sign_lora_1bit, unpack_sign_lora_1bit

    torch.manual_seed(0)
    sd = {
        "layer.0.lora_A.weight": torch.randn(16, 256, dtype=torch.float16),
        "layer.0.lora_B.weight": torch.randn(256, 16, dtype=torch.float16),
    }
    out = tmp_path / "test.aether1b"
    info = pack_sign_lora_1bit(sd, out)
    assert info["compression_ratio"] >= 10.0
    restored = unpack_sign_lora_1bit(out)
    assert set(restored.keys()) == set(sd.keys())
    for k, orig in sd.items():
        tf = orig.float()
        rms = float(torch.sqrt(torch.mean(tf * tf)).item())
        exp = torch.where(tf >= 0, torch.full_like(tf, rms), torch.full_like(tf, -rms)).half()
        assert torch.allclose(restored[k].half(), exp, atol=1e-4)


def test_api_contract_verifier_catches_missing_function_name() -> None:
    from mini_llm.frontier.verifiers import extract_api_contract, verify_api_contract

    prompt = "正規表現判定関数 `def regex_fullmatch(pattern: str, text: str) -> bool` を実装してください。"
    assert extract_api_contract(prompt) == ["regex_fullmatch"]
    errs = verify_api_contract("def match_regex(p, t):\n    return True\n", prompt)
    assert errs and "regex_fullmatch" in errs[0]
    assert verify_api_contract("def regex_fullmatch(p, t):\n    return True\n", prompt) == []


def test_v63_outsider_critic_catches_35b_bug_and_repairs() -> None:
    prompt = (
        "SQL の WHERE パーサ関数 `def filter_rows(rows: list[dict], where_clause: str) -> list[dict]` を実装してください。\n"
        "- SQL 3値論理（NOT UNKNOWN = UNKNOWN）に対応すること"
    )
    mock_outsider_8b = _ScriptedBackend(
        [
            "```python\nassert filter_rows([{'a': None}, {'a': 1}], 'NOT a = 1') == []\nprint('FUZZ_ORACLE_OK')\n```",
        ]
    )
    mock_giant_35b = _ScriptedBackend(
        [
            # r1: 3値論理を誤って None を返してしまうバグ実装
            "```python\ndef filter_rows(rows, where_clause):\n    return [r for r in rows if r['a'] != 1]\n```",
            # r2: 異系統 8B Critic の失敗トレースバックを受けて修正！
            "```python\ndef filter_rows(rows, where_clause):\n    return [r for r in rows if r['a'] is not None and r['a'] != 1]\n```",
        ]
    )
    pool = SpecialistPool(injected={"llm-jp-4.2": mock_outsider_8b, "qwen-35b-moe": mock_giant_35b})
    council = FrontierCouncil(pool, enable_cross_model_escalation=False, enable_outsider_critic=True)

    tr = council.solve(prompt, use_fuzz_oracle=True)
    assert tr.verified
    assert tr.rounds == 2
    assert "critic:llm-jp-4.2" in tr.models_used
    assert "qwen-35b-moe" in tr.models_used
    assert "is not None" in tr.answer


def test_swe_fuzz_coverage_detects_unreached_branch_and_catches_bug() -> None:
    from mini_llm.frontier.sandbox import measure_code_coverage

    code = (
        "def classify_num(x: int) -> str:\n"
        "    if x > 0:\n"
        "        return 'pos'\n"
        "    elif x < 0:\n"
        "        return 'pos'  # BUG: 負数分岐にバグが潜んでいる！\n"
        "    return 'zero'\n"
    )
    weak_test = "assert classify_num(5) == 'pos'\n"
    cov = measure_code_coverage(code, weak_test)
    assert cov.passed
    assert cov.coverage_pct < 70.0
    assert any("return 'pos'" in txt or "x < 0" in txt or "return 'zero'" in txt for _, txt in cov.uncovered_lines)

    # Council の SWE-Fuzz ループが未到達分岐テストを合成し、隠れバグを検出→修復できることを検証
    prompt = "整数の符号を判定する関数 `def classify_num(x: int) -> str` を実装してください。"
    mock_solver = _ScriptedBackend(
        [
            f"```python\n{code}```",  # r1: 負数分岐にバグあり
            f"```python\n{weak_test}```",  # 初期ファズ: 正数しか試さず通過してしまう！
            "```python\nassert classify_num(-3) == 'neg'\nassert classify_num(0) == 'zero'\n```",  # SWE-Fuzz 狙い撃ちテスト!
            "```python\ndef classify_num(x: int) -> str:\n    if x > 0:\n        return 'pos'\n    elif x < 0:\n        return 'neg'\n    return 'zero'\n```",  # 自動修復!
        ]
    )
    pool = SpecialistPool(injected={"aether-9b": mock_solver})
    council = FrontierCouncil(pool, enable_cross_model_escalation=False, enable_outsider_critic=False, enable_swe_fuzz=True)
    tr = council.solve(prompt, use_fuzz_oracle=True)
    assert tr.verified
    assert "swe_fuzz_bug_repaired!" in tr.notes
    assert "return 'neg'" in tr.answer


def test_sandbox_auto_invokes_uncalled_test_functions() -> None:
    from mini_llm.frontier.sandbox import measure_code_coverage, run_python_sandbox

    sol = "def square(n: int) -> int:\n    return n + 1  # BUG\n"
    # def test_square() を定義しただけで呼び忘れた「空振りテスト」でも自動実行してバグを検出する！
    uncalled_test = "def test_square():\n    assert square(3) == 9\n"
    sbx = run_python_sandbox(sol, test_code=uncalled_test)
    assert not sbx.passed
    assert "AssertionError" in sbx.stderr

    good_sol = "def square(n: int) -> int:\n    return n * n\n"
    cov = measure_code_coverage(good_sol, uncalled_test)
    assert cov.passed
    assert cov.coverage_pct == 100.0


def test_council_ignores_code_snippets_inside_think_and_falls_back() -> None:
    prompt = "関数 `def target_fn(x: int) -> int` を実装してください。"
    mock_35b = _ScriptedBackend(
        [
            # Thinking ON が途中打ち切りで </think> 以降が空（<think> 内にヘルパー断片だけがある罠！）
            "<think>\nLet's sketch helper:\n```python\ndef helper_only():\n    return 1\n```\nstill thinking...",
            # No-Think フォールバックが完全な target_fn を出力！
            "```python\ndef target_fn(x: int) -> int:\n    return x * 2\n```",
            "```python\nassert target_fn(4) == 8\n```",
        ]
    )
    pool = SpecialistPool(injected={"qwen-35b-moe": mock_35b})
    council = FrontierCouncil(pool, enable_cross_model_escalation=False, enable_outsider_critic=False, enable_swe_fuzz=False)
    code, _ = council._generate_code_with_fallback(
        backend=mock_35b,
        messages=[{"role": "user", "content": prompt}],
        use_think=True,
        seed=42,
    )
    assert "def target_fn" in code
    assert "helper_only" not in code


def test_v65_extract_python_blocks_rescues_unclosed_fence_and_raw_code() -> None:
    from mini_llm.frontier.sandbox import extract_python_blocks

    # トークン上限で閉じフェンス ``` が途切れたが AST 的に有効なコード
    unclosed = "```python\ndef add_one(x: int) -> int:\n    return x + 1\n"
    blks = extract_python_blocks(unclosed)
    assert len(blks) == 1 and "def add_one" in blks[0]

    # フェンスなしの生 Python 関数定義
    raw = "def mul_two(x: int) -> int:\n    return x * 2\n"
    blks2 = extract_python_blocks(raw)
    assert len(blks2) == 1 and "def mul_two" in blks2[0]


def test_v65_spec_bullets_and_outsider_critic_thinking_fallback() -> None:
    from mini_llm.frontier.verifiers import DifferentialFuzzOracle, extract_spec_bullets

    prompt = (
        "関数 `def parse_expr(s: str) -> int` を実装してください。\n"
        "- 空文字列では ValueError を送出すること\n"
        "- 括弧のネストと単項マイナスに対応すること\n"
        "- ゼロ除算は ValueError とすること\n"
    )
    bullets = extract_spec_bullets(prompt)
    assert len(bullets) == 3
    assert any("ValueError" in b for b in bullets)

    # Thinking ON が <think> 内でトークン枯渇して空を返しても、自動で No-Think にフォールバックしてテストを合成する！
    mock_critic = _ScriptedBackend(
        [
            "<think>\nLet me analyze all edge cases thoroughly...",
            "```python\nassert parse_expr('1+2') == 3\nprint('FUZZ_ORACLE_OK')\n```",
        ]
    )
    oracle = DifferentialFuzzOracle()
    fuzz = oracle.synthesize_fuzz_suite(
        critic_backend=mock_critic,
        problem_prompt=prompt,
        candidate_code="",
        enable_thinking=True,
        seed=777,
        outsider_mode=True,
    )
    assert "assert parse_expr('1+2') == 3" in fuzz
    assert len(mock_critic.calls) == 2
    assert "[S1]" in mock_critic.calls[0][1]["content"]


def test_v65_traceback_context_and_granular_assertion_scoring() -> None:
    from mini_llm.frontier.sandbox import run_python_sandbox
    from mini_llm.frontier.verifiers import extract_failing_test_context, score_fuzz_assertions

    cand = "def safe_div(a: int, b: int) -> int:\n    return a // b\n"
    fuzz = (
        "assert safe_div(6, 2) == 3\n"
        "assert safe_div(7, 2) == 3\n"
        "assert safe_div(6, 2) == 999\n"
        "assert safe_div(10, 5) == 2\n"
    )
    sbx = run_python_sandbox(cand, test_code=fuzz)
    assert not sbx.passed
    ctx = extract_failing_test_context(cand, fuzz, sbx.stderr)
    assert "assert safe_div(6, 2) == 999" in ctx
    assert ">>>" in ctx

    passed, total, summary = score_fuzz_assertions(cand, fuzz)
    assert passed == 3 and total == 4
    assert "999" in summary


def test_v65_repair_receives_exact_failing_assertion_and_keeps_best_score() -> None:
    prompt = (
        "パーサ関数 `def eval_flag(x: int) -> int` を実装してください。\n"
        "- 負数には 0 を返すこと\n"
        "- 正数には 2 倍を返すこと\n"
    )
    fuzz_suite = (
        "```python\n"
        "assert eval_flag(3) == 6\n"
        "assert eval_flag(0) == 0\n"
        "assert eval_flag(-5) == 0\n"
        "```"
    )
    mock_solver = _ScriptedBackend(
        [
            # r1: 正数OK・0 OK・負数NG (2/3)
            "```python\ndef eval_flag(x: int) -> int:\n    return x * 2\n```",
            fuzz_suite,
            # r2: 改悪してしまう (1/3) -> best_rank で上書きされないこと！
            "```python\ndef eval_flag(x: int) -> int:\n    return 0\n```",
            # r3: 全通過 (3/3)!
            "```python\ndef eval_flag(x: int) -> int:\n    return 0 if x <= 0 else x * 2\n```",
        ]
    )
    pool = SpecialistPool(injected={"aether-9b": mock_solver})
    council = FrontierCouncil(
        pool,
        enable_cross_model_escalation=False,
        enable_outsider_critic=False,
        enable_swe_fuzz=False,
    )
    tr = council.solve(prompt, use_fuzz_oracle=True)
    assert tr.verified
    assert tr.rounds == 3
    # r2 の修復プロンプトに exact な失敗アサーション行が含まれていることを確認
    repair_user_msg = mock_solver.calls[2][-1]["content"]
    assert "assert eval_flag(-5) == 0" in repair_user_msg
    assert "2/3" in repair_user_msg


def test_v651_sanitizes_syntax_broken_critic_and_quarantines_test_bugs() -> None:
    from mini_llm.frontier.verifiers import _extract_fuzz_from_text, quarantine_broken_fuzz

    # 1. Outsider Critic の構文壊れテスト行（閉じ括弧不一致）を自動除去して有効アサーションを救出する
    broken_critic_out = (
        "```python\n"
        "assert add_pair(1, 2) == 3\n"
        "assert add_pair(3, 4] == 7\n"
        "assert add_pair(0, 0) == 0\n"
        "```"
    )
    cleaned = _extract_fuzz_from_text(broken_critic_out)
    assert "assert add_pair(1, 2) == 3" in cleaned
    assert "assert add_pair(0, 0) == 0" in cleaned
    assert "3, 4]" not in cleaned

    # 2. テスト側自身の UnboundLocalError / NameError は隔離され、35B の正解実装を壊さない！
    prompt = "SQL パーサ関数 `def add_pair(a: int, b: int) -> int` を実装してください。\n- 負数も扱うこと"
    mock_poisoned_8b = _ScriptedBackend(
        [
            (
                "```python\n"
                "def test_buggy_critic():\n"
                "    x = dt + 1\n"
                "    dt = 2\n"
                "    assert add_pair(x, dt) == 5\n"
                "assert add_pair(2, 3) == 5\n"
                "```"
            )
        ]
    )
    mock_good_35b = _ScriptedBackend(
        [
            "```python\ndef add_pair(a: int, b: int) -> int:\n    return a + b\n```",
        ]
    )
    pool = SpecialistPool(injected={"llm-jp-4.2": mock_poisoned_8b, "qwen-35b-moe": mock_good_35b})
    council = FrontierCouncil(
        pool,
        enable_cross_model_escalation=False,
        enable_outsider_critic=True,
        enable_swe_fuzz=False,
    )
    tr = council.solve(prompt, use_fuzz_oracle=True)
    assert tr.verified
    assert tr.rounds == 1
    assert any("quarantined_test_bug:UnboundLocalError" in n for n in tr.notes)

    # 3. 候補コード自身のバグ（実装側の NameError）は絶対に隔離しないことを検証
    cand_bug = "def add_pair(a, b):\n    return undefined_var + a + b\n"
    good_fuzz = "assert add_pair(1, 2) == 3\n"
    from mini_llm.frontier.sandbox import run_python_sandbox

    sbx = run_python_sandbox(cand_bug, test_code=good_fuzz)
    kept_fuzz, note = quarantine_broken_fuzz(cand_bug, good_fuzz, required_apis=["add_pair"], stderr=sbx.stderr)
    assert note is None
    assert kept_fuzz == good_fuzz





