"""Aether v5.0 Full Overdrive E2E テスト:
1. StrataOverdriveSolver (初稿バグ → 敵対的テスト検知 → Traceback 修復 → 通過 → 睡眠進化キュー自動記録)
2. SleepEvolutionEngine (非回帰サンドボックスゲート → 壊れた解を拒否・通過解のみ L3 S²-AdaptiveOrthoSlot 焼き込み)
3. Web サーバー v5.0 API (/api/cockpit/telemetry, /api/sleep-evolve/*, /api/overdrive/solve)
"""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from mini_llm.frontier.backends import GenerationResult, LLMBackend
from mini_llm.frontier.overdrive import StrataOverdriveSolver
from mini_llm.frontier.server import AppState, make_handler
from mini_llm.frontier.sleep_evolution import SleepEvolutionEngine


class _ScriptedRepairBackend(LLMBackend):
    """初稿はわざとバグコードを出し、敵対的テストを合成し、Traceback を受けたら正しく修復するモック."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, messages, **kwargs) -> GenerationResult:
        self.calls += 1
        sys_txt = messages[0].get("content", "")
        if "QA エンジニア" in sys_txt:
            # 敵対的テスト合成
            return GenerationResult(
                text="```python\nassert safe_div(10, 2) == 5\nassert safe_div(10, 0) == 0\n```",
                elapsed_s=0.01,
                tokens=10,
            )
        if "熟練デバッガ" in sys_txt:
            # Traceback を見てゼロ除算を修復
            assert "ZeroDivisionError" in messages[-1]["content"]
            return GenerationResult(
                text="```python\ndef safe_div(a, b):\n    return 0 if b == 0 else a // b\n```",
                elapsed_s=0.01,
                tokens=12,
            )
        # 初稿（ゼロ除算バグ入り）
        return GenerationResult(
            text="```python\ndef safe_div(a, b):\n    return a // b\n```",
            elapsed_s=0.01,
            tokens=10,
        )


def test_overdrive_repair_records_to_sleep_and_consolidates_into_l3(tmp_path: Path) -> None:
    """Overdrive 自己修復がバグ修正後に睡眠教訓へ記録し、SleepEvolutionEngine が非回帰検証→L3焼き込みまで完遂すること."""
    backend = _ScriptedRepairBackend()
    solver = StrataOverdriveSolver(backend, max_repairs=2, sleep_workspace=tmp_path)

    res = solver.solve("安全な整数除算 safe_div(a, b) を実装せよ（b==0 は 0 を返す）", problem_id="safe_div_bug")
    assert res.self_tests_passed is True
    assert res.repairs_used == 1
    assert res.recorded_to_sleep is True
    assert "b == 0" in res.code

    # 壊れた教訓も 1 件混ぜて、非回帰ゲートが壊れた教訓を弾き、通過教訓だけ焼き込むことを検証
    eng = SleepEvolutionEngine(tmp_path)
    eng.record_solved_lesson(
        problem_id="broken_lesson",
        question="壊れたコード",
        verified_code="def foo(): return 1",
        verification_tests="assert foo() == 999",
    )
    st_before = eng.get_status()
    assert st_before["pending_lessons"] == 2

    cycle = eng.run_sleep_cycle(mode="fast_session")
    assert cycle["ok"] is True
    assert cycle["verified"] == 1
    assert cycle["rejected"] == 1
    assert "broken_lesson" in cycle["rejected_ids"]
    assert cycle["collision_rate"] == 0.0
    assert Path(cycle["cartridge_path"]).is_file()

    st_after = eng.get_status()
    assert st_after["total_sleep_cycles"] == 1
    assert st_after["l3_trained_knowledge_count"] >= 1


def test_web_server_v5_cockpit_overdrive_and_sleep_evolve_apis(tmp_path: Path) -> None:
    """Web サーバーの /api/cockpit/telemetry, /api/overdrive/solve, /api/sleep-evolve/run が E2E で動作すること."""
    state = AppState(
        backend=_ScriptedRepairBackend(),
        backend_label="mock-overdrive",
        data_dir=tmp_path / "data" / "app",
    )
    state.workspace_root = tmp_path
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        # 1. GET /api/cockpit/telemetry
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/cockpit/telemetry", timeout=5) as resp:
            tel = json.loads(resp.read().decode("utf-8"))
            assert tel["version"] == "v5.0-overdrive"
            assert len(tel["theories"]) == 6

        # 2. POST /api/overdrive/solve (会話保存 + 睡眠教訓自動登録)
        req_od = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/overdrive/solve",
            data=json.dumps(
                {
                    "problem": "safe_div(a, b) を実装せよ",
                    "problem_id": "api_safe_div",
                    "save_to_conversation": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_od, timeout=10) as resp:
            od_body = json.loads(resp.read().decode("utf-8"))
            assert od_body["ok"] is True
            assert od_body["self_tests_passed"] is True
            assert od_body["recorded_to_sleep"] is True
            assert od_body["conversation_id"]

        # 3. POST /api/sleep-evolve/run
        req_sl = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/sleep-evolve/run",
            data=json.dumps({"mode": "fast_session"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_sl, timeout=10) as resp:
            sl_body = json.loads(resp.read().decode("utf-8"))
            assert sl_body["ok"] is True
            assert sl_body["verified"] == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_overdrive_single_process_batch_eval_and_test_quarantine() -> None:
    """単一サブプロセス JSON 一括評価と暗算ミス assert 自動隔離が正確に動作すること."""
    from mini_llm.frontier.overdrive import (
        _quarantine_miscomputed_asserts,
        _score_code_against_tests,
    )

    code_a = "def sq_plus(x):\n    return x * x + 1\n"
    code_b = "def sq_plus(x):\n    return (x ** 2) + 1\n"
    tests = [
        "assert sq_plus(0) == 1",
        "assert sq_plus(3) == 10",
        "assert sq_plus(4) == 999",  # 合成テスト側の暗算ミス
    ]
    ok, passed, total, err = _score_code_against_tests(code_a, tests)
    assert ok is False and passed == 2 and total == 3 and "assert sq_plus(4) == 999" in err

    kept, n_q = _quarantine_miscomputed_asserts(code_a, code_b, tests)
    assert n_q == 1
    assert len(kept) == 2
    ok2, passed2, total2, _ = _score_code_against_tests(code_a, kept)
    assert ok2 is True and passed2 == 2 and total2 == 2


def test_overdrive_adaptive_thinking_escalation() -> None:
    """初回修復 (r==1) は thinking=False で高速修復し、r>=2 のみ深思考を解禁すること."""
    seen_thinking: list[bool] = []

    class _EscalationBackend(LLMBackend):
        def generate(self, messages, **kwargs) -> GenerationResult:
            sys_txt = messages[0].get("content", "")
            if "QA エンジニア" in sys_txt:
                return GenerationResult(text="```python\nassert f(3) == 6\n```", elapsed_s=0.01, tokens=5)
            if "熟練デバッガ" in sys_txt:
                seen_thinking.append(bool(kwargs.get("enable_thinking", False)))
                if len(seen_thinking) == 1:
                    # 1 回目の修復はわざと外して 2 回目エスカレーションを起こす
                    return GenerationResult(text="```python\ndef f(x): return x + 1\n```", elapsed_s=0.01, tokens=5)
                return GenerationResult(text="```python\ndef f(x): return x * 2\n```", elapsed_s=0.01, tokens=5)
            return GenerationResult(text="```python\ndef f(x): return x\n```", elapsed_s=0.01, tokens=5)

    solver = StrataOverdriveSolver(_EscalationBackend(), max_repairs=2, adaptive_repair_thinking=True)
    res = solver.solve("f(x) = 2x を実装せよ", external_test="assert f(3) == 6", use_external_as_oracle=True)
    assert res.self_tests_passed is True
    assert res.verdict == "PASS"
    assert seen_thinking == [False, True]


def test_overdrive_prevents_self_deception_handles_multiline_and_single_eval(tmp_path: Path) -> None:
    """同一コードの誤隔離禁止・assert 0 件の NO_TESTS 判定・複数行テスト・副作用 1 回評価・隔離時の睡眠登録禁止を検証."""
    from mini_llm.frontier.overdrive import (
        _batch_eval_asserts_single_process,
        _extract_clean_assert_lines,
        _quarantine_miscomputed_asserts,
    )

    # 1. 同一コード (空白違いのみ) では正しい assert を隔離しない
    bad_a = "def dbl(x):\n    return x\n"
    bad_b = "def dbl(x):\n    # comment\n    return x\n"
    kept, n_q = _quarantine_miscomputed_asserts(bad_a, bad_b, ["assert dbl(3) == 6"])
    assert n_q == 0 and len(kept) == 1

    # 2. assert 0 件は NO_TESTS で不合格
    rep0 = _batch_eval_asserts_single_process("def f(): return 1", ["x = f()"])
    assert rep0["all_ok"] is False and rep0["verdict"] == "NO_TESTS"

    # 3. 複数行 for / 括弧 assert が AST 文単位で正常実行される
    multi = "```python\nfor i in range(3):\n    assert dbl(i) == i * 2\nassert (\n    dbl(4) == 8\n)\n```"
    stmts = _extract_clean_assert_lines(multi)
    assert len(stmts) == 2
    rep_m = _batch_eval_asserts_single_process("def dbl(x):\n    return x * 2\n", stmts)
    assert rep_m["all_ok"] is True and rep_m["verdict"] == "PASS"

    # 4. 副作用関数が capture_values=True でも二重評価されない
    stateful = "calls = 0\ndef tick():\n    global calls\n    calls += 1\n    return calls\n"
    rep_sf = _batch_eval_asserts_single_process(
        stateful,
        ["assert tick() == 999", "assert calls == 1"],
        capture_values=True,
    )
    assert rep_sf["per_line"][0]["val"] == "1"
    assert rep_sf["per_line"][1]["ok"] is True

    # 5. 異なるコードで隔離が起きて見かけ全通過になっても verdict=INCONCLUSIVE かつ睡眠学習へ登録しない
    class _QuarantineBackend(LLMBackend):
        def generate(self, messages, **kwargs) -> GenerationResult:
            sys_txt = messages[0].get("content", "")
            if "QA エンジニア" in sys_txt:
                return GenerationResult(text="```python\nassert f(1) == 2\nassert f(2) == 999\n```", elapsed_s=0.01, tokens=5)
            if "熟練デバッガ" in sys_txt:
                return GenerationResult(text="```python\ndef f(x):\n    return x + x\n```", elapsed_s=0.01, tokens=5)
            return GenerationResult(text="```python\ndef f(x):\n    return x * 2\n```", elapsed_s=0.01, tokens=5)

    solver = StrataOverdriveSolver(_QuarantineBackend(), max_repairs=1, sleep_workspace=tmp_path)
    res_q = solver.solve("f(x) = 2x を実装せよ", problem_id="quarantine_guard")
    assert res_q.quarantined_count == 1
    assert res_q.verdict == "INCONCLUSIVE"
    assert res_q.recorded_to_sleep is False


def test_overdrive_recalls_verified_sleep_lessons_and_server_lan_guard(tmp_path: Path, monkeypatch) -> None:
    """Overdrive が検証・統合済みの睡眠教訓だけを自動想起し、Web サーバーが非ローカル無認証 POST を 403 遮断すること."""
    # 1. 睡眠教訓を 1 件統合し、別件の未学習キューは混入しないことを確認
    eng = SleepEvolutionEngine(tmp_path)
    eng.record_solved_lesson(
        problem_id="parse_expr_rule",
        question="parse_expr で負数のゼロ方向切り捨て除算 int(a / b) を使う",
        verified_code="def trunc_div(a, b): return int(a / b)",
        verification_tests="assert trunc_div(-7, 2) == -3",
    )
    cyc = eng.run_sleep_cycle(mode="fast_session")
    assert cyc["ok"] is True and cyc["simulation_mode"] is True

    # 未学習キューを直接 1 件追加（これは検索に混入してはいけない）
    q_path = tmp_path / "data" / "app" / "continual_queue.jsonl"
    q_path.write_text(
        json.dumps({"q": "parse_expr 未学習ダミー", "a": "UNVERIFIED_SECRET_XYZ", "label": "pending"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    seen_repair_prompts: list[str] = []

    class _RecallCheckBackend(LLMBackend):
        def generate(self, messages, **kwargs) -> GenerationResult:
            sys_txt = messages[0].get("content", "")
            if "QA エンジニア" in sys_txt:
                return GenerationResult(text="```python\nassert trunc_div(-7, 2) == -3\n```", elapsed_s=0.01, tokens=5)
            if "熟練デバッガ" in sys_txt:
                seen_repair_prompts.append(messages[-1]["content"])
                return GenerationResult(text="```python\ndef trunc_div(a, b): return int(a / b)\n```", elapsed_s=0.01, tokens=5)
            return GenerationResult(text="```python\ndef trunc_div(a, b): return a // b\n```", elapsed_s=0.01, tokens=5)

    solver = StrataOverdriveSolver(_RecallCheckBackend(), max_repairs=1, sleep_workspace=tmp_path)
    res = solver.solve("parse_expr 用の負数ゼロ方向切り捨て除算 trunc_div(a, b) を実装せよ", problem_id="recall_test")
    assert res.verdict == "PASS"
    assert res.recalled_lessons >= 1
    assert seen_repair_prompts and "int(a / b)" in seen_repair_prompts[0]
    assert "UNVERIFIED_SECRET_XYZ" not in seen_repair_prompts[0]

    # 2. 非ローカル IP からの無認証 POST /api/overdrive/solve が 403 遮断され、トークン付きで許可されること
    state = AppState(backend=_ScriptedRepairBackend(), backend_label="mock", data_dir=tmp_path / "app")
    state.workspace_root = tmp_path
    handler_cls = make_handler(state)

    class _FakeHandler(handler_cls):
        def __init__(self, ip: str, headers: dict[str, str]):
            self.client_address = (ip, 50000)
            self.headers = headers

    monkeypatch.delenv("AETHER_API_TOKEN", raising=False)
    assert _FakeHandler("127.0.0.1", {})._is_remote_sensitive_blocked("/api/overdrive/solve") is False
    assert _FakeHandler("192.168.1.50", {})._is_remote_sensitive_blocked("/api/overdrive/solve") is True

    monkeypatch.setenv("AETHER_API_TOKEN", "secret-token-123")
    assert _FakeHandler("192.168.1.50", {"Authorization": "Bearer wrong"})._is_remote_sensitive_blocked("/api/overdrive/solve") is True
    assert _FakeHandler("192.168.1.50", {"Authorization": "Bearer secret-token-123"})._is_remote_sensitive_blocked("/api/overdrive/solve") is False


