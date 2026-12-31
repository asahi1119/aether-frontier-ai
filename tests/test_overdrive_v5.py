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
    assert seen_thinking == [False, True]

