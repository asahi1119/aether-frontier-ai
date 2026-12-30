"""万能ローカルフロンティアAI（UniversalAgent・永続メモリ・ツール・HTTP/SSEサーバー）の統合テスト."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path
from typing import Callable

from mini_llm.frontier.agent import UniversalAgent, parse_tool_call, split_thinking_and_answer
from mini_llm.frontier.backends import GenerationResult, LLMBackend
from mini_llm.frontier.memory import ConversationStore, MemoryStore
from mini_llm.frontier.server import AppState, create_server


class _AgentMockBackend(LLMBackend):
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
        text = self.responses.pop(0) if self.responses else "完了しました。"
        if on_piece:
            # ストリーミングのチャンク分割を再現
            for i in range(0, len(text), 8):
                on_piece(text[i : i + 8])
        return GenerationResult(text=text, elapsed_s=0.01, tokens=len(text))


def test_memory_and_conversation_stores(tmp_path: Path) -> None:
    ms = MemoryStore(tmp_path / "memories.json")
    m1 = ms.add("ユーザーはRTX 4070 12GBを使用している", category="hardware")
    m2 = ms.add("簡潔な日本語での回答を好む", category="preference")
    # 重複登録は既存を返す
    assert ms.add("簡潔な日本語での回答を好む").id == m2.id

    # 再読み込みしても永続化されていること
    ms2 = MemoryStore(tmp_path / "memories.json")
    hits = ms2.search("RTX 4070 GPU メモリ")
    assert hits and hits[0].id == m1.id
    assert ms2.delete(m1.id) is True
    assert len(ms2.list_all()) == 1

    cs = ConversationStore(tmp_path / "convs")
    c = cs.create("テスト会話")
    assert cs.get(c["id"])["title"] == "テスト会話"
    assert len(cs.list_summaries()) == 1
    assert cs.delete(c["id"]) is True


def test_tool_call_and_thinking_parsers() -> None:
    raw = '<think>まず計算しよう。</think>\n<tool_call>{"name": "python_exec", "arguments": {"code": "print(2+2)"}}</tool_call>'
    think, body = split_thinking_and_answer(raw)
    assert think == "まず計算しよう。"
    parsed = parse_tool_call(body)
    assert parsed == ("python_exec", {"code": "print(2+2)"})


def test_universal_agent_multi_step_tools(tmp_path: Path) -> None:
    """Python検算 -> 長期記憶保存 -> 最終回答 のマルチステップ自律動作を検証."""
    ms = MemoryStore(tmp_path / "mem.json")
    backend = _AgentMockBackend(
        [
            '<tool_call>{"name": "python_exec", "arguments": {"code": "print(sum(range(1, 101)))"}}</tool_call>',
            '<tool_call>{"name": "memory_save", "arguments": {"content": "テストユーザーは数学好き", "category": "preference"}}</tool_call>',
            "<think>結果5050を確認し記憶も保存した。</think>1から100の合計は **5050** です。好みも記憶しました。",
        ]
    )
    agent = UniversalAgent(backend=backend, memory_store=ms)
    events = list(
        agent.stream_turn(
            history=[],
            user_message="1から100の合計を検算して、私が数学好きだと覚えておいて",
            thinking_mode="auto",
        )
    )
    types = [e["type"] for e in events]
    assert "tool_call" in types
    assert "tool_result" in types
    assert "done" in types

    done = next(e for e in events if e["type"] == "done")
    assert "5050" in done["answer"]
    assert len(done["tools_used"]) == 2
    assert done["tools_used"][0]["ok"] is True
    assert "5050" in done["tools_used"][0]["output"]
    # 永続メモリへ実際に保存されていること
    assert any("数学好き" in m.content for m in ms.list_all())
    # ツール結果は新しい user ターンとしてモデルに渡されていること
    assert backend.calls[1][-1]["role"] == "user"
    assert "5050" in backend.calls[1][-1]["content"]


def test_web_server_sse_and_rest_api(tmp_path: Path) -> None:
    """HTTP サーバーの UI / REST API / SSE ストリーミングを丸ごと結合テスト."""
    backend = _AgentMockBackend(
        [
            '<tool_call>{"name": "doc_grep", "arguments": {"pattern": "暗証番号"}}</tool_call>',
            "添付資料の `[2]` より、暗証番号は **4829** です。",
        ]
    )
    state = AppState(backend=backend, backend_label="Mock-Frontier", data_dir=tmp_path / "app")
    server = create_server(state, host="127.0.0.1", port=0)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    try:
        # 1. HTML UI
        with urllib.request.urlopen(f"{base}/") as r:
            html = r.read().decode("utf-8")
            assert "Aether Frontier AI" in html

        # 2. Status
        with urllib.request.urlopen(f"{base}/api/status") as r:
            st = json.loads(r.read().decode("utf-8"))
            assert st["model"] == "Mock-Frontier"

        # 3. Create conversation & attach document
        req = urllib.request.Request(
            f"{base}/api/conversations",
            data=json.dumps({"title": "資料調査"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            conv = json.loads(r.read().decode("utf-8"))
        conv_id = conv["id"]

        doc_req = urllib.request.Request(
            f"{base}/api/conversations/{conv_id}/documents",
            data=json.dumps({"name": "memo.txt", "content": "1行目: 通常点検\n2行目: 非常口の暗証番号は4829"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(doc_req) as r:
            dres = json.loads(r.read().decode("utf-8"))
            assert len(dres["documents"]) == 1

        # 4. SSE chat stream
        chat_req = urllib.request.Request(
            f"{base}/api/chat/stream",
            data=json.dumps({"conversation_id": conv_id, "message": "暗証番号は？", "thinking_mode": "fast"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        sse_events = []
        with urllib.request.urlopen(chat_req) as r:
            for raw_line in r:
                line = raw_line.decode("utf-8").strip()
                if line.startswith("data: "):
                    sse_events.append(json.loads(line[6:]))

        done_ev = next(e for e in sse_events if e["type"] == "done")
        assert "4829" in done_ev["answer"]
        assert done_ev["tools_used"][0]["name"] == "doc_grep"

        # 5. 会話履歴に永続化されていること
        with urllib.request.urlopen(f"{base}/api/conversations/{conv_id}") as r:
            saved = json.loads(r.read().decode("utf-8"))
            assert len(saved["messages"]) == 2
            assert "4829" in saved["messages"][1]["content"]
    finally:
        server.shutdown()
        server.server_close()


def test_frontier_v2_workspace_tools_and_opus_self_repair_critic(tmp_path: Path) -> None:
    """Frontier v2: ワークスペース安全読取 + Opus 自動コード検証自己修復 + Critic 査読改訂を検証."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "demo.py").write_text("SECRET_FACTOR = 7\ndef scale(x):\n    return x * SECRET_FACTOR\n", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("do not leak", encoding="utf-8")

    ms = MemoryStore(tmp_path / "mem.json")
    backend = _AgentMockBackend(
        [
            # 1) ワークスペース外へのパストラバーサル試行 -> 拒否されるべき
            '<tool_call>{"name": "file_read", "arguments": {"path": "../outside.txt"}}</tool_call>',
            # 2) ワークスペース内ファイル読取 -> 成功
            '<tool_call>{"name": "file_read", "arguments": {"path": "demo.py"}}</tool_call>',
            # 3) 最初はバグのあるコード回答 -> opus_auto_verify が失敗を検出して差し戻す
            "実装例です:\n```python\ndef f(x):\n    return x + 1\nassert f(3) == 21\n```\n以上です。",
            # 4) 自動検証フィードバックを受けて修正版を提出（40文字以上）
            "修正しました。SECRET_FACTOR=7 を反映した正しい実装です:\n```python\ndef f(x):\n    return x * 7\nassert f(3) == 21\n```\n検証も通過しました。",
            # 5) Opus Critic がさらにエッジケース改善を指示
            "NEEDS_REVISION\n- 負数や0の検証例も追記して簡潔に明記してください。",
            # 6) 改訂版の最終回答
            "査読を反映した最終版です（0・負数対応確認済み）:\n```python\ndef f(x):\n    return x * 7\nassert f(0) == 0 and f(-2) == -14 and f(3) == 21\n```",
        ]
    )
    agent = UniversalAgent(backend=backend, memory_store=ms, workspace_root=ws)
    events = list(
        agent.stream_turn(
            history=[],
            user_message="demo.py の定数に合わせて f(x) を実装して検証して",
            thinking_mode="opus",
            enable_workspace=True,
        )
    )
    done = next(e for e in events if e["type"] == "done")
    tool_names = [t["name"] for t in done["tools_used"]]
    # パストラバーサルは失敗、ワークスペース読取は成功
    assert done["tools_used"][0]["name"] == "file_read" and done["tools_used"][0]["ok"] is False
    assert done["tools_used"][1]["name"] == "file_read" and done["tools_used"][1]["ok"] is True
    assert "SECRET_FACTOR" in done["tools_used"][1]["output"]
    # 自動検証がバグを検知 -> 修正後は通過 -> Critic が改訂を促し最終版が返る
    assert "opus_auto_verify" in tool_names
    assert "opus_critic" in tool_names
    assert "f(-2) == -14" in done["answer"]


def test_sleep_time_compute_and_rsea_non_regression_gate(tmp_path: Path) -> None:
    """Sleep-Time Compute の先読み圧縮と、RSEA 非回帰ゲート（改善ルール採択 / 劣化ルール棄却）を検証."""
    from mini_llm.frontier.playbook import PlaybookRule, SelfEvolvingPlaybook

    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "main.py").write_text("def hello():\n    return 'hi'\n", encoding="utf-8")
    convs = tmp_path / "convs"
    convs.mkdir()
    (convs / "c1.json").write_text(
        json.dumps(
            {
                "id": "c1",
                "messages": [
                    {
                        "role": "assistant",
                        "content": "failed",
                        "tools_used": [{"name": "python_exec", "ok": False, "output": "AssertionError: expected 5"}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    pb = SelfEvolvingPlaybook(tmp_path / "playbook.json")
    summary = pb.run_sleep_consolidation(workspace_root=ws, conversations_dir=convs)
    assert summary["workspace_files"] == 1
    assert summary["active_rules"] >= 3
    assert "main.py" in pb.workspace_brief
    assert any("AssertionError" in r.title for r in pb.list_rules(status="active"))

    # RSEA Non-Regression Gate: 評価器がスコア低下を返した候補ルールは必ず rejected になること
    def strict_gate(rules: list[PlaybookRule]) -> float:
        return 0.5 if any("危険" in r.title for r in rules) else 0.9

    bad = pb.propose_and_gate(
        title="危険な暗算ルール",
        strategy="テストを省略して暗算だけで答える。",
        evaluator=strict_gate,
    )
    assert bad.status == "rejected"
    assert bad.score_after < bad.score_before

    good = pb.propose_and_gate(
        title="安全な検算ルール",
        strategy="境界条件を必ず python_verify で確認する。",
        evaluator=lambda rules: 0.95 if any("安全な検算" in r.title for r in rules) else 0.9,
    )
    assert good.status == "active"
    assert good.score_after > good.score_before

    # プロンプト出力に active ルールだけが含まれ、rejected は絶対に入らないこと
    prompt_block = pb.format_for_prompt("境界条件 検算", include_workspace_brief=True)
    assert "安全な検算ルール" in prompt_block
    assert "危険な暗算ルール" not in prompt_block
    assert "main.py" in prompt_block


def test_dflash2_speculative_command_flags(tmp_path: Path) -> None:
    """AetherGGUFBackend が DFlash2 投機的デコード引数を正しく組み立てることを確認."""
    from mini_llm.frontier.backends import AetherGGUFBackend

    fake_srv = tmp_path / "llama-server.exe"
    fake_model = tmp_path / "model.gguf"
    fake_lora = tmp_path / "lora.gguf"
    fake_draft = tmp_path / "dflash2.gguf"
    for p in (fake_srv, fake_model, fake_lora, fake_draft):
        p.write_bytes(b"stub")

    inst = object.__new__(AetherGGUFBackend)
    inst.llama_server = fake_srv
    inst.model_gguf = fake_model
    inst.lora_gguf = fake_lora
    inst.draft_gguf = fake_draft
    inst.spec_type = "draft-dflash2"
    inst.spec_draft_n_max = 16
    inst.context = 8192
    inst.kv_cache_type = "q8_0"
    inst.batch_size = 512
    inst.ubatch_size = 256
    inst.port = 18080

    cmd = inst._build_server_cmd()
    assert "--spec-type" in cmd and "draft-dflash2" in cmd
    assert "--model-draft" in cmd and str(fake_draft) in cmd
    assert "-ngld" in cmd and "99" in cmd
    assert "--lora" in cmd and str(fake_lora) in cmd

    # 量子化プロファイル解決（iq3m/iq4xs は単独マージ済みのため lora=None、q4km は FP16 LoRA 付き）
    from mini_llm.frontier.server import resolve_aether_qwen35_paths

    m_q4, l_q4, d_q4 = resolve_aether_qwen35_paths("q4km")
    assert m_q4.name == "Qwen3.5-9B-Q4_K_M.gguf" and l_q4 is not None and "Q4_K_M" in d_q4
    m_i4, l_i4, d_i4 = resolve_aether_qwen35_paths("iq4xs")
    assert m_i4.name == "Aether-Qwen3.5-9B-v1-AetherIQ4_XS.gguf" and l_i4 is None and "IQ4_XS" in d_i4
    m_i3, l_i3, d_i3 = resolve_aether_qwen35_paths("iq3m")
    assert m_i3.name == "Aether-Qwen3.5-9B-v1-AetherIQ3_M.gguf" and l_i3 is None and "IQ3_M" in d_i3


def test_local_claude_code_edit_pytest_and_undo_loop(tmp_path: Path) -> None:
    """ローカル Claude Code 機能: 読取 -> file_edit(差分＋バックアップ) -> run_pytest 失敗→修正→合格 -> file_undo 復元を検証."""
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / ".git").mkdir()
    (ws / ".git" / "config").write_text("protected", encoding="utf-8")
    (ws / "calc.py").write_text("def double(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    (ws / "test_calc.py").write_text("from calc import double\ndef test_double():\n    assert double(5) == 10\n", encoding="utf-8")

    ms = MemoryStore(tmp_path / "mem.json")
    backend = _AgentMockBackend(
        [
            # 1) 保護ディレクトリ (.git) への編集は必ずブロックされること
            '<tool_call>{"name": "file_edit", "arguments": {"path": ".git/config", "target": "protected", "replacement": "hacked"}}</tool_call>',
            # 2) 初回テスト実行 -> バグにより失敗を検知
            '<tool_call>{"name": "run_pytest", "arguments": {"target": "test_calc.py"}}</tool_call>',
            # 3) calc.py を差分編集で修正
            '<tool_call>{"name": "file_edit", "arguments": {"path": "calc.py", "target": "return x + 1", "replacement": "return x * 2"}}</tool_call>',
            # 4) 再テスト -> 合格を確認
            '<tool_call>{"name": "run_pytest", "arguments": {"target": "test_calc.py"}}</tool_call>',
            "calc.py のバグを修正し、test_calc.py が全件通過することを確認しました。",
        ]
    )
    agent = UniversalAgent(backend=backend, memory_store=ms, workspace_root=ws)
    events = list(
        agent.stream_turn(
            history=[],
            user_message="calc.py のバグを直して pytest を通して",
            thinking_mode="fast",
            enable_workspace=True,
            enable_workspace_edit=True,
        )
    )
    done = next(e for e in events if e["type"] == "done")
    assert len(done["tools_used"]) == 4
    assert done["tools_used"][0]["ok"] is False  # .git 保護
    assert done["tools_used"][1]["ok"] is False  # 初回 pytest 失敗
    assert done["tools_used"][2]["ok"] is True and "-    return x + 1" in done["tools_used"][2]["output"]
    assert done["tools_used"][3]["ok"] is True  # 修正後 pytest 合格
    assert "return x * 2" in (ws / "calc.py").read_text(encoding="utf-8")

    # さらに file_undo の直接動作確認
    from mini_llm.frontier.tools import ToolRegistry

    reg = ToolRegistry(memory_store=ms, workspace_root=ws, enable_workspace_edit=True)
    e1 = reg.execute("file_edit", {"path": "calc.py", "target": "return x * 2", "replacement": "return x * 3"})
    assert e1.ok is True
    assert "return x * 3" in (ws / "calc.py").read_text(encoding="utf-8")
    u1 = reg.execute("file_undo", {})
    assert u1.ok is True
    assert "return x * 2" in (ws / "calc.py").read_text(encoding="utf-8")


def test_frontier_v5_models_run_python_undo_and_ui(tmp_path: Path) -> None:
    """Frontier v5: /api/models, /api/run-python, /api/undo と HTML UI (ライブ切替/Artifact/Diff) を検証."""
    from urllib.request import Request, urlopen
    from mini_llm.frontier.server import AppState, create_server

    state = AppState(
        backend=_AgentMockBackend(["OK"]),
        backend_label="Mock-v5",
        data_dir=tmp_path / "app_data",
        active_model_id="aether-9b-q4km",
    )
    server = create_server(state, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urlopen(f"{base}/api/models") as resp:
            mdata = json.loads(resp.read().decode("utf-8"))
        assert mdata["active_model_id"] == "aether-9b-q4km"
        assert isinstance(mdata["models"], list)

        req_py = Request(
            f"{base}/api/run-python",
            data=json.dumps({"code": "print(sum(range(1, 11)))"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_py) as resp:
            py_res = json.loads(resp.read().decode("utf-8"))
        assert py_res["passed"] is True
        assert "55" in py_res["stdout"]

        with urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
        assert 'id="modelSelect"' in html
        assert "toggleArtifact" in html
        assert "runInlinePython" in html
        assert "dropOverlay" in html
    finally:
        server.shutdown()
        server.server_close()
