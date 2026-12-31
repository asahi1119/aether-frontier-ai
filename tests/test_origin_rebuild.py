"""v3.0 Origin Rebuild E2E テスト:
独自発明（L1 PHOTON × PulseKV v2 × L3 S²-AdaptiveOrthoSlot × Spatial PHOTON v2）が
普段使いの UniversalAgent・AetherNativeBackend・Web サーバーへ 1 本に繋がっていることを検証する。
"""

from __future__ import annotations

import base64
import io
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
from PIL import Image

from mini_llm.frontier.agent import UniversalAgent
from mini_llm.frontier.backends import GenerationResult, LLMBackend
from mini_llm.frontier.cartridge import pack_memory_cartridge_1bit
from mini_llm.frontier.l3_worker import run_continual_queue_training
from mini_llm.frontier.memory import MemoryStore
from mini_llm.frontier.native_backend import AetherNativeBackend
from mini_llm.frontier.server import AppState, list_available_models, make_handler, resolve_auto_backend


class _CapturePromptBackend(LLMBackend):
    """UniversalAgent が生成した system プロンプトを記録するテスト用バックエンド."""

    def __init__(self) -> None:
        self.last_messages: list[dict[str, str]] = []

    def generate(self, messages, **kwargs) -> GenerationResult:
        self.last_messages = list(messages)
        return GenerationResult(text="テスト回答", elapsed_s=0.01, tokens=2)


def test_l3_queue_train_to_universal_agent_auto_recall_and_ood_silence(tmp_path: Path) -> None:
    """L3 予約 → 学習 → 直後の UniversalAgent チャットで L3 知識が自動注入され、無関係質問では誤発火しないこと."""
    q_path = tmp_path / "data" / "app" / "continual_queue.jsonl"
    q_path.parent.mkdir(parents=True, exist_ok=True)
    items = [
        {"q": "プロジェクトValkyrie-9の緊急解除コードは何ですか？", "a": "SOLARIS-8842", "label": "secret_code"},
        {"q": "Aetherサーバーの標準ポート番号は？", "a": "7860番ポート", "label": "ops"},
    ]
    q_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")

    # 1. L3 継続学習ワーカー実行（キュー消費 → archived 保存 → .aether1b カートリッジ出力）
    res = run_continual_queue_training(tmp_path, mode="fast_session", round_label="e2e_r1")
    assert res["ok"] is True
    assert res["processed"] == 2
    assert Path(res["cartridge_path"]).is_file()

    # 2. UniversalAgent で関連質問（日本語＆英数混在）→ L3 知識が system プロンプトへ自動注入される
    cap = _CapturePromptBackend()
    mem = MemoryStore(tmp_path / "data" / "app" / "memories.json")
    agent = UniversalAgent(backend=cap, memory_store=mem, workspace_root=tmp_path)

    events = list(agent.stream_turn([], "Valkyrie-9の緊急解除コードを教えて", thinking_mode="fast"))
    assert events[-1]["type"] == "done"
    sys_prompt = cap.last_messages[0]["content"]
    assert "L3 S²-AdaptiveOrthoSlot" in sys_prompt
    assert "SOLARIS-8842" in sys_prompt

    # 3. 完全に無関係な OOD 質問 → 誤発火ゼロで L3 ブロックが注入されない
    list(agent.stream_turn([], "明日の東京の天気と美味しいカレーの作り方", thinking_mode="fast"))
    sys_prompt_ood = cap.last_messages[0]["content"]
    assert "SOLARIS-8842" not in sys_prompt_ood
    assert "L3 S²-AdaptiveOrthoSlot" not in sys_prompt_ood


def test_aether_native_backend_cartridge_hotswap_and_pulse_kv(tmp_path: Path, monkeypatch) -> None:
    """AetherNativeBackend が .aether1b を推論中だけインプレース注入→厳密復元し、長文時に PulseKV v2 を発動すること."""

    class _DummyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(16, 8, bias=False)

    class _DummyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_DummyBlock()])
            self.device = torch.device("cpu")
            self.saw_modified_weight = False
            self.orig_weight_snap = self.model.layers[0].mlp.down_proj.weight.detach().clone()

        def generate(self, input_ids, **kwargs):
            cur = self.model.layers[0].mlp.down_proj.weight.detach()
            if not torch.allclose(cur, self.orig_weight_snap):
                self.saw_modified_weight = True
            extra = torch.tensor([[7, 8]], dtype=torch.long)
            return torch.cat([input_ids, extra], dim=1)

    class _DummyTok:
        eos_token_id = 0

        def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = False):
            # テキスト長に応じて擬似トークン列長を返す
            n = max(4, len(text.split()))
            return {"input_ids": torch.ones((1, n), dtype=torch.long)}

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return "cartridge-ok"

    cart_dir = tmp_path / "cartridges"
    cart_dir.mkdir(parents=True, exist_ok=True)
    delta = {"layers.0.mlp.down_proj": torch.full((8, 16), 0.25)}
    pack_memory_cartridge_1bit(
        delta,
        cart_dir / "helio.aether1b",
        cartridge_id="helio_v1",
        title="Helio Protocol",
        model_id="dummy",
        keywords=["helio", "reactor", "alloy"],
    )

    dummy_model = _DummyLM()
    dummy_tok = _DummyTok()
    backend = AetherNativeBackend(
        model_id="dummy",
        cartridge_dir=cart_dir,
        pulse_kv_min_tokens=128,
        device="cpu",
        model=dummy_model,
        tokenizer=dummy_tok,
    )

    # 短文 + キーワード一致 → カートリッジ注入が推論中に効き、終了後にビット完全一致で復元される
    r1 = backend.generate([{"role": "user", "content": "Tell me about helio reactor alloy"}], max_tokens=16)
    assert r1.text == "cartridge-ok"
    assert dummy_model.saw_modified_weight is True
    assert r1.raw["cartridge_injected"] == "helio_v1"
    assert r1.raw["pulse_kv_active"] is False
    assert torch.equal(dummy_model.model.layers[0].mlp.down_proj.weight.detach(), dummy_model.orig_weight_snap)

    # 長文入力 (>= 128 tokens) → PulseKV v2 が自動発動すること
    called = {"pulse_kv": False}

    def _fake_pulse_kv(model, tokenizer, prompt, *, config, mode, max_new_tokens):
        called["pulse_kv"] = True
        assert mode == "pulse_kv"
        # 疑似 q4_0 は実メモリ削減にならず速度も落とすため既定 OFF（実テンソル 4x 圧縮最速パス）
        assert config.quantize_wht_q4 is False
        return {
            "answer": "pulse-kv-answer",
            "token_compression": 3.9,
            "actual_byte_compression": 3.9,
            "effective_byte_compression": 3.9,
        }

    monkeypatch.setattr("mini_llm.frontier.native_backend.generate_with_pulse_kv", _fake_pulse_kv)
    long_msg = " ".join(["context"] * 180)
    r2 = backend.generate([{"role": "user", "content": long_msg}], max_tokens=16)
    assert called["pulse_kv"] is True
    assert r2.text == "pulse-kv-answer"
    assert r2.raw["pulse_kv_active"] is True
    assert r2.raw["actual_byte_compression"] == 3.9


def test_auto_backend_fallback_and_vision_conversation_history(tmp_path: Path, monkeypatch) -> None:
    """空環境でも resolve_auto_backend がクラッシュせずフォールバックし、4K 質問が会話履歴へ保存されること."""
    # 1. GGUF も PHOTON バイナリも存在しない完全クリーン環境で aether-native-1.7b へ自動フォールバック
    monkeypatch.setattr("mini_llm.frontier.server.detect_local_photon_assets", lambda: {})
    models = list_available_models(tmp_path)
    assert any(m["id"] == "aether-native-1.7b" for m in models)
    backend, label, mid = resolve_auto_backend(tmp_path)
    assert isinstance(backend, AetherNativeBackend)
    assert mid == "aether-native-1.7b"
    assert "PulseKV" in label

    # 2. HTTP 経由で /api/vision/ask (dry_run + save_to_conversation) & /api/undo & /api/vision/unload
    state = AppState(
        backend=_CapturePromptBackend(),
        backend_label="stub",
        data_dir=tmp_path / "data" / "app",
    )
    state.workspace_root = tmp_path
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 4K 風ダミー PNG を生成
        img = Image.new("RGB", (640, 360), color=(30, 40, 60))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/vision/ask",
            data=json.dumps(
                {
                    "image_base64": b64,
                    "question": "右下の温度は？",
                    "dry_run": True,
                    "cells_hint": "C4",
                    "save_to_conversation": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            assert body["ok"] is True
            assert body["picked_cells"] == ["C4"]
            conv_id = body["conversation_id"]
            assert conv_id

        # 保存された会話にユーザー質問＆狙撃回答が残っていること
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/conversations/{conv_id}", timeout=5) as resp:
            conv = json.loads(resp.read().decode("utf-8"))
            assert len(conv["messages"]) == 2
            assert "右下の温度は？" in conv["messages"][0]["content"]
            assert "Spatial PHOTON v2" in conv["messages"][1]["content"]

        # /api/undo が AttributeError で落ちずに正常応答すること
        undo_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/undo",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(undo_req, timeout=5) as resp:
            ub = json.loads(resp.read().decode("utf-8"))
            assert "ok" in ub and "output" in ub

        # /api/vision/unload が正常応答すること
        unl_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/vision/unload",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(unl_req, timeout=5) as resp:
            unb = json.loads(resp.read().decode("utf-8"))
            assert unb["ok"] is True
    finally:
        srv.shutdown()
        srv.server_close()
