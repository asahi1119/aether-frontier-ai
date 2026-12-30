"""Strata 連携（StrataBackend + Web API）＆新発明④ Strata-OrthoSlot（Hot-Expert VRAM キャッシュ × ゼロ忘却 L3）テスト."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from mini_llm.frontier.backends import GenerationResult, LLMBackend
from mini_llm.frontier.expert_orthoslot import ExpertOrthoSlotManager, StrataOrthoSlotLayer
from mini_llm.frontier.server import AppState, make_handler
from mini_llm.frontier.strata_backend import StrataBackend, detect_local_strata, probe_strata_endpoint


def _start_mock_strata_server() -> tuple[ThreadingHTTPServer, str]:
    """OpenAI 互換 `/v1/models` および SSE ストリーミング `/v1/chat/completions` を返すモック Strata サーバー."""

    class _MockStrataHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "qwen4-35b-a3b-strata"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if self.path == "/v1/chat/completions":
                n = int(self.headers.get("Content-Length", "0"))
                req_obj = json.loads(self.rfile.read(n).decode("utf-8"))
                if req_obj.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.end_headers()
                    chunks = [
                        {"choices": [{"delta": {"reasoning_content": "step1"}}]},
                        {"choices": [{"delta": {"content": "Strata "}}]},
                        {"choices": [{"delta": {"content": "fused!"}}]},
                    ]
                    for ch in chunks:
                        self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    body = json.dumps(
                        {
                            "choices": [{"message": {"content": "Strata non-stream"}}],
                            "usage": {"completion_tokens": 3},
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockStrataHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}/v1"


def test_strata_backend_probe_sse_streaming_and_web_connect(tmp_path: Path) -> None:
    """StrataBackend の自動モデル解決・SSE ストリーミング・Web アプリ `/api/strata/connect` ライブ切替を検証."""
    mock_srv, mock_url = _start_mock_strata_server()
    try:
        probe = probe_strata_endpoint(mock_url, timeout_s=2.0)
        assert probe["online"] is True
        assert probe["models"] == ["qwen4-35b-a3b-strata"]

        det = detect_local_strata(candidate_urls=(mock_url,), timeout_s=2.0)
        assert det["online"] is True
        assert det["base_url"] == mock_url

        # SSE ストリーミング + enable_thinking 統合
        pieces: list[str] = []
        sb = StrataBackend(base_url=mock_url, model="auto")
        res = sb.generate(
            [{"role": "user", "content": "hi"}],
            enable_thinking=True,
            on_piece=pieces.append,
        )
        assert sb.model == "qwen4-35b-a3b-strata"
        assert "<think>step1</think>" in res.text
        assert "Strata fused!" in res.text
        assert "".join(pieces) == res.text
        assert res.raw["streamed"] is True

        # Web アプリ /api/strata/connect でライブ切替できること
        class _Stub(LLMBackend):
            def generate(self, messages, **kwargs):
                return GenerationResult(text="stub", elapsed_s=0.01, tokens=1)

        state = AppState(backend=_Stub(), backend_label="stub", data_dir=tmp_path / "data")
        state.workspace_root = tmp_path
        app_srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        app_port = app_srv.server_address[1]
        threading.Thread(target=app_srv.serve_forever, daemon=True).start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{app_port}/api/strata/connect",
                data=json.dumps({"base_url": mock_url, "model": "auto"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                assert body["ok"] is True
                assert body["active_model_id"] == "strata-live"
                assert "qwen4-35b-a3b-strata" in body["model"]
            assert isinstance(state.backend, StrataBackend)

            with urllib.request.urlopen(f"http://127.0.0.1:{app_port}/api/photon/extensions", timeout=5) as resp:
                ext = json.loads(resp.read().decode("utf-8"))
                assert ext["strata_orthoslot"]["enabled"] is True
        finally:
            app_srv.shutdown()
            app_srv.server_close()
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()


def test_strata_orthoslot_layer_vram_budget_hot_pin_and_l3_exclusion() -> None:
    """StrataOrthoSlotLayer が VRAM 上限厳守・Hot-Core 追い出し防止・L3 更新からの完全除外を満たすこと."""
    torch.manual_seed(0)
    layer = StrataOrthoSlotLayer(
        d_model=32,
        d_ff=48,
        num_experts=16,
        top_k=2,
        vram_capacity=4,
        pin_hot_count=2,
        cache_policy="strata_pin_lru",
        compute_device="cpu",
    )
    assert layer.vram_savings_ratio() == 0.75

    # OOD 発火が expert 0, 1 に集中していると仮定
    ood_load = torch.tensor([0.45, 0.35] + [0.014] * 14)
    pinned = layer.configure_hot_pins_from_ood(ood_load)
    assert set(pinned) == {0, 1}
    assert layer.vram_expert_count() == 2

    # 全 16 エキスパートを大量に通過させても VRAM 上限 (4) を絶対に超えず、ピン (0, 1) は追い出されない
    layer.reset_cache_stats()
    for _ in range(12):
        x = torch.randn(8, 32)
        y = layer(x)
        assert y.shape == (8, 32)
        assert layer.vram_expert_count() <= 4
        assert 0 in layer._vram_cache and 1 in layer._vram_cache

    assert layer.stats.vram_hits > 0
    assert layer.stats.pinned_evictions_prevented > 0

    # L3 休眠エキスパート選定で Hot-Core ピン (0, 1) が絶対に選ばれないこと
    mgr = ExpertOrthoSlotManager(num_experts=16, expert_down_shape=(32, 48), experts_per_round=2)
    task_load = torch.tensor([0.50, 0.40] + [0.10] * 14)
    alloc = layer.select_cold_experts_for_l3(mgr, task_load, ood_load, label="R1")
    assert 0 not in alloc.selected_experts and 1 not in alloc.selected_experts
