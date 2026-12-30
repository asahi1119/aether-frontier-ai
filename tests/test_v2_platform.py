"""v2.0 プラットフォーム統合テスト: PhotonPulseBackend, L3 1クリック学習ワーカー, Spatial PHOTON v2 /api/vision/ask."""

from __future__ import annotations

import base64
import io
import json
import threading
import urllib.request
from pathlib import Path

import torch
from PIL import Image

from mini_llm.frontier.agent import LLMBackend
from mini_llm.frontier.backends import PhotonPulseBackend
from mini_llm.frontier.server import AppState, create_server
from mini_llm.photon_pulse import PhotonPulseConfig, PhotonPulseMiniLLM
from mini_llm.tokenizer import ByteBPETokenizer


def test_photon_pulse_backend_load_and_generate(tmp_path: Path) -> None:
    """PhotonPulseBackend がチェックポイントから動的 RecGen + WHT q4_0 で推論できること."""
    tok = ByteBPETokenizer()
    tok.train("自作AIのAetherはPHOTON-Pulseで動きます。def hello(): return 42\n" * 10, vocab_size=320)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)

    cfg = PhotonPulseConfig(
        vocab_size=tok.vocab_size,
        context_length=64,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_global_layers=2,
        n_local_layers=2,
        max_chunk_size=6,
        dropout=0.0,
        use_neural_memory=True,
        memory_mode="s2_slot",
    )
    model = PhotonPulseMiniLLM(cfg)
    ckpt_path = tmp_path / "latest.pt"
    torch.save({"arch": "photon_pulse", "config": cfg.to_dict(), "model_state_dict": model.state_dict(), "tokenizer_path": str(tok_path)}, ckpt_path)

    backend = PhotonPulseBackend(checkpoint=ckpt_path, kv_type="q4_0", device="cpu")
    res = backend.generate([{"role": "user", "content": "こんにちは"}], max_tokens=16, temperature=0.0)
    assert res.tokens > 0
    assert isinstance(res.raw, dict) and res.raw["global_kv_bytes"] > 0
    assert res.raw["kv_compression_vs_tokens"] >= 1.0


def test_web_server_l3_oneclick_train_and_vision_ask_dryrun(tmp_path: Path) -> None:
    """Web サーバーの L3 キュー予約→1クリック学習→カートリッジ出力 と /api/vision/ask を検証."""

    class _Dummy(LLMBackend):
        def generate(self, messages, **kwargs):
            return "ok"

        def stream_chat(self, messages, **kwargs):
            yield "ok"

    state = AppState(backend=_Dummy(), backend_label="dummy", data_dir=tmp_path / "data" / "app")
    state.workspace_root = tmp_path
    server = create_server(state, host="127.0.0.1", port=0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. L3 キューへ 2 件予約
        for q, a in [("Aetherの鍵は？", "PHOTON-99"), ("ポート番号は？", "7860")]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/continual/queue",
                data=json.dumps({"q": q, "a": a, "label": "rule"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                assert json.loads(r.read().decode("utf-8"))["ok"] is True

        # 2. POST /api/continual/train で 1 クリック統合
        req_tr = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/continual/train",
            data=json.dumps({"mode": "fast_session"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_tr, timeout=15) as r:
            tr_res = json.loads(r.read().decode("utf-8"))
        assert tr_res["ok"] is True
        assert tr_res["processed"] == 2
        assert tr_res["round_count"] == 1
        assert tr_res["collision_rate"] == 0.0
        assert Path(tr_res["session_path"]).is_file()
        assert Path(tr_res["cartridge_path"]).is_file()

        # キューが空になりセッションが status に反映されていること
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/continual/status", timeout=5) as r:
            st = json.loads(r.read().decode("utf-8"))
        assert st["queue_count"] == 0
        assert len(st["sessions"]) >= 1

        # 3. POST /api/vision/ask (dry_run=True で Scout→Sniper 計画を検証)
        img = Image.new("RGB", (3840, 2160), color=(20, 24, 32))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        req_v = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/vision/ask",
            data=json.dumps({"image_base64": b64, "question": "Read B3", "dry_run": True, "cells_hint": "B3"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_v, timeout=10) as r:
            vr = json.loads(r.read().decode("utf-8"))
        assert vr["ok"] is True
        assert vr["picked_cells"] == ["B3"]
        assert vr["total_visual_tokens"] < 800
    finally:
        server.shutdown()
        server.server_close()
