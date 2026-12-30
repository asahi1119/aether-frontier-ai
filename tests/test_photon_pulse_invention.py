"""新発明① PHOTON-Pulse & 新発明② Query-Guided Spatial PHOTON v2 の単体・統合テスト."""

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
from mini_llm.frontier.server import AppState, create_server
from mini_llm.frontier.spatial_photon import QueryGuidedSpatialPhoton
from mini_llm.kv_cache import KVCacheConfig
from mini_llm.photon_pulse import PhotonPulseConfig, PhotonPulseMiniLLM


def test_photon_pulse_strict_causality_recgen_parity_and_training() -> None:
    """PHOTON-Pulse（動的境界＋パルス記憶バンクCross-Readout＋S²-Titans）の厳密因果性・RecGen完全一致・学習."""
    torch.manual_seed(0)
    cfg = PhotonPulseConfig(
        vocab_size=96,
        context_length=64,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_global_layers=2,
        n_local_layers=2,
        max_chunk_size=6,
        dropout=0.0,
        use_neural_memory=False,
    )
    model = PhotonPulseMiniLLM(cfg).eval()

    # 1. 厳密因果性: t >= 10 を改変しても t < 10 のロジットは完全一致
    x1 = torch.randint(0, 96, (1, 22))
    x2 = x1.clone()
    x2[:, 10:] = (x2[:, 10:] + 11) % 96
    with torch.no_grad():
        l1, _ = model(x1)
        l2, _ = model(x2)
    assert float((l1[:, :10, :] - l2[:, :10, :]).abs().max().item()) < 1e-5

    # 2. forward() == generate_pulse_recgen() ビット一致
    for p_len in (4, 7, 11, 15):
        inp = torch.randint(0, 96, (1, p_len))
        stats: dict = {}
        out_rec = model.generate_pulse_recgen(inp.clone(), max_new_tokens=10, temperature=0.0, return_stats=stats)
        ref = inp.clone()
        with torch.no_grad():
            for _ in range(10):
                lg, _ = model(ref)
                nxt = torch.argmax(lg[:, -1, :], dim=-1, keepdim=True)
                ref = torch.cat((ref, nxt), dim=1)
        assert torch.equal(out_rec, ref), f"Pulse RecGen mismatch at prompt_len={p_len}"
        assert stats["global_kv_seq_len"] < out_rec.size(1)

    # 3. S²-Titans 付き学習 + WHT q4_0 KV 生成
    cfg_s2 = PhotonPulseConfig(
        vocab_size=64, context_length=64, d_model=64, n_heads=4, n_kv_heads=2,
        n_global_layers=2, n_local_layers=2, max_chunk_size=6, dropout=0.0,
        use_neural_memory=True, memory_mode="s2_slot",
    )
    m_s2 = PhotonPulseMiniLLM(cfg_s2)
    bx = torch.randint(0, 64, (2, 24))
    by = torch.randint(0, 64, (2, 24))
    _, loss, aux = m_s2(bx, targets=by, return_aux=True)
    assert loss is not None and torch.isfinite(loss)
    assert "actual_pulse_rate" in aux and "effective_compression" in aux
    loss.backward()

    st: dict = {}
    gen = m_s2.generate_pulse_recgen(
        bx[:1, :10], max_new_tokens=8, temperature=0.0,
        kv_config=KVCacheConfig(kv_type="q4_0", use_hadamard=True), return_stats=st,
    )
    assert gen.shape == (1, 18)
    assert st["global_kv_bytes"] > 0


def test_query_guided_spatial_photon_v2_scout_parse_and_sniper_crops() -> None:
    """QueryGuidedSpatialPhoton の Scout グリッド生成、セル解析、1:1 Sniper 切り出し."""
    img = Image.new("RGB", (3840, 2160), color=(20, 24, 32))
    v2 = QueryGuidedSpatialPhoton(grid_rows=3, grid_cols=4, scout_max_tokens=224, sniper_max_tokens_each=256)

    scout, scout_tok = v2.build_scout_image(img)
    assert scout_tok <= 240
    assert scout.width % 32 == 0 and scout.height % 32 == 0

    assert v2.parse_scout_cells("Zoom into B3 and C4 please.", max_cells=2) == ["B3", "C4"]
    assert v2.parse_scout_cells("invalid text only", max_cells=1) == ["B3"]

    crops, rois, sniper_tok = v2.crop_sniper_cells(img, ["A1", "C4"])
    assert len(crops) == 2 and len(rois) == 2
    # A1 は左上、C4 は右下領域を切り出していること
    assert rois[0].x1 == 0 and rois[0].y1 == 0
    assert rois[1].x2 == 3840 and rois[1].y2 == 2160
    assert scout_tok + sniper_tok < 800  # 4K 原寸 8160 tok の 1/10 以下


def test_web_server_spatial_photon_v2_api(tmp_path: Path) -> None:
    """POST /api/vision/spatial-photon-v2 と GET /api/photon/extensions の統合動作."""

    class _Dummy(LLMBackend):
        def generate(self, messages, **kwargs):
            return "ok"

        def stream_chat(self, messages, **kwargs):
            yield "ok"

    state = AppState(backend=_Dummy(), backend_label="dummy", data_dir=tmp_path / "app")
    state.workspace_root = tmp_path
    server = create_server(state, host="127.0.0.1", port=0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/photon/extensions", timeout=5) as r:
            ext = json.loads(r.read().decode("utf-8"))
        assert ext["photon_pulse"]["enabled"] is True
        assert ext["spatial_photon_v2"]["enabled"] is True

        img = Image.new("RGB", (1920, 1080), color=(30, 35, 45))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/vision/spatial-photon-v2",
            data=json.dumps({"image_base64": b64, "question": "Check B3", "cells": ["B3", "C4"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            res = json.loads(r.read().decode("utf-8"))
        assert res["ok"] is True
        assert res["picked_cells"] == ["B3", "C4"]
        assert res["total_visual_tokens"] > res["scout_visual_tokens"]
    finally:
        server.shutdown()
        server.server_close()
