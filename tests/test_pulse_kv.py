"""新発明③ PulseKV（再学習ゼロ・サプライズ駆動 KV 圧縮 × WHT q4_0）の単体・統合テスト."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache

from mini_llm.frontier.agent import LLMBackend
from mini_llm.frontier.pulse_kv import (
    PulseKVConfig,
    apply_pulse_spread,
    compress_hf_dynamic_cache,
    compute_token_surprise,
    select_pulse_kv_indices,
    simulate_wht_q4_0_roundtrip,
)
from mini_llm.frontier.server import AppState, create_server


def test_pulse_kv_spread_selects_high_surprise_cluster_and_compresses_dynamic_cache() -> None:
    """高驚き度スパイクとその前後 ±3 トークンが自動保護され、DynamicCache が正確に 4x 圧縮されること."""
    seq_len = 200
    surprise = torch.full((seq_len,), 0.2)
    # 中盤 t=80 に秘密キーのサプライズスパイクを配置
    surprise[80] = 12.0

    spread = apply_pulse_spread(surprise, radius=3, decay=0.72)
    assert spread[80] == 12.0
    assert spread[78] > 5.0 and spread[82] > 5.0
    assert spread[40] < 0.3

    cfg = PulseKVConfig(keep_ratio=0.25, sink_tokens=8, recent_tokens=20, spread_radius=3)
    idx_pulse, st_pulse = select_pulse_kv_indices(surprise, config=cfg, mode="pulse_kv")
    idx_stream, _ = select_pulse_kv_indices(surprise, config=cfg, mode="streaming")

    pulse_set = set(idx_pulse.tolist())
    stream_set = set(idx_stream.tolist())
    # PulseKV は中盤の秘密キー塊 (77..83) をすべて保護するのに対し、StreamingLLM は全滅させる
    assert all(t in pulse_set for t in range(77, 84))
    assert 80 not in stream_set
    assert st_pulse["token_compression"] >= 3.5

    # DynamicCache 圧縮 + WHT q4_0 量子化テスト
    cache = DynamicCache()
    k0 = torch.randn(1, 4, seq_len, 64)
    v0 = torch.randn(1, 4, seq_len, 64)
    cache.update(k0, v0, 0)
    compress_hf_dynamic_cache(cache, idx_pulse, quantize_wht_q4=True)
    assert cache.layers[0].keys.shape == (1, 4, idx_pulse.numel(), 64)
    assert torch.isfinite(cache.layers[0].keys).all()


def test_pulse_kv_surprise_and_wht_q4_fidelity() -> None:
    """compute_token_surprise の形状・非負性および WHT q4_0 ラウンドトリップの高いコサイン類似度."""
    logits = torch.randn(1, 16, 64)
    ids = torch.randint(0, 64, (1, 16))
    s = compute_token_surprise(logits, ids)
    assert s.shape == (16,)
    assert float(s[0].item()) == 0.0
    assert bool((s[1:] >= 0.0).all())

    t = torch.randn(1, 4, 32, 64)
    t_q = simulate_wht_q4_0_roundtrip(t, group_size=32)
    cos = torch.nn.functional.cosine_similarity(t.flatten(), t_q.flatten(), dim=0).item()
    assert cos > 0.985, f"WHT q4_0 fidelity too low: {cos}"


def test_web_server_pulse_kv_extension_status(tmp_path: Path) -> None:
    """GET /api/photon/extensions に pulse_kv 情報が含まれること."""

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
        assert ext["pulse_kv"]["enabled"] is True
        assert ext["pulse_kv"]["zero_retrain"] is True
    finally:
        server.shutdown()
        server.server_close()
