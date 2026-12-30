"""PHOTON 垂直階層デコーダ (PhotonHierarchicalMiniLLM) および Spatial PHOTON の単体・統合テスト."""

from __future__ import annotations

import base64
import io
import json
import threading
import urllib.request
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from mini_llm.frontier.agent import LLMBackend
from mini_llm.frontier.server import AppState, create_server
from mini_llm.frontier.spatial_photon import (
    SpatialPhotonEngine,
    build_qwen35_vlm_inputs,
    patchify_pil_for_qwen35,
)
from mini_llm.kv_cache import KVCacheConfig
from mini_llm.photon_hierarchy import PhotonHierarchicalMiniLLM, PhotonHierarchyConfig


def test_photon_hierarchical_strict_causality_and_recgen_parity() -> None:
    """未来トークンを書き換えても過去位置のロジットが一切変化せず、かつ forward == generate_recgen."""
    torch.manual_seed(0)
    cfg = PhotonHierarchyConfig(
        vocab_size=96,
        context_length=64,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_global_layers=2,
        n_local_layers=1,
        chunk_size=4,
        dropout=0.0,
        use_neural_memory=False,
    )
    model = PhotonHierarchicalMiniLLM(cfg).eval()

    # 1. 厳密因果性: t >= 7 を書き換えても t <= 6 のロジットは完全一致
    x1 = torch.randint(0, 96, (1, 16))
    x2 = x1.clone()
    x2[:, 7:] = (x2[:, 7:] + 13) % 96
    with torch.no_grad():
        l1, _ = model(x1)
        l2, _ = model(x2)
    max_diff = float((l1[:, :7, :] - l2[:, :7, :]).abs().max().item())
    assert max_diff < 1e-5, f"Causal leak detected: {max_diff}"

    # 2. forward() == generate_recgen() 完全一致（チャンク端数含む複数プロンプト長）
    for p_len in (3, 4, 5, 8, 10):
        inp = torch.randint(0, 96, (1, p_len))
        stats: dict = {}
        out_rec = model.generate_recgen(inp.clone(), max_new_tokens=9, temperature=0.0, return_stats=stats)
        ref = inp.clone()
        with torch.no_grad():
            for _ in range(9):
                lg, _ = model(ref)
                nxt = torch.argmax(lg[:, -1, :], dim=-1, keepdim=True)
                ref = torch.cat((ref, nxt), dim=1)
        assert torch.equal(out_rec, ref), f"RecGen mismatch at prompt_len={p_len}"
        # グローバル KV 長が総トークン数のおおよそ 1/4 に圧縮されていること
        assert stats["global_kv_seq_len"] <= (out_rec.size(1) // 4) + 2
        assert stats["kv_compression_vs_tokens"] >= 2.0


def test_photon_hierarchical_with_s2_titans_and_q4_kv() -> None:
    """PHOTON 垂直階層デコーダ + S²-Titans 短期記憶 + WHT q4_0 KV キャッシュの結合動作."""
    torch.manual_seed(1)
    cfg = PhotonHierarchyConfig(
        vocab_size=64,
        context_length=64,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_global_layers=2,
        n_local_layers=1,
        chunk_size=4,
        dropout=0.0,
        use_neural_memory=True,
        memory_mode="s2_slot",
    )
    model = PhotonHierarchicalMiniLLM(cfg)
    x = torch.randint(0, 64, (2, 20))
    y = torch.randint(0, 64, (2, 20))
    logits, loss = model(x, targets=y)
    assert logits.shape == (2, 20, 64)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()

    stats: dict = {}
    out = model.generate_recgen(
        x[:1, :12],
        max_new_tokens=16,
        temperature=0.0,
        kv_config=KVCacheConfig(kv_type="q4_0", use_hadamard=True),
        return_stats=stats,
    )
    assert out.shape == (1, 28)
    assert stats["global_kv_bytes"] > 0
    assert "neural_memory" in stats


def test_spatial_photon_4k_roi_detection_and_qwen35_patchify() -> None:
    """4K 画像から 2 箇所の重要領域を自動検出し、視覚トークンを大幅削減＋Qwen3.5 テンソル互換出力."""
    img = Image.new("RGB", (3840, 2160), color=(18, 22, 30))
    draw = ImageDraw.Draw(img)
    # 2 箇所の離れた高コントラスト・高周波テキスト風ブロックを描画
    draw.rectangle([200, 200, 760, 440], fill=(35, 45, 65), outline=(255, 255, 255), width=4)
    for k in range(6):
        draw.line([(230, 240 + k * 28), (720, 240 + k * 28)], fill=(250, 250, 250), width=4)
    draw.rectangle([2900, 1650, 3550, 1920], fill=(35, 45, 65), outline=(255, 220, 100), width=4)
    for k in range(6):
        draw.line([(2930, 1690 + k * 30), (3500, 1690 + k * 30)], fill=(255, 240, 140), width=4)

    engine = SpatialPhotonEngine(global_max_tokens=192, max_rois=3, roi_max_tokens_each=256)
    plan = engine.compress(img)

    assert plan.orig_width == 3840 and plan.orig_height == 2160
    assert plan.naive_visual_tokens >= 8000
    assert len(plan.rois) >= 2
    assert plan.total_visual_tokens < 1200
    assert plan.token_reduction_ratio >= 7.0
    assert plan.attention_flops_reduction >= 50.0

    # patchify のシェイプ確認 (Qwen3.5: patch=16, merge=2, temporal=2 -> dim = 3*2*16*16 = 1536)
    pv, thw, n_tok = patchify_pil_for_qwen35(plan.images[0])
    assert thw[0] == 1
    assert pv.shape == (thw[1] * thw[2], 3 * 2 * 16 * 16)
    assert n_tok == (thw[1] // 2) * (thw[2] // 2)

    # ダミートークナイザで build_qwen35_vlm_inputs の mm_token_type_ids 整合性を確認
    class _MiniTok:
        def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = False):
            toks = []
            i = 0
            while i < len(text):
                if text.startswith("<|image_pad|>", i):
                    toks.append(999)
                    i += len("<|image_pad|>")
                else:
                    toks.append(ord(text[i]) % 200)
                    i += 1
            t = torch.tensor([toks], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 999 if tok == "<|image_pad|>" else 1

    inp = build_qwen35_vlm_inputs(_MiniTok(), plan.images, "Read values", device="cpu")
    expected_img_tokens = sum((g[1] // 2) * (g[2] // 2) for g in inp["image_grid_thw"].tolist())
    assert int(inp["mm_token_type_ids"].sum().item()) == expected_img_tokens


def test_web_server_spatial_photon_and_extensions_api(tmp_path: Path) -> None:
    """Web サーバーの POST /api/vision/spatial-photon と GET /api/photon/extensions が動作すること."""

    class _DummyBackend(LLMBackend):
        def generate(self, messages, **kwargs):
            return "ok"

        def stream_chat(self, messages, **kwargs):
            yield "ok"

    state = AppState(backend=_DummyBackend(), backend_label="dummy", data_dir=tmp_path / "app")
    state.workspace_root = tmp_path
    server = create_server(state, host="127.0.0.1", port=0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. GET /api/photon/extensions
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/photon/extensions", timeout=5) as r:
            ext = json.loads(r.read().decode("utf-8"))
        assert ext["spatial_photon"]["enabled"] is True
        assert ext["hierarchical_decoder"]["enabled"] is True

        # 2. POST /api/vision/spatial-photon (base64 PNG)
        img = Image.new("RGB", (1920, 1080), color=(20, 20, 25))
        draw = ImageDraw.Draw(img)
        draw.rectangle([1200, 100, 1800, 420], fill=(40, 50, 70), outline=(255, 255, 255), width=3)
        for k in range(5):
            draw.line([(1230, 140 + k * 40), (1760, 140 + k * 40)], fill=(255, 255, 255), width=3)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/vision/spatial-photon",
            data=json.dumps({"image_base64": b64, "max_rois": 2}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            res = json.loads(r.read().decode("utf-8"))
        assert res["ok"] is True
        assert res["plan"]["naive_visual_tokens"] > res["plan"]["total_visual_tokens"]
        assert res["plan"]["token_reduction_ratio"] > 1.5
    finally:
        server.shutdown()
        server.server_close()
