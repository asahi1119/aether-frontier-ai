"""Unit tests for the Unified PHOTON x S^2-AdaptiveOrthoSlot x S^2-Titans 3-Tier Engine."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from mini_llm.frontier.unified_photon import (
    UnifiedMiniLLMPhotonBrain,
    UnifiedPhotonOrthoEngine,
)
from mini_llm.model import MiniLLM, ModelConfig
from mini_llm.tokenizer import ByteBPETokenizer


def test_unified_minillm_photon_brain_l1_and_l2_integration() -> None:
    """自作 MiniLLM に L1(PHOTON検索) + L2(PHOTON q4_0 WHT KV + S^2-Slot Titans) が統合動作することを検証."""
    corpus = (
        "[記録] 計画NEW-999の認証コードはSTAR-7777、拠点都市は沖縄です。\n"
        "[記録] 計画OLD-111の認証コードはMOON-1234、拠点都市は札幌です。\n"
        "<|user|>計画NEW-999の認証コードは？\n<|assistant|>STAR-7777です。\n"
    ) * 8
    tok = ByteBPETokenizer()
    tok.train(corpus, vocab_size=320, verbose=False)

    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        context_length=128,
        d_model=64,
        n_heads=4,
        n_layers=2,
        dropout=0.0,
        use_qk_norm=True,
        use_neural_memory=True,
        memory_mode="s2_slot",
        s2_keep_frac=0.15,
    )
    model = MiniLLM(cfg).eval()
    brain = UnifiedMiniLLMPhotonBrain(model, tok, device="cpu", kv_type="q4_0", use_hadamard=True, memory_mode="s2_slot")

    ing = brain.ingest_document(
        "通信ログ点検完了。\n[記録] 計画NEW-999の認証コードはSTAR-7777、拠点都市は沖縄です。\nバックアップ同期正常。"
    )
    assert ing["lines"] == 3
    assert ing["memorized_chunks"] >= 1
    assert brain.memory_state.active_layers[0].steps >= 1

    ans = brain.query("計画NEW-999の認証コードは？", max_new_tokens=16)
    assert ans.used_l1_retrieval is True
    assert any("STAR-7777" in h["text"] for h in ans.l1_hits)
    assert ans.l2_kv_type == "q4_0+wht"
    assert ans.l2_memory_mode == "s2_slot"


def test_unified_photon_ortho_engine_l1_retrieval_and_l3_session(tmp_path: Path) -> None:
    """UnifiedPhotonOrthoEngine の L1 PHOTON 検索精度（ノイズ除外・OOD沈黙）と L3 セッション永続化を検証."""
    class DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.down = nn.Linear(32, 16, bias=False)

    m = DummyModel()
    eng = UnifiedPhotonOrthoEngine(
        m,
        tokenizer=None,
        target_layers=[("layers.0.mlp.down_proj", m.down)],
        keep_frac=0.15,
        adaptive_spectral_gate=True,
    )
    eng.add_working_document(
        "General status log entry 001: all cooling pumps nominal.\n"
        "Project Helios-Valkyrie emergency nozzle alloy is Vesper-91.\n"
        "Station Abyss-Nereid acoustic seal code is TRIDENT-5039.\n"
        "General status log entry 002: network latency within threshold."
    )

    hits = eng.retrieve_l1("Which alloy is used in Helios-Valkyrie nozzle?", top_k=2, min_score=0.5)
    assert hits and "Vesper-91" in hits[0]["text"]

    # Unrelated OOD query should stay silent when threshold is set cleanly
    ood_hits = eng.retrieve_l1("What is the capital city of France?", top_k=2, min_score=0.7)
    assert len(ood_hits) == 0

    # Session commit, save, and export cartridge
    _, info = eng.session.commit_round_delta({"layers.0.mlp.down_proj": torch.randn(16, 32) * 0.05}, round_label="r1")
    assert info["round"] == 1
    sp = eng.save_session(tmp_path / "unified_sess.pt")
    assert sp.is_file()
    cp = tmp_path / "unified.aether1b"
    meta = eng.export_cartridge(cp, cartridge_id="unified_test", title="Unified Test", model_id="dummy")
    assert cp.is_file() and meta.extra["continual_rounds"] == 1


def test_moe_expert_orthoslot_manager_selects_ood_quiet_and_disjoint_experts() -> None:
    """ExpertOrthoSlotManager が OOD 発火が低く未使用のエキスパートを優先選定し 0% 衝突で更新することを検証."""
    from mini_llm.frontier.expert_orthoslot import ExpertOrthoSlotManager, SparseMoELayer

    moe = SparseMoELayer(d_model=32, d_ff=32, num_experts=8, top_k=2)
    x = torch.randn(10, 32)
    y = moe(x)
    assert y.shape == (10, 32)

    mgr = ExpertOrthoSlotManager(num_experts=8, expert_down_shape=(32, 32), experts_per_round=2)
    ood_load = torch.tensor([0.40, 0.35, 0.05, 0.05, 0.05, 0.05, 0.03, 0.02])
    task_load = torch.tensor([0.15, 0.15, 0.15, 0.15, 0.10, 0.10, 0.10, 0.10])

    a1 = mgr.select_experts_for_round(task_load, ood_load, label="R1")
    a2 = mgr.select_experts_for_round(task_load, ood_load, label="R2")
    # Hot OOD experts (0, 1) must be avoided, and R1 & R2 must select disjoint experts!
    assert 0 not in a1.selected_experts and 1 not in a1.selected_experts
    assert set(a1.selected_experts).isdisjoint(set(a2.selected_experts))

    q4_mgr = ExpertOrthoSlotManager.for_qwen4_35b_moe(experts_per_round=8)
    assert q4_mgr.num_experts == 256

    step_d, stats = mgr.commit_expert_deltas({e: torch.randn(32, 32) * 0.05 for e in a1.selected_experts})
    assert stats["collision_rate"] == 0.0
    assert set(step_d.keys()) == set(a1.selected_experts)


def test_web_server_continual_l3_queue_and_status_api(tmp_path: Path) -> None:
    """ブラウザアプリ server.py の /api/continual/status & /api/continual/queue API を検証."""
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from mini_llm.frontier.backends import GenerationResult, LLMBackend
    from mini_llm.frontier.server import AppState, make_handler

    class StubBackend(LLMBackend):
        def generate(self, messages, **kwargs):
            return GenerationResult(text="ok", elapsed_s=0.01, tokens=1)

    state = AppState(
        backend=StubBackend(),
        backend_label="stub",
        data_dir=tmp_path / "data",
    )
    state.workspace_root = tmp_path
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # POST to /api/continual/queue
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/continual/queue",
            data=json.dumps({"q": "Project Z key?", "a": "OMEGA-42", "label": "test"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 201
            body = json.loads(resp.read().decode("utf-8"))
            assert body["ok"] is True

        # GET /api/continual/status
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/continual/status", timeout=5) as resp:
            st = json.loads(resp.read().decode("utf-8"))
            assert st["queue_count"] == 1
            assert st["queue_recent"][0]["a"] == "OMEGA-42"
    finally:
        srv.shutdown()
        srv.server_close()
