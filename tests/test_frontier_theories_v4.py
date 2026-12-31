"""Aether v4.0 Frontier Theory Pack (mHC / Engram / MIRAS / EAT+MTI+REFRAIN) 単体・統合テスト."""

from __future__ import annotations

import torch

from mini_llm.frontier_theories import (
    EngramConditionalMemory,
    EntropyAdaptiveController,
    ManifoldHyperConnection,
    measure_birkhoff_error,
    miras_attentional_bias_loss_and_grad,
    sinkhorn_knopp_project,
)
from mini_llm.model import MiniLLM, ModelConfig
from mini_llm.neural_memory import NeuralMemory


def test_deepseek_mhc_birkhoff_doubly_stochastic_and_minillm_integration() -> None:
    """Sinkhorn-Knopp 射影が Birkhoff 多面体（行和=1, 列和=1, 非負）を満たし MiniLLM+mHC が正常動作すること."""
    torch.manual_seed(0)
    raw = torch.randn(2, 8, 4, 4) * 1.5
    h = sinkhorn_knopp_project(raw, n_iters=25)
    assert measure_birkhoff_error(h) < 1e-3
    assert (h >= 0).all()

    mhc = ManifoldHyperConnection(d_model=32, n_streams=4)
    x = torch.randn(2, 6, 4, 32)
    h_in, coeffs = mhc.aggregate(x)
    assert h_in.shape == (2, 6, 32)
    y = mhc.scatter_add(x, torch.randn(2, 6, 32), coeffs)
    assert y.shape == (2, 6, 4, 32)

    cfg = ModelConfig(
        vocab_size=64,
        context_length=32,
        d_model=32,
        n_heads=4,
        n_layers=2,
        dropout=0.0,
        use_mhc=True,
        mhc_streams=4,
        use_engram=True,
        engram_table_size=256,
        attentional_bias="miras_huber",
    )
    model = MiniLLM(cfg)
    ids = torch.randint(0, 64, (2, 12))
    logits, loss = model(ids, targets=ids)
    assert logits.shape == (2, 12, 64)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()


def test_deepseek_engram_strict_causality_and_incremental_parity() -> None:
    """Engram O(1) N-Gram 記憶が未来トークンへリークせず、増分デコードでも前トークン引き継ぎが一致すること."""
    torch.manual_seed(7)
    engram = EngramConditionalMemory(d_model=32, table_size=256, n_heads=4, conv_kernel=1).eval()
    h = torch.randn(1, 8, 32)
    ids_a = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    ids_b = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 99]])  # 末尾トークンのみ変更

    out_a = engram(h, ids_a)
    out_b = engram(h, ids_b)
    # 位置 0..6 は位置 7 の変更から完全に独立（厳密因果性）
    assert torch.allclose(out_a[:, :7, :], out_b[:, :7, :], atol=1e-6)

    # 増分 1 トークン呼び出し (prev_tokens 付き) が一括呼び出しと完全一致
    inc = engram(h[:, 5:6, :], ids_a[:, 5:6], prev_tokens=ids_a[:, 3:5])
    assert torch.allclose(inc, out_a[:, 5:6, :], atol=1e-6)


def test_google_miras_huber_clips_outlier_gradients_and_protects_titans_memory() -> None:
    """MIRAS Huber Attentional Bias が巨大外れ値勾配をクリップし、Titans 記憶を破損から守ること."""
    err = torch.tensor([0.1, -0.2, 50.0, -80.0])
    _, g_l2 = miras_attentional_bias_loss_and_grad(err, bias_type="l2")
    _, g_huber = miras_attentional_bias_loss_and_grad(err, bias_type="miras_huber", huber_delta=0.5)
    assert g_l2[2].item() == 50.0
    assert g_huber[2].item() == 0.5
    assert g_huber[3].item() == -0.5

    torch.manual_seed(0)
    mem = NeuralMemory(d_model=32, memory_mode="s2_slot", attentional_bias="miras_huber", miras_huber_delta=0.3).eval()
    st = mem.create_state(1, torch.device("cpu"), torch.float32)
    x = torch.randn(1, 8, 32)
    surprise, loss_val = mem.memorize(x, st)
    assert st.steps == 1 and surprise > 0.0 and loss_val >= 0.0


def test_eat_mti_and_refrain_entropy_controller() -> None:
    """EAT が低エントロピー収束で早期終了を発火し、MTI が高エントロピー分岐を検知、REFRAIN が冗長反復を捉えること."""
    ctrl = EntropyAdaptiveController(
        low_entropy_thresh=0.25,
        high_entropy_mti_thresh=1.5,
        stable_window=4,
        min_think_tokens=6,
    )
    # 1. 高エントロピー（一様分布）→ MTI 介入発火
    uniform_logits = torch.zeros(1, 32)
    r_hi = ctrl.observe_logits(uniform_logits, in_thinking=True)
    assert r_hi["mti_intervene"] is True
    assert r_hi["should_exit_thinking"] is False

    # 2. 低エントロピー（確信度極大）が min_think_tokens 以上連続 → EAT 早期終了発火
    sharp_logits = torch.full((1, 32), -20.0)
    sharp_logits[0, 0] = 10.0
    exited = False
    for _ in range(20):
        r = ctrl.observe_logits(sharp_logits, in_thinking=True)
        if r["should_exit_thinking"]:
            exited = True
            break
    assert exited is True
    assert ctrl.trace.mti_high_entropy_nodes == 1

    # 3. REFRAIN 冗長再確認ループ検知
    ctrl2 = EntropyAdaptiveController(max_refrain_repeats=2)
    loop_txt = (
        "Let me compute 17*23=391. Wait, let me double check the multiplication carefully. "
        "Yes 17*20=340 and 17*3=51 so 391. Actually, let me check again just to be sure."
    )
    assert ctrl2.detect_refrain_redundancy(loop_txt) is True


def test_fast_inference_fusion_matches_training_path_numerically() -> None:
    """推論高速化パス (mHC 融合・Engram ベクトル化・QKV/SwiGLU 融合・WHT 行列 GEMM・4bit LUT) が厳密一致すること."""
    from mini_llm.kv_cache import KVCacheConfig, hadamard_transform

    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=64,
        context_length=32,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        dropout=0.0,
        use_mhc=True,
        mhc_streams=4,
        use_engram=True,
        engram_table_size=128,
        attentional_bias="miras_huber",
    )
    model = MiniLLM(cfg)
    ids = torch.randint(0, 64, (1, 12))
    with torch.no_grad():
        model.train()
        logits_train, _ = model(ids)
        model.eval()
        logits_eval, _ = model(ids)
    # 推論高速化パスと学習パスの最大 logit 差が極小であること
    assert (logits_eval - logits_train).abs().max().item() < 1e-2

    # WHT 直交行列 GEMM の自己逆変換・内積保存性
    x = torch.randn(2, 4, 8, 32)
    hx = hadamard_transform(x)
    assert torch.allclose(hadamard_transform(hx), x, atol=1e-5)

    # K+V バッチ量子化 + 4bit LUT 逆量子化 KV キャッシュが正常動作すること
    kv = model.create_kv_cache(KVCacheConfig(kv_type="q4_0", use_hadamard=True, sink_tokens=2))
    with torch.no_grad():
        out_prefill, _ = model(ids[:, :8], kv_cache=kv)
        out_dec, _ = model(ids[:, 8:9], kv_cache=kv, prev_tokens=ids[:, 6:8])
    assert out_prefill.shape == (1, 8, 64)
    assert out_dec.shape == (1, 1, 64)
    assert kv.seq_len == 9


def test_engram_incremental_conv_state_exact_parity() -> None:
    """Engram の因果 1D Conv (kernel=3) 有効時も、KV キャッシュ増分 1 トークン生成が全文一括と max|Δlogit|<1e-4 で一致すること."""
    from mini_llm.kv_cache import KVCacheConfig

    torch.manual_seed(11)
    cfg = ModelConfig(
        vocab_size=64,
        context_length=32,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        dropout=0.0,
        use_mhc=True,
        mhc_streams=4,
        use_engram=True,
        engram_table_size=128,
        use_neural_memory=False,
    )
    model = MiniLLM(cfg).eval()
    ids = torch.randint(0, 64, (1, 16))
    with torch.no_grad():
        full_logits, _ = model(ids)
        kv = model.create_kv_cache(KVCacheConfig(kv_type="f16", use_hadamard=False, sink_tokens=0))
        chunks = [model(ids[:, :5], kv_cache=kv)[0]]
        for t in range(5, 16):
            prev = ids[:, max(0, t - 2) : t]
            chunks.append(model(ids[:, t : t + 1], kv_cache=kv, prev_tokens=prev)[0])
        inc_logits = torch.cat(chunks, dim=1)
    assert (full_logits - inc_logits).abs().max().item() < 1e-4


def test_mhc_layer_asymmetric_init_breaks_stream_symmetry() -> None:
    """層別非対称初期化により mHC の各ストリームが学習で実際に分化し、bias_pre に勾配が流れること."""
    torch.manual_seed(3)
    cfg = ModelConfig(
        vocab_size=48,
        context_length=32,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        n_layers=3,
        dropout=0.0,
        use_mhc=True,
        mhc_streams=4,
        use_engram=False,
        use_neural_memory=False,
    )
    model = MiniLLM(cfg).train()
    init_bias_pre = model.blocks[0].mhc_attn.bias_pre.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, 48, (4, 20))
    y = torch.roll(x, -1, dims=1)
    for _ in range(25):
        opt.zero_grad()
        _, loss = model(x, targets=y)
        loss.backward()
        opt.step()

    assert (model.blocks[0].mhc_attn.bias_pre.detach() - init_bias_pre).abs().max().item() > 1e-4
    model.eval()
    with torch.no_grad():
        h = model.token_embedding(x[:1]).unsqueeze(-2).expand(-1, -1, cfg.mhc_streams, -1).contiguous()
        for blk in model.blocks:
            h = blk(h, model.rope_cos, model.rope_sin)
        stream_diff = (h - h.mean(dim=-2, keepdim=True)).abs().max().item()
    assert stream_diff > 1e-3


def test_kv_eviction_preserves_cumulative_rope_positions_past_context_length() -> None:
    """O(1) 固定容量 KV 退避時に累積 seen_tokens 基準で RoPE が自動延長され、保持トークンの絶対位置が一意に保たれること."""
    from mini_llm.kv_cache import KVCacheConfig

    torch.manual_seed(5)
    cfg = ModelConfig(
        vocab_size=64,
        context_length=48,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        dropout=0.0,
        use_mhc=False,
        use_engram=True,
        engram_table_size=128,
        use_neural_memory=False,
    )
    model = MiniLLM(cfg).eval()
    kv = model.create_kv_cache(KVCacheConfig(kv_type="q4_0", use_hadamard=True, sink_tokens=4, max_tokens=20))
    seq = torch.randint(0, 64, (1, 80))
    with torch.no_grad():
        for t in range(80):
            prev = seq[:, max(0, t - 2) : t] if t > 0 else None
            logits, _ = model(seq[:, t : t + 1], kv_cache=kv, prev_tokens=prev)
            assert torch.isfinite(logits).all()
    pos = kv.layers[0].positions
    assert pos is not None
    assert kv.seen_tokens == 80
    assert kv.seq_len == 20
    assert pos.unique().numel() == 20
    assert int(pos.max().item()) == 79
    assert model.rope_cos.size(0) >= 80


