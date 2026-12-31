"""MiniLLM（PHOTON Edition）の単体テスト."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mini_llm.dataset import TokenDataset
from mini_llm.eval_kv import evaluate_kv_nll
from mini_llm.hyper_lora import HyperLoRA, train_hyper_lora
from mini_llm.kv_cache import KVCacheConfig, hadamard_transform
from mini_llm.model import MiniLLM, ModelConfig
from mini_llm.retrieval import DocumentIndex, extract_question_block, parse_search_command
from mini_llm.tokenizer import ByteBPETokenizer
from mini_llm.weight_space import train_weight_vae
from mini_llm.weight_surgery import apply_outlier_smoothing_patch, diagnose_model


def test_bpe_tokenizer_roundtrip_and_persistence(tmp_path: Path) -> None:
    corpus = (
        "ある晴れた朝、小さなロボットが窓辺で星を数えていました。\n"
        "ロボットは言葉を学び、自分の物語を紡ぎ始めました。\n"
        "Hello AI world! 2026年、自作LLMの実験を始めよう。\n"
    ) * 10

    tok = ByteBPETokenizer()
    tok.train(corpus, vocab_size=360, verbose=False)
    assert tok.vocab_size <= 360
    assert tok.vocab_size > 261

    samples = [
        "小さなロボットが星を数えていました。",
        "未知の文字でも大丈夫: 🦀✨🚀 & Python 3.12!",
        "<|user|>こんにちは<|assistant|>はじめまして！<|eos|>",
    ]
    for text in samples:
        ids = tok.encode(text)
        assert tok.decode(ids, skip_special_tokens=False) == text

    save_path = tmp_path / "tokenizer.json"
    tok.save(save_path)
    loaded = ByteBPETokenizer.load(save_path)
    for text in samples:
        assert loaded.encode(text) == tok.encode(text)
        assert loaded.decode(loaded.encode(text), skip_special_tokens=False) == text


def test_hadamard_orthogonality() -> None:
    """Walsh-Hadamard 変換が自己逆変換かつ内積保存であることを確認."""
    torch.manual_seed(0)
    x = torch.randn(2, 4, 16, 32)
    y = torch.randn(2, 4, 16, 32)

    hx = hadamard_transform(x)
    hy = hadamard_transform(y)
    # 2回かけると元に戻る
    assert torch.allclose(hadamard_transform(hx), x, atol=1e-5)
    # 内積が保存される（Attention スコアを歪めない）
    dot_orig = (x * y).sum(dim=-1)
    dot_rot = (hx * hy).sum(dim=-1)
    assert torch.allclose(dot_orig, dot_rot, atol=1e-4)


def test_kv_cache_exact_parity_and_compression() -> None:
    """f16 KV キャッシュ増分デコードがキャッシュ無し順伝播と一致し、q4_0 で大幅圧縮されることを確認."""
    torch.manual_seed(42)
    config = ModelConfig.preset("tiny", vocab_size=320, context_length=64)
    model = MiniLLM(config).eval()
    assert config.use_qk_norm is True
    assert config.n_kv_heads == 2  # GQA 有効

    seq = torch.randint(0, config.vocab_size, (1, 24))
    with torch.no_grad():
        logits_full, _ = model(seq)

        # Prefill 16 トークン + 1トークンずつ8回増分デコード
        cache_f16 = model.create_kv_cache(KVCacheConfig(kv_type="f16"))
        logits_p, _ = model(seq[:, :16], kv_cache=cache_f16)
        step_logits = [logits_p]
        for t in range(16, 24):
            lg, _ = model(seq[:, t : t + 1], kv_cache=cache_f16)
            step_logits.append(lg)
        logits_cached = torch.cat(step_logits, dim=1)

        assert torch.allclose(logits_full, logits_cached, atol=2e-2)

        # q4_0 + WHT + Sink 保護は f16 より明確に省メモリ
        cache_q4 = model.create_kv_cache(KVCacheConfig(kv_type="q4_0", use_hadamard=True, sink_tokens=4))
        model(seq, kv_cache=cache_q4)
        assert cache_q4.memory_bytes() < cache_f16.memory_bytes() * 0.55


def test_mini_llm_forward_and_generate_with_q4_kv() -> None:
    config = ModelConfig.preset("tiny", vocab_size=320, context_length=64)
    model = MiniLLM(config)
    assert model.lm_head.weight is model.token_embedding.weight

    x = torch.randint(0, config.vocab_size, (2, 16))
    y = torch.randint(0, config.vocab_size, (2, 16))
    logits, loss = model(x, y)
    assert logits.shape == (2, 16, config.vocab_size)
    assert loss is not None and loss.item() > 0

    prompt = torch.randint(0, config.vocab_size, (1, 12))
    streamed: list[int] = []
    stats: dict = {}
    out = model.generate(
        prompt,
        max_new_tokens=20,
        temperature=0.8,
        top_k=20,
        top_p=0.9,
        on_token=streamed.append,
        kv_config=KVCacheConfig(kv_type="q4_0", use_hadamard=True, sink_tokens=4),
        return_cache_stats=stats,
    )
    assert out.shape == (1, 32)
    assert len(streamed) == 20
    assert stats["memory_bytes"] > 0


def test_photon_retrieval_question_preservation_and_search() -> None:
    """PHOTON 研究ノウハウ: 質問ブロック保持・質問行除外・_search / _grep 動作を確認."""
    prompt = (
        "倉庫の記録を元に答えてください。\n\n"
        "非常口の前に段ボールが置かれていたのは何番ですか？\n"
        "(A) 12番\n(B) 58番\n(C) 99番\n\n"
        "Format your response as follows: The correct answer is (X)."
    )
    q_rank, kept = extract_question_block(prompt)
    assert "非常口" in q_rank
    assert "(B) 58番" in kept
    assert "Format your response" in kept

    doc = "\n".join(
        [
            "記録012: 屋根の雨漏りを修理した。",
            "記録024: 床の油で足を滑らせた。",
            "記録058: 非常口の前に段ボールが積まれていた。",
            "記録099: 照明の電球をLEDに交換した。",
            "非常口の前に段ボールが置かれていたのは何番ですか？",  # 質問行そのもの
        ]
    )
    tok = ByteBPETokenizer()
    tok.train(doc, vocab_size=300, verbose=False)
    idx = DocumentIndex(doc, tok)

    # 質問行そのものが結果から除外され、記録058が1位になること
    hits = idx.search(q_rank, top_k=3, exclude_query=q_rank)
    assert hits and "記録058" in hits[0].text
    assert all("何番ですか" not in h.text for h in hits)

    # _grep の OR 検索とコマンドパース
    assert parse_search_command("_grep 非常口|段ボール") == ("grep", "非常口|段ボール")
    assert parse_search_command("_ search 停電 電気") == ("search", "停電 電気")
    grep_hits = idx.grep("非常口|段ボール", exclude_query=q_rank)
    assert len(grep_hits) == 1 and "記録058" in grep_hits[0].text


def test_kv_eval_block_nll() -> None:
    torch.manual_seed(0)
    config = ModelConfig.preset("tiny", vocab_size=300, context_length=64)
    model = MiniLLM(config).eval()
    tokens = torch.randint(0, 300, (64,)).tolist()

    res_f16 = evaluate_kv_nll(model, tokens, KVCacheConfig(kv_type="f16"), torch.device("cpu"), chunk_size=16, block_size=32)
    res_q4 = evaluate_kv_nll(model, tokens, KVCacheConfig(kv_type="q4_0", use_hadamard=True, sink_tokens=4), torch.device("cpu"), chunk_size=16, block_size=32)
    assert len(res_f16.block_nlls) == 2
    assert res_q4.memory_bytes < res_f16.memory_bytes


def test_mini_llm_learns_pattern() -> None:
    torch.manual_seed(0)
    text = ("こんにちは、自作AIです。ニューラルネットワークで言葉を学びます。\n" * 40)
    tok = ByteBPETokenizer()
    tok.train(text, vocab_size=320, verbose=False)
    ds = TokenDataset.from_text(text, tok, val_ratio=0.1)

    config = ModelConfig(vocab_size=tok.vocab_size, context_length=32, d_model=64, n_heads=4, n_kv_heads=2, n_layers=2, dropout=0.0)
    model = MiniLLM(config)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    x0, y0 = ds.sample_batch("train", batch_size=8, context_length=32, device=torch.device("cpu"))
    _, initial_loss = model(x0, y0)
    assert initial_loss is not None

    for _ in range(40):
        x, y = ds.sample_batch("train", batch_size=8, context_length=32, device=torch.device("cpu"))
        opt.zero_grad()
        _, loss = model(x, y)
        assert loss is not None
        loss.backward()
        opt.step()

    _, final_loss = model(x0, y0)
    assert final_loss is not None
    assert final_loss.item() < initial_loss.item() * 0.5


def test_context_length_guard() -> None:
    config = ModelConfig.preset("tiny", vocab_size=300, context_length=16)
    model = MiniLLM(config)
    with pytest.raises(ValueError):
        model(torch.zeros((1, 17), dtype=torch.long))


def test_titans_neural_memory_updates_at_test_time() -> None:
    """Titans / TTT: 推論時の驚き度ベース Fast Weights 更新で連想記憶損失が下がることを確認."""
    torch.manual_seed(0)
    config = ModelConfig.preset("tiny", vocab_size=300, context_length=64)
    model = MiniLLM(config).eval()
    assert config.use_neural_memory is True

    x = torch.randint(0, 300, (1, 16))
    mem_state = model.create_memory_state(batch_size=1, device=torch.device("cpu"))

    with torch.no_grad():
        model(x, memory_state=mem_state, update_memory=True)
        loss1 = sum(s.last_loss for s in mem_state.active_layers) / len(mem_state.active_layers)
        for _ in range(4):
            model(x, memory_state=mem_state, update_memory=True)
        loss5 = sum(s.last_loss for s in mem_state.active_layers) / len(mem_state.active_layers)

    assert mem_state.active_layers[0].steps == 5
    assert loss5 < loss1


def test_doc_to_lora_and_theta_weight_space() -> None:
    """Doc-to-LoRA 生成 + Theta Weight-Space VAE（圧縮・合成・潜在空間高速最適化）の一連動作を確認."""
    torch.manual_seed(7)
    docs = [
        "ある晴れた朝、海辺の工房で時計職人のユウは青い光のAI端末を起動した。波の音が静かに響く。" * 4,
        "図書館の閲覧室で学生のレンはニューラルネットワークのアテンション行列をノートに書き出した。" * 4,
        "森の奥の古い天文台で銀色の猫のルナは夜空のオリオン座と流星群を静かに眺めていた。" * 4,
    ]
    tok = ByteBPETokenizer()
    tok.train("\n".join(docs), vocab_size=320, verbose=False)

    config = ModelConfig(
        vocab_size=tok.vocab_size,
        context_length=64,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        dropout=0.0,
        use_neural_memory=True,
    )
    model = MiniLLM(config)
    device = torch.device("cpu")

    # 1. Doc-to-LoRA 学習とワンショット生成
    hyper, d2l = train_hyper_lora(model, tok, docs, device=device, rank=2, steps=20, lr=3e-3, context_length=48)
    assert d2l["hyper_lora_loss"] < d2l["base_loss"]

    patches = [hyper.generate_from_text(model, tok, d, device, label=f"d{i}") for i, d in enumerate(docs)]
    # フック適用後に本体重みが汚れていないこと
    w_before = model.blocks[0].attn.q_proj.weight.clone()
    with patches[0].apply_to(model):
        model(torch.randint(0, tok.vocab_size, (1, 16)))
    assert torch.equal(w_before, model.blocks[0].attn.q_proj.weight)

    # 2. Theta 風 WeightSpaceVAE（圧縮・補間・潜在空間高速最適化）
    vae, vae_metrics = train_weight_vae(patches, device=device, token_dim=64, latent_dim=16, steps=40, lr=5e-3)
    assert vae_metrics["compression_ratio"] > 10.0

    blended = vae.interpolate(patches[0], patches[1], alpha=0.5)
    assert blended.total_params() == patches[0].total_params()

    ids = tok.encode(docs[2])[:49]
    x = torch.tensor([ids[:-1]], dtype=torch.long)
    y = torch.tensor([ids[1:]], dtype=torch.long)
    _, ref = vae.refine_in_latent_space(model, patches[0], x, y, steps=12, lr=0.2)
    assert ref["refined_loss"] < ref["init_loss"]


def test_weight_surgery_diagnose_and_safe_patch() -> None:
    """Weight-Space Programming: 再学習なしの診断と安全ロールバック付きパッチを確認."""
    torch.manual_seed(0)
    config = ModelConfig.preset("tiny", vocab_size=300, context_length=64)
    model = MiniLLM(config).eval()
    tokens = torch.randint(0, 300, (64,)).tolist()

    diag = diagnose_model(model, tokens, torch.device("cpu"))
    assert len(diag.layers) == config.n_layers
    assert diag.max_kv_peak_to_rms > 0

    # 意図的に1か所だけ巨大な外れ値スパイクを仕込んでパッチが検知・平滑化できるか検証
    with torch.no_grad():
        model.blocks[0].attn.v_proj.weight[0, 0] = 5.0
    res = apply_outlier_smoothing_patch(model, tokens, torch.device("cpu"), sigma_clip=4.0)
    assert res["clipped_weights"] >= 1


def test_large_preset_and_bf16_resume(tmp_path: Path) -> None:
    """large プリセットの構成と bf16 軽量保存・ロード互換性を確認."""
    cfg = ModelConfig.preset("large", vocab_size=4096, context_length=1024)
    assert cfg.n_layers == 12
    assert cfg.n_kv_heads == 2
    assert cfg.use_qk_norm is True
    assert cfg.use_neural_memory is True

    # 小さめモデルで bf16 チェックポイント保存 -> load_state_dict 復元を検証
    small_cfg = ModelConfig.preset("tiny", vocab_size=300, context_length=32)
    model = MiniLLM(small_cfg)
    from mini_llm.train import save_checkpoint

    ckpt_path = tmp_path / "best.pt"
    save_checkpoint(ckpt_path, model, small_cfg, step=10, best_val_loss=1.23, save_bf16=True)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert loaded["model_state_dict"]["token_embedding.weight"].dtype == torch.bfloat16

    restored = MiniLLM(ModelConfig.from_dict(loaded["model_config"]))
    restored.load_state_dict(loaded["model_state_dict"])
    assert restored.token_embedding.weight.dtype == torch.float32


def test_o1_merc_kv_eviction_constant_memory_and_zero_nan() -> None:
    """Merc / H2O 型 O(1) 固定容量 KV キャッシュが長大ストリームでもメモリ一定・NaNゼロを保つことを検証."""
    from mini_llm.kv_cache import KVCacheConfig, LayerKVCache

    cfg = KVCacheConfig(kv_type="q4_0", use_hadamard=True, sink_tokens=4, max_tokens=32, heavy_hitter_ratio=0.25)
    cache = LayerKVCache(cfg, head_dim=32)

    mem_after_fill: int | None = None
    for step in range(25):
        k = torch.randn(1, 2, 16, 32)
        v = torch.randn(1, 2, 16, 32)
        # 重要トークン（高ノルム）を混ぜても NaN なく保持されること
        if step == 1:
            k[:, :, 0, :] *= 10.0
        k_all, v_all = cache.update(k, v)
        assert torch.isfinite(k_all).all() and torch.isfinite(v_all).all()
        assert cache.length <= 32
        if step >= 2:
            if mem_after_fill is None:
                mem_after_fill = cache.memory_bytes()
            else:
                assert cache.memory_bytes() == mem_after_fill

    assert cache.seen_tokens == 25 * 16 == 400
    assert cache.length == 32


def test_mini_llm_recurrent_depth_and_test_time_scaling() -> None:
    """Recurrent Depth (重み共有ループ思考) の層展開・KVキャッシュ一致・推論時ループ拡張を検証."""
    cfg_dense = ModelConfig(vocab_size=64, context_length=32, d_model=64, n_heads=4, n_layers=8, dropout=0.0, use_neural_memory=False)
    cfg_rec = ModelConfig(
        vocab_size=64,
        context_length=32,
        d_model=64,
        n_heads=4,
        n_layers=4,
        dropout=0.0,
        use_neural_memory=False,
        recurrent_steps=3,
    )
    m_dense = MiniLLM(cfg_dense)
    m_rec = MiniLLM(cfg_rec)
    # 物理4層×3ループで実効8層（Prelude 1 + Core 2x3 + Coda 1 = 8）なのにパラメータは約半分！
    assert m_rec.effective_depth() == 8 == m_dense.effective_depth()
    assert m_rec.num_parameters() < m_dense.num_parameters() * 0.65

    # KV キャッシュ有無の完全数値一致と、推論時の動的ループ拡張 (k=4 -> 実効10層) を確認
    m_rec.eval()
    x = torch.randint(0, 64, (1, 10))
    with torch.no_grad():
        out_nocache = m_rec.generate(x, max_new_tokens=5, temperature=0.0, use_kv_cache=False, use_neural_memory=False)
        out_cache = m_rec.generate(x, max_new_tokens=5, temperature=0.0, use_kv_cache=True, use_neural_memory=False)
        assert torch.equal(out_nocache, out_cache)
        # テスト時だけ recurrent_steps=4 へ動的拡張してもエラーなく動作すること
        out_deep = m_rec.generate(x, max_new_tokens=4, temperature=0.0, use_kv_cache=True, use_neural_memory=False, recurrent_steps=4)
        assert out_deep.shape == (1, 14)


def test_s2_titans_memory_modes_and_slot_isolation() -> None:
    """S^2-Titans（s2_sparse / s2_ternary / s2_slot）の動作・スロット予約・MiniLLM統合を検証."""
    from mini_llm.neural_memory import NeuralMemory

    torch.manual_seed(7)
    x1 = torch.randn(1, 16, 64)
    x2 = torch.randn(1, 16, 64)

    for mode in ("dense", "s2_sparse", "s2_ternary", "s2_slot"):
        mem = NeuralMemory(d_model=64, d_mem=32, base_lr=1.5, memory_mode=mode, s2_keep_frac=0.20, s2_drop_svd=1).eval()
        st = mem.create_state(1, torch.device("cpu"), torch.float32)
        out1 = mem(x1, state=st, update_memory=True)
        out2 = mem(x2, state=st, update_memory=True)
        assert torch.isfinite(out1).all() and torch.isfinite(out2).all()
        assert st.steps == 2
        if mode == "s2_slot":
            assert st.slot_mask1 is not None and st.slot_mask1.any()
            assert st.slot_mask2 is not None and st.slot_mask2.any()

    # ModelConfig 経由の MiniLLM 統合と保存・復元互換
    cfg = ModelConfig(
        vocab_size=64,
        context_length=32,
        d_model=64,
        n_heads=4,
        n_layers=2,
        dropout=0.0,
        use_neural_memory=True,
        memory_mode="s2_slot",
        s2_keep_frac=0.15,
        s2_drop_svd=1,
    )
    cfg2 = ModelConfig.from_dict(cfg.to_dict())
    assert cfg2.memory_mode == "s2_slot"
    model = MiniLLM(cfg2).eval()
    st_m = model.create_memory_state(1, torch.device("cpu"))
    seq = torch.randint(0, 64, (1, 12))
    with torch.no_grad():
        logits, _ = model(seq, memory_state=st_m, update_memory=True)
        assert logits.shape == (1, 12, 64) and torch.isfinite(logits).all()


def test_meta_ttt_trains_kv_gates_and_preserves_causality() -> None:
    """meta_train_chunks>1 で k_proj/v_proj/gate_proj に勾配が流れ、かつ因果性（未来リークゼロ）を保つことを検証."""
    torch.manual_seed(123)
    cfg = ModelConfig(
        vocab_size=64,
        context_length=32,
        d_model=64,
        n_heads=4,
        n_layers=2,
        dropout=0.0,
        use_neural_memory=True,
        memory_mode="s2_ternary",
        s2_keep_frac=0.25,
        meta_train_chunks=4,
    )
    model = MiniLLM(cfg)
    x = torch.randint(0, 64, (2, 24))
    y = torch.randint(0, 64, (2, 24))

    # 1. 事前学習で k_proj / v_proj / gate_proj に確実に非ゼロ勾配が流れること
    _, loss = model(x, y)
    assert loss is not None
    loss.backward()
    nm = model.blocks[0].neural_memory
    assert nm is not None
    for pname in ("k_proj", "v_proj", "q_proj", "gate_proj", "out_proj"):
        grad = getattr(nm, pname).weight.grad
        assert grad is not None and float(grad.abs().sum().item()) > 0.0, f"{pname} got zero grad!"

    # 2. 厳密な因果性: 後半トークンを書き換えても前半チャンクの出力 logits は完全一致すること
    model.eval()
    x_mod = x.clone()
    x_mod[:, 12:] = (x_mod[:, 12:] + 1) % 64
    with torch.no_grad():
        lg1, _ = model(x)
        lg2, _ = model(x_mod)
    assert torch.allclose(lg1[:, :12, :], lg2[:, :12, :], atol=1e-5)


def test_titans_cross_chunk_differentiable_memory_and_s2_slot_nonsaturation() -> None:
    """チャンク跨ぎ微分可能 Fast Weights 引き継ぎで全射影に勾配が届き、s2_slot が 20 ステップ連続更新でも飽和しないこと."""
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=48,
        context_length=16,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        dropout=0.0,
        use_neural_memory=True,
        memory_mode="s2_slot",
        attentional_bias="miras_huber",
    )
    model = MiniLLM(cfg).train()
    st = model.create_memory_state(2, device=torch.device("cpu"), differentiable=True)
    c0 = torch.randint(0, 48, (2, 16))
    c1 = torch.randint(0, 48, (2, 16))
    _, _ = model(c0, memory_state=st, update_memory=True)
    _, loss = model(c1, targets=c1, memory_state=st, update_memory=False)
    assert loss is not None
    loss.backward()
    nm = model.blocks[0].neural_memory
    assert nm is not None
    for pname in ("k_proj", "v_proj", "q_proj", "gate_proj"):
        g = getattr(nm, pname).weight.grad
        assert g is not None and float(g.abs().sum().item()) > 0.0

    # 20 ステップ連続更新しても s2_slot が ±1.5 に張り付かず循環利用されること
    model.eval()
    st_eval = model.create_memory_state(1, device=torch.device("cpu"))
    with torch.no_grad():
        for _ in range(20):
            x = torch.randn(1, 8, 32) * 0.8
            nm.memorize(x, st_eval.layers[0])
    lst = st_eval.layers[0]
    assert lst is not None and lst.slot_mask1 is not None
    assert float((lst.w1.abs() >= 1.49).float().mean().item()) < 0.05
    assert float(lst.slot_mask1.float().mean().item()) < 0.99

