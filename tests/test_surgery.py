"""Qwen 分解・冗長層切除・Titans 外科移植・回復学習の単体テスト."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.surgery.graft import (
    TitansGraftedLayer,
    analyze_layer_importance,
    graft_titans_layers,
    heal_grafted_model,
    prune_layers,
    select_layers_to_drop,
    set_titans_test_time_mode,
)


class _DummyDecoderLayer(nn.Module):
    def __init__(self, hidden: int, scale: float, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = SimpleNamespace(layer_idx=layer_idx)
        self.norm = nn.LayerNorm(hidden)
        self.fc = nn.Linear(hidden, hidden, bias=False)
        with torch.no_grad():
            self.fc.weight.mul_(scale)

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        return (hidden_states + self.fc(self.norm(hidden_states)),)


class _DummyQwenLikeModel(nn.Module):
    """Qwen3 と同じ model.layers + config.num_hidden_layers 構造を持つテスト用モデル."""

    def __init__(self, vocab: int = 128, hidden: int = 64, scales: list[float] | None = None) -> None:
        super().__init__()
        scales = scales or [1.0, 1.0, 0.001, 0.8, 0.002, 0.9, 1.0, 1.0]
        self.config = SimpleNamespace(num_hidden_layers=len(scales), hidden_size=hidden)
        self.embed = nn.Embedding(vocab, hidden)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_DummyDecoderLayer(hidden, sc, i) for i, sc in enumerate(scales)])
        self.model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, use_cache: bool = False):
        h = self.embed(input_ids)
        for layer in self.model.layers:
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
        logits = self.lm_head(self.model.norm(h))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return SimpleNamespace(logits=logits, loss=loss)


class _DummyTokenizer:
    def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 64):
        ids = [max(1, ord(c) % 120) for c in text[:max_length]]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def test_layer_importance_pruning_titans_graft_and_heal() -> None:
    torch.manual_seed(0)
    # 層2と層4だけ意図的にほぼ恒等写像（極小スケール = 冗長層）にする
    model = _DummyQwenLikeModel(scales=[0.6, 0.6, 0.0005, 0.5, 0.0008, 0.5, 0.6, 0.6])
    tok = _DummyTokenizer()
    texts = ["hello world neural network model surgery test " * 2, "pytorch titans memory grafting test " * 2]
    dev = torch.device("cpu")

    # 1. 重要度解析で冗長な層2・層4が正確に特定されること
    scores = analyze_layer_importance(model, tok, texts, dev, protect_first=2, protect_last=2)
    drop = select_layers_to_drop(scores, num_drop=2)
    assert drop == [2, 4]

    # 2. 層切除後に層数と layer_idx が正しく再採番されること
    prune_layers(model, drop)
    assert model.config.num_hidden_layers == 6
    assert [l.self_attn.layer_idx for l in model.model.layers] == [0, 1, 2, 3, 4, 5]

    # 3. Titans 外科移植（ゼロ初期化ゲート）直後は元モデルの出力と完全数値一致すること
    x = tok(texts[0])["input_ids"]
    with torch.no_grad():
        before_logits = model(x).logits.clone()

    grafted = graft_titans_layers(model, every_n=2, d_mem=32)
    assert grafted == [2, 4]
    assert isinstance(model.model.layers[2], TitansGraftedLayer)

    with torch.no_grad():
        after_logits = model(x).logits
    assert torch.allclose(before_logits, after_logits, atol=1e-5)

    # 4. 回復学習（Healing）で損失が確実に下がること（同一テキスト評価で比較）
    from mini_llm.surgery.graft import evaluate_causal_nll

    nll_before_heal = evaluate_causal_nll(model, tok, texts, dev)
    curve = heal_grafted_model(model, tok, texts, dev, steps=18, lr=5e-3)
    assert len(curve) == 18
    nll_after_heal = evaluate_causal_nll(model, tok, texts, dev)
    assert nll_after_heal < nll_before_heal

    # 5. 推論時の Titans オンライン記憶更新がエラーなく動作すること
    set_titans_test_time_mode(model, enabled=True, reset=True)
    with torch.no_grad():
        model(x)
    assert model.model.layers[2]._runtime_state is not None
    assert model.model.layers[2]._runtime_state.steps == 1


def test_azr_challenger_verifier_and_dapo_loss() -> None:
    """AZR 自己出題のサンドボックス審判（正常問題採用・バグ/危険コード棄却）と DAPO 非対称クリップ損失を検証."""
    import torch
    from mini_llm.surgery.evolve_azr_dapo import dapo_token_loss, parse_challenger_json, verify_challenger_task

    good = parse_challenger_json(
        '{"id":"sum_even","prompt":"整数リストの偶数和を O(N) で返す sum_even(nums: list[int]) -> int を実装してください（空は0）。",'
        '"reference_code":"def sum_even(nums):\\n    return sum(x for x in nums if x % 2 == 0)",'
        '"tests":"assert sum_even([])==0\\nassert sum_even([1,2,3,4])==6\\nassert sum_even([-2,5])==-2"}'
    )
    assert good is not None
    ok, reason = verify_challenger_task(good)
    assert ok is True and reason == "ok"

    bad_ref = dict(good, tests="assert sum_even([2,4])==999\nassert sum_even([])==0\nassert sum_even([1])==0")
    ok_b, _ = verify_challenger_task(bad_ref)
    assert ok_b is False

    unsafe = dict(good, reference_code="import os\ndef sum_even(nums): return 0")
    ok_u, reason_u = verify_challenger_task(unsafe)
    assert ok_u is False and reason_u == "unsafe_code"

    old_lp = torch.tensor([-1.0, -0.5, -0.8])
    cur_lp = torch.tensor([-0.9, -0.45, -0.85], requires_grad=True)
    ref_lp = torch.tensor([-1.0, -0.5, -0.8])
    loss, kl = dapo_token_loss(cur_lp, old_lp, ref_lp, adv=1.0, clip_low=0.20, clip_high=0.28, kl_beta=0.03)
    loss.backward()
    assert cur_lp.grad is not None and torch.isfinite(cur_lp.grad).all()
    assert kl >= 0.0


def test_lora_qr_svd_denoising_and_ties_merge() -> None:
    """QR-SVD 低ランク精製の数学的厳密性と TIES マージ＋モジュール切除を検証."""
    import torch
    from mini_llm.surgery.lora_surgery import ties_merge_loras, transform_lora_state_dict

    torch.manual_seed(0)
    r, d_out, d_in = 8, 24, 16
    A1 = torch.randn(r, d_in)
    B1 = torch.randn(d_out, r)
    A2 = torch.randn(r, d_in)
    B2 = torch.randn(d_out, r)

    sd = {
        "base_model.model.model.language_model.layers.5.mlp.up_proj.lora_A.weight": A1,
        "base_model.model.model.language_model.layers.5.mlp.up_proj.lora_B.weight": B1,
        "base_model.model.model.language_model.layers.5.linear_attn.out_proj.lora_A.weight": A2,
        "base_model.model.model.language_model.layers.5.linear_attn.out_proj.lora_B.weight": B2,
    }
    # 1) SVD top-k=3 が直接 full SVD の上位3特異値再構成と一致すること
    out_sd, stats = transform_lora_state_dict(sd, global_scale=1.0, linear_attn_scale=0.0, svd_top_k=3)
    assert stats["zeroed_modules"] == 1
    assert out_sd["base_model.model.model.language_model.layers.5.linear_attn.out_proj.lora_B.weight"].abs().max() == 0

    full = B1 @ A1
    U, S, Vh = torch.linalg.svd(full, full_matrices=False)
    ref_top3 = (U[:, :3] * S[:3]) @ Vh[:3, :]
    got_top3 = (
        out_sd["base_model.model.model.language_model.layers.5.mlp.up_proj.lora_B.weight"]
        @ out_sd["base_model.model.model.language_model.layers.5.mlp.up_proj.lora_A.weight"]
    )
    assert torch.allclose(got_top3, ref_top3, atol=1e-4)

    # 2) TIES マージが同形状の有限テンソルを返すこと
    merged = ties_merge_loras([(sd, 0.7), (out_sd, 0.3)], density=0.8)
    for k, v in merged.items():
        assert v.shape == sd[k].shape and torch.isfinite(v).all()


def test_structural_svd_llm_beats_naive_svd_and_layer_decompose_shares_weights() -> None:
    """② SVD-LLM (活性化ホワイトニング) が Naive SVD より出力誤差を大幅に減らすこと、③ LayerDecompose が実重みを共有することを検証."""
    import torch
    import torch.nn as nn
    from mini_llm.model import MiniLLM, ModelConfig
    from mini_llm.surgery.structural_compress import (
        SharedBaseWithLoRALinear,
        apply_layer_decompose_sharing,
        count_unique_params,
        factorize_linear_svd,
    )

    torch.manual_seed(42)
    # 偏った入力分布（実LLMの外れ値チャネルを再現）で Naive SVD vs 活性化ホワイトニング SVD-LLM を比較
    scales = torch.cat([torch.full((8,), 12.0), torch.full((56,), 0.3)])
    X = torch.randn(256, 64) * scales
    lin = nn.Linear(64, 48, bias=False)
    Y_true = lin(X)
    cov = (X.T @ X) / X.shape[0]

    naive = factorize_linear_svd(lin, rank=16, cov_xtx=None)
    whitened = factorize_linear_svd(lin, rank=16, cov_xtx=cov)
    err_naive = (Y_true - naive(X)).pow(2).mean().item()
    err_white = (Y_true - whitened(X)).pow(2).mean().item()
    assert err_white < err_naive * 0.5, f"whitened={err_white} should crush naive={err_naive}"

    # LayerDecompose: 隣接層が本当に同じ nn.Parameter を共有してユニークパラメータ数が減ること
    cfg = ModelConfig(vocab_size=64, context_length=32, d_model=64, n_heads=4, n_layers=6, d_ff=128, dropout=0.0, use_neural_memory=False)
    m = MiniLLM(cfg)
    before = count_unique_params(m)
    info = apply_layer_decompose_sharing(m, residual_keep_ratio=0.18, covs=None, protect_edges=1, layer_attr="blocks")
    after = count_unique_params(m)
    assert after < before and info["compression_pct"] > 10.0
    l1 = m.blocks[1].ffn.up_proj
    l2 = m.blocks[2].ffn.up_proj
    assert isinstance(l1, SharedBaseWithLoRALinear) and isinstance(l2, SharedBaseWithLoRALinear)
    assert l1.shared_weight is l2.shared_weight  # 実メモリポインタ共有の確認！
    logits, _ = m(torch.randint(0, 64, (1, 8)))
    assert logits.shape == (1, 8, 64) and torch.isfinite(logits).all()
