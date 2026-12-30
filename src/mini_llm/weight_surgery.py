"""Weight-Space Programming（2026年後半 MIT CSAIL 等）風・重み診断＆直接パッチツール.

勾配降下法（再学習）を使わずに、モデル内部の重みと活性化を検査して
「KV量子化で崩れやすい外れ値スパイク」「極端なノルム偏り」「生成の繰り返し傾向」を診断し、
安全なロールバック機構付きで重みへ直接パッチを当てます。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch

from mini_llm.eval_kv import evaluate_kv_nll
from mini_llm.kv_cache import KVCacheConfig
from mini_llm.model import MiniLLM


@dataclass
class LayerDiagnosis:
    layer_idx: int
    k_peak_to_rms: float
    v_peak_to_rms: float
    ffn_peak_to_rms: float
    weight_outlier_ratio: float


@dataclass
class ModelDiagnosis:
    layers: list[LayerDiagnosis]
    max_kv_peak_to_rms: float
    q4_delta_nll: float
    repetition_ratio: float
    recommendations: list[str]


def _peak_to_rms(t: torch.Tensor) -> float:
    x = t.detach().float()
    rms = x.pow(2).mean().sqrt().clamp(min=1e-8)
    return float((x.abs().max() / rms).item())


def compute_repetition_ratio(token_ids: list[int], ngram: int = 4) -> float:
    """生成トークン列における n-gram の重複率（高いほど繰り返しループ気味）."""
    if len(token_ids) < ngram + 1:
        return 0.0
    grams = [tuple(token_ids[i : i + ngram]) for i in range(len(token_ids) - ngram + 1)]
    unique = len(set(grams))
    return 1.0 - (unique / max(1, len(grams)))


@torch.no_grad()
def diagnose_model(
    model: MiniLLM,
    sample_token_ids: list[int],
    device: torch.device,
) -> ModelDiagnosis:
    """再学習なしでモデルの重み構造・活性化外れ値・KV量子化耐性・反復傾向を診断する."""
    model.eval()
    max_len = min(len(sample_token_ids), model.config.context_length)
    ids = torch.tensor([sample_token_ids[:max_len]], dtype=torch.long, device=device)

    stats: dict[int, dict[str, float]] = {i: {} for i in range(len(model.blocks))}
    handles = []

    for i, block in enumerate(model.blocks):
        def make_hook(idx: int, key: str):
            def hook(_mod, _inp, out):
                stats[idx][key] = _peak_to_rms(out)
            return hook

        handles.append(block.attn.k_proj.register_forward_hook(make_hook(i, "k")))
        handles.append(block.attn.v_proj.register_forward_hook(make_hook(i, "v")))
        handles.append(block.ffn.down_proj.register_forward_hook(make_hook(i, "ffn")))

    try:
        model(ids)
    finally:
        for h in handles:
            h.remove()

    layer_diags: list[LayerDiagnosis] = []
    for i, block in enumerate(model.blocks):
        w_ratio = max(
            _peak_to_rms(block.attn.k_proj.weight),
            _peak_to_rms(block.attn.v_proj.weight),
            _peak_to_rms(block.ffn.down_proj.weight),
        )
        layer_diags.append(
            LayerDiagnosis(
                layer_idx=i,
                k_peak_to_rms=stats[i].get("k", 0.0),
                v_peak_to_rms=stats[i].get("v", 0.0),
                ffn_peak_to_rms=stats[i].get("ffn", 0.0),
                weight_outlier_ratio=w_ratio,
            )
        )

    max_kv = max((max(d.k_peak_to_rms, d.v_peak_to_rms) for d in layer_diags), default=0.0)

    # q4_0 KV 量子化による劣化量を計測
    eval_slice = sample_token_ids[:max_len]
    res_f16 = evaluate_kv_nll(model, eval_slice, KVCacheConfig(kv_type="f16"), device, chunk_size=32, block_size=64)
    res_q4 = evaluate_kv_nll(
        model,
        eval_slice,
        KVCacheConfig(kv_type="q4_0", use_hadamard=True, sink_tokens=4),
        device,
        chunk_size=32,
        block_size=64,
    )
    q4_delta = res_q4.mean_nll - res_f16.mean_nll

    # Greedy 生成で繰り返し傾向を診断
    prompt = ids[:, : min(16, ids.size(1))]
    gen = model.generate(prompt, max_new_tokens=48, temperature=0.0, use_kv_cache=True)
    rep = compute_repetition_ratio(gen[0, prompt.size(1) :].tolist(), ngram=4)

    recs: list[str] = []
    if max_kv > 8.0:
        recs.append(f"KV 外れ値スパイク検出 (peak/RMS={max_kv:.2f}) -> K/V 重み外れ値クリッピングパッチ推奨")
    if q4_delta > 0.05:
        recs.append(f"q4_0 劣化がやや大きめ (ΔNLL={q4_delta:+.4f}) -> K/V 平滑化パッチ推奨")
    if rep > 0.35:
        recs.append(f"繰り返しループ傾向を検出 (4-gram重複率={rep:.1%}) -> 出力ヘッドの極端重み平滑化を推奨")
    if not recs:
        recs.append("健全な重み分布です（QK-Norm により外れ値がよく抑制されています）。")

    return ModelDiagnosis(
        layers=layer_diags,
        max_kv_peak_to_rms=max_kv,
        q4_delta_nll=q4_delta,
        repetition_ratio=rep,
        recommendations=recs,
    )


@torch.no_grad()
def apply_outlier_smoothing_patch(
    model: MiniLLM,
    sample_token_ids: list[int],
    device: torch.device,
    sigma_clip: float = 4.5,
    max_nll_regression: float = 0.02,
) -> dict[str, float | bool]:
    """再学習なしで K/V 投影および FFN 出力重みの極端な外れ値（> sigma_clip * RMS）を直接平滑化する.

    安全機構: パッチ適用前後で f16 NLL と q4_0 ΔNLL を測定し、
    f16 性能をほぼ損なわずに外れ値・q4_0 劣化を抑えられた場合のみ確定し、悪化時は自動ロールバックする。
    """
    model.eval()
    backup = copy.deepcopy(model.state_dict())

    max_len = min(len(sample_token_ids), model.config.context_length)
    eval_slice = sample_token_ids[:max_len]
    before_f16 = evaluate_kv_nll(model, eval_slice, KVCacheConfig(kv_type="f16"), device, chunk_size=32, block_size=64)
    before_q4 = evaluate_kv_nll(
        model, eval_slice, KVCacheConfig(kv_type="q4_0", use_hadamard=True, sink_tokens=4), device, chunk_size=32, block_size=64
    )

    clipped_params = 0
    for block in model.blocks:
        for proj in (block.attn.k_proj, block.attn.v_proj, block.ffn.down_proj):
            w = proj.weight.data
            rms = w.float().pow(2).mean().sqrt().clamp(min=1e-8)
            limit = float((sigma_clip * rms).item())
            mask = w.abs() > limit
            clipped_params += int(mask.sum().item())
            if mask.any():
                w.clamp_(-limit, limit)

    after_f16 = evaluate_kv_nll(model, eval_slice, KVCacheConfig(kv_type="f16"), device, chunk_size=32, block_size=64)
    after_q4 = evaluate_kv_nll(
        model, eval_slice, KVCacheConfig(kv_type="q4_0", use_hadamard=True, sink_tokens=4), device, chunk_size=32, block_size=64
    )

    f16_reg = after_f16.mean_nll - before_f16.mean_nll
    before_delta = before_q4.mean_nll - before_f16.mean_nll
    after_delta = after_q4.mean_nll - after_f16.mean_nll

    accepted = (clipped_params > 0) and (f16_reg <= max_nll_regression) and (after_delta <= before_delta + 0.005)
    if not accepted:
        model.load_state_dict(backup)

    return {
        "accepted": accepted,
        "clipped_weights": float(clipped_params),
        "f16_nll_before": before_f16.mean_nll,
        "f16_nll_after": after_f16.mean_nll,
        "q4_delta_before": before_delta,
        "q4_delta_after": after_delta,
    }
