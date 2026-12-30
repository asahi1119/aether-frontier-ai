"""PHOTON 流・位置別 KV キャッシュ量子化ベンチマーク（mini-llm-eval）.

PHOTON 研究（2026-12-18〜22）で確立した厳密な評価手法を MiniLLM で再現します:
- 同一文書に対して f16 / q8_0 / q4_0(WHT+Sink) / q4_0(回転なし) / q4_0(Sink保護なし) を比較
- 全体平均だけでなく「浅い位置 vs 深い位置のブロック別 NLL」を計測し、長文劣化を見逃さない
- 各設定の KV キャッシュ実メモリ量（KiB）と圧縮率を同時にレポート

実行例:
    uv run mini-llm-eval --checkpoint checkpoints/sample_ja/latest.pt --data data/sample_ja.txt
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from mini_llm.chat import load_model_and_tokenizer
from mini_llm.dataset import load_corpus
from mini_llm.kv_cache import KVCacheConfig
from mini_llm.model import MiniLLM
from mini_llm.train import resolve_device


@dataclass
class KVEvalResult:
    label: str
    mean_nll: float
    block_nlls: list[float]
    memory_bytes: int
    evaluated_tokens: int


@torch.no_grad()
def evaluate_kv_nll(
    model: MiniLLM,
    token_ids: list[int],
    kv_config: KVCacheConfig,
    device: torch.device,
    chunk_size: int = 32,
    block_size: int = 64,
    label: str = "",
) -> KVEvalResult:
    """KV キャッシュを段階的に追記しながら位置ごとの次トークン予測 NLL を厳密に測る.

    ※ チャンク単位で KV キャッシュへ書き込み・量子化しながら進むことで、
       実際の推論時（量子化された過去 KV を参照して次トークンを予測する状態）を忠実に再現する。
    """
    model.eval()
    max_len = min(len(token_ids), model.config.context_length)
    if max_len < 4:
        raise ValueError("評価トークン列が短すぎます。")

    ids = torch.tensor([token_ids[:max_len]], dtype=torch.long, device=device)
    cache = model.create_kv_cache(kv_config)

    token_losses: list[float] = []
    pos = 0
    # 最初のチャンクから順に KV キャッシュへ追記し、全位置の次トークン NLL を収集
    while pos < max_len - 1:
        step_len = min(chunk_size, max_len - 1 - pos)
        x = ids[:, pos : pos + step_len]
        y = ids[:, pos + 1 : pos + 1 + step_len]
        logits, _ = model(x, kv_cache=cache)
        losses = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="none")
        token_losses.extend(losses.float().tolist())
        pos += step_len

    mean_nll = sum(token_losses) / len(token_losses)
    block_nlls: list[float] = []
    for start in range(0, len(token_losses), block_size):
        seg = token_losses[start : start + block_size]
        if seg:
            block_nlls.append(sum(seg) / len(seg))

    return KVEvalResult(
        label=label or kv_config.kv_type,
        mean_nll=mean_nll,
        block_nlls=block_nlls,
        memory_bytes=cache.memory_bytes(),
        evaluated_tokens=len(token_losses),
    )


def run_ablation(
    checkpoint: str | Path,
    data_path: str | Path,
    tokenizer_path: str | Path | None = None,
    device_arg: str = "auto",
    chunk_size: int = 32,
    block_size: int = 64,
    sink_tokens: int = 4,
) -> list[KVEvalResult]:
    device = resolve_device(device_arg)
    model, tokenizer = load_model_and_tokenizer(checkpoint, tokenizer_path, device)
    corpus = load_corpus(data_path)
    token_ids = tokenizer.encode(corpus)

    # 後半（検証領域）があれば優先して評価に使う
    max_len = model.config.context_length
    if len(token_ids) > max_len:
        eval_ids = token_ids[-max_len:]
    else:
        eval_ids = token_ids

    configs = [
        ("f16 (基準)", KVCacheConfig(kv_type="f16")),
        (f"q8_0 (WHT+sink={sink_tokens})", KVCacheConfig(kv_type="q8_0", use_hadamard=True, sink_tokens=sink_tokens)),
        (f"q4_0 (WHT+sink={sink_tokens})", KVCacheConfig(kv_type="q4_0", use_hadamard=True, sink_tokens=sink_tokens)),
        (f"q4_0 (回転なし+sink={sink_tokens})", KVCacheConfig(kv_type="q4_0", use_hadamard=False, sink_tokens=sink_tokens)),
        ("q4_0 (WHT+sinkなし)", KVCacheConfig(kv_type="q4_0", use_hadamard=True, sink_tokens=0)),
    ]

    results = [
        evaluate_kv_nll(
            model,
            eval_ids,
            cfg,
            device=device,
            chunk_size=chunk_size,
            block_size=block_size,
            label=label,
        )
        for label, cfg in configs
    ]

    base = results[0]
    print(f"[KV Eval] model={checkpoint} | device={device} | tokens={base.evaluated_tokens} | chunk={chunk_size}")
    print(
        f"          layers={model.config.n_layers} | heads={model.config.n_heads} "
        f"(kv_heads={model.config.n_kv_heads}) | qk_norm={model.config.use_qk_norm}\n"
    )

    block_headers = " | ".join(f"{i * block_size}-{(i + 1) * block_size}" for i in range(len(base.block_nlls)))
    print(f"{'方式':<26} | {'NLL':>7} | {'Δf16':>8} | {'KV容量':>10} | {'削減率':>6} | ブロック別 Δf16 ({block_headers})")
    print("-" * 105)
    for res in results:
        delta = res.mean_nll - base.mean_nll
        kb = res.memory_bytes / 1024.0
        ratio = (1.0 - res.memory_bytes / max(1, base.memory_bytes)) * 100.0
        block_deltas = " | ".join(
            f"{(b - b0):+7.4f}" for b, b0 in zip(res.block_nlls, base.block_nlls)
        )
        print(
            f"{res.label:<26} | {res.mean_nll:7.4f} | {delta:+8.4f} | {kb:7.1f} KiB | {ratio:5.1f}% | {block_deltas}"
        )
    return results


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="PHOTON 流・位置別 KV キャッシュ量子化ベンチマーク")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/sample_ja/latest.pt")
    parser.add_argument("--data", type=str, default="data/sample_ja.txt")
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--chunk-size", type=int, default=32, help="KV 追記チャンク幅")
    parser.add_argument("--block-size", type=int, default=64, help="位置別 NLL の集計ブロック幅")
    parser.add_argument("--sink-tokens", type=int, default=4, help="高精度保護する先頭 Sink トークン数")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    run_ablation(
        checkpoint=args.checkpoint,
        data_path=args.data,
        tokenizer_path=args.tokenizer,
        device_arg=args.device,
        chunk_size=args.chunk_size,
        block_size=args.block_size,
        sink_tokens=args.sink_tokens,
    )


if __name__ == "__main__":
    main()
