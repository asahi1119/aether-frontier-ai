"""PHOTON × Titans × Doc-to-LoRA × Theta × Weight-Space Programming 統合実験 CLI.

1コマンドで5つの技術の「いいとこ取り」を順番に実測・検証します:
1. PHOTON: 位置別 KV 量子化ベンチマーク（WHT + Attention Sink 保護）
2. Titans / TTT: 推論中に NeuralMemory の Fast Weights が驚き度で更新され、記憶損失が下がることを確認
3. Doc-to-LoRA (HyperLoRA): 文書（または作家別コーパス）から 1 回の順伝播で専用 LoRA 重みを生成
4. Theta (WeightSpaceVAE): 複数 LoRA を潜在空間へ圧縮・作家同士の重み合成・z 上の超高速適応を実測
5. Weight-Space Programming: 再学習なしでモデルの重み外れ値・KV耐性・反復を診断＆直接パッチ検証

実行例:
    uv run mini-llm-hybrid --checkpoint checkpoints/hybrid_ja/latest.pt --data data/sample_ja.txt
    uv run mini-llm-hybrid --checkpoint checkpoints/aozora_large/best.pt --data data/downloaded/aozora.txt --sections-dir data/downloaded/aozora_by_author --save-bundle checkpoints/aozora_large/hybrid_artifacts
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch

from mini_llm.chat import load_model_and_tokenizer
from mini_llm.dataset import load_corpus
from mini_llm.eval_kv import run_ablation
from mini_llm.hyper_lora import train_hyper_lora
from mini_llm.kv_cache import KVCacheConfig
from mini_llm.train import resolve_device
from mini_llm.weight_space import train_weight_vae
from mini_llm.weight_surgery import apply_outlier_smoothing_patch, diagnose_model


def load_named_sections(corpus: str, sections_dir: str | None) -> list[tuple[str, str]]:
    """作家別フォルダがあればファイル名付きで読み込み、なければコーパスを章分割する."""
    if sections_dir:
        d = Path(sections_dir)
        if d.is_dir():
            files = sorted(p for p in d.glob("*.txt") if p.is_file())
            named = []
            for p in files:
                txt = p.read_text(encoding="utf-8").strip()
                if len(txt) >= 200:
                    # 長大な作品は先頭 4,000 文字を代表サンプルとして使用
                    named.append((p.stem, txt[:4000]))
            if len(named) >= 2:
                return named

    raw_sections = [s.strip() for s in re.split(r"\n-{3,}\n", corpus) if len(s.strip()) >= 120]
    if len(raw_sections) >= 3:
        return [(f"doc-{i}", s) for i, s in enumerate(raw_sections)]

    step = max(200, len(corpus) // 4)
    chunks = [corpus[i : i + step].strip() for i in range(0, len(corpus), step) if len(corpus[i : i + step].strip()) >= 120][:6]
    return [(f"doc-{i}", s) for i, s in enumerate(chunks)]


def run_hybrid_experiment(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = resolve_device(args.device)
    model, tokenizer = load_model_and_tokenizer(args.checkpoint, args.tokenizer, device)
    corpus = load_corpus(args.data)
    named_sections = load_named_sections(corpus, args.sections_dir)
    labels = [name for name, _ in named_sections]
    sections = [text for _, text in named_sections]

    print("=" * 78)
    print("MiniLLM いいとこ取りハイブリッド実験（PHOTON × Titans × Doc-to-LoRA × Theta）")
    print(
        f"model={args.checkpoint} | params={model.num_parameters():,} | "
        f"qk_norm={model.config.use_qk_norm} | kv_heads={model.config.n_kv_heads}/{model.config.n_heads} | "
        f"neural_memory={model.config.use_neural_memory} | device={device}"
    )
    print(f"対象ドメイン/作家 ({len(labels)}): {', '.join(labels)}")
    print("=" * 78)

    # 1. PHOTON KV 量子化（位置別 NLL + 回転・Sink アブレーション）
    print("\n[1/5] PHOTON 位置別 KV 量子化ベンチマーク（WHT + Attention Sink 保護）")
    block_size = max(64, model.config.context_length // 4)
    run_ablation(
        checkpoint=args.checkpoint,
        data_path=args.data,
        tokenizer_path=args.tokenizer,
        device_arg=args.device,
        block_size=block_size,
    )

    # 2. Titans / TTT 推論時重み学習（NeuralMemory）
    print("\n[2/5] Titans / TTT 推論時重み学習（NeuralMemory 驚き度更新テスト）")
    if model.config.use_neural_memory:
        sample_ids = tokenizer.encode(sections[0])[: min(256, model.config.context_length)]
        x_mem = torch.tensor([sample_ids], dtype=torch.long, device=device)
        mem_state = model.create_memory_state(batch_size=1, device=device)
        with torch.no_grad():
            losses_by_pass: list[tuple[float, float]] = []
            for _ in range(3):
                model(x_mem, memory_state=mem_state, update_memory=True)
                active = mem_state.active_layers
                avg_loss = sum(s.last_loss for s in active) / len(active)
                avg_surp = sum(s.last_surprise for s in active) / len(active)
                losses_by_pass.append((avg_loss, avg_surp))
        for i, (ml, sp) in enumerate(losses_by_pass, 1):
            print(f"  Pass {i}: mem_loss={ml:.5f} | surprise={sp:.4f}")
        reduction = (1.0 - losses_by_pass[-1][0] / max(1e-8, losses_by_pass[0][0])) * 100.0
        print(f"  -> 推論中の Fast Weights 更新により連想記憶損失が {reduction:+.2f}% 変化しました。")
    else:
        print("  ※ このチェックポイントは use_neural_memory=False で学習されています。")

    # 3. Doc-to-LoRA (HyperLoRA): 文書 -> ワンショット LoRA 重み生成
    print(f"\n[3/5] Doc-to-LoRA（HyperLoRA: {len(sections)} 作家/文書から専用 LoRA 重みを 1 順伝播で生成）")
    hyper, d2l_metrics = train_hyper_lora(
        model=model,
        tokenizer=tokenizer,
        documents=sections,
        device=device,
        rank=args.lora_rank,
        steps=args.hyper_steps,
        context_length=min(256, model.config.context_length - 1),
    )
    patches = [
        hyper.generate_from_text(model, tokenizer, sec, device, label=name)
        for name, sec in named_sections
    ]
    print(
        f"  生成 LoRA サイズ: {patches[0].total_params():,} params (rank={args.lora_rank}) | "
        f"base_NLL={d2l_metrics['base_loss']:.4f} -> Doc-to-LoRA_NLL={d2l_metrics['hyper_lora_loss']:.4f} "
        f"(改善: {d2l_metrics['improvement']:+.4f})"
    )

    # 4. Theta 風 WeightSpaceVAE: LoRA 重みを潜在空間へ圧縮・合成・超高速適応
    print("\n[4/5] Theta 風 Weight-Space VAE（LoRA 重みを潜在空間へ圧縮・作家合成・高速適応）")
    train_patches = list(patches)
    if len(patches) >= 2:
        for i in range(len(patches) - 1):
            w_mid = 0.5 * (patches[i].flatten() + patches[i + 1].flatten())
            train_patches.append(patches[i].unflatten_like(w_mid, label=f"mid-{i}"))

    vae, vae_metrics = train_weight_vae(
        patches=train_patches,
        device=device,
        latent_dim=args.latent_dim,
        steps=args.vae_steps,
    )
    print(
        f"  圧縮: {int(vae_metrics['weight_dim']):,} 重み -> {int(vae_metrics['latent_dim'])} 次元潜在ベクトル "
        f"({vae_metrics['compression_ratio']:.0f}x 圧縮) | 相対再構成誤差={vae_metrics['relative_recon_error']:.4f}"
    )

    target_ids = tokenizer.encode(sections[-1])[: min(257, model.config.context_length)]
    x_tgt = torch.tensor([target_ids[:-1]], dtype=torch.long, device=device)
    y_tgt = torch.tensor([target_ids[1:]], dtype=torch.long, device=device)
    blended = None
    if len(patches) >= 2:
        blended = vae.interpolate(patches[0], patches[-1], alpha=0.5)
        with torch.no_grad(), blended.apply_to(model):
            _, blend_loss = model(x_tgt, y_tgt)
        assert blend_loss is not None
        print(f"  重み合成 ({labels[0]} × {labels[-1]} @ alpha=0.5): NLL={blend_loss.item():.4f}")

    _, ref_metrics = vae.refine_in_latent_space(
        model=model,
        template_patch=patches[0],
        x=x_tgt,
        y=y_tgt,
        steps=15,
        lr=0.15,
    )
    print(
        f"  潜在空間超高速適応 (わずか {int(ref_metrics['latent_dim'])} 変数 × 15歩): "
        f"NLL {ref_metrics['init_loss']:.4f} -> {ref_metrics['refined_loss']:.4f} "
        f"(改善: {ref_metrics['improvement']:+.4f})"
    )

    # 5. Weight-Space Programming: 再学習なしの重み診断＆直接パッチ
    print("\n[5/5] Weight-Space Programming（再学習なし重み診断＆外れ値直接パッチ）")
    all_ids = tokenizer.encode(corpus)
    eval_ids = all_ids[-model.config.context_length :] if len(all_ids) > model.config.context_length else all_ids
    diag = diagnose_model(model, eval_ids, device)
    print(
        f"  診断結果: max_KV_peak/RMS={diag.max_kv_peak_to_rms:.2f} | "
        f"q4_0 ΔNLL={diag.q4_delta_nll:+.4f} | 4-gram反復率={diag.repetition_ratio:.1%}"
    )
    for rec in diag.recommendations:
        print(f"    - {rec}")

    patch_res = apply_outlier_smoothing_patch(model, eval_ids, device, sigma_clip=4.5)
    status = "採用" if patch_res["accepted"] else "スキップ（現状が最適のためロールバック）"
    print(
        f"  直接パッチ判定: {status} | 対象重み={int(patch_res['clipped_weights'])} | "
        f"q4_0 ΔNLL: {patch_res['q4_delta_before']:+.4f} -> {patch_res['q4_delta_after']:+.4f}"
    )

    # 成果物保存（Colab から PC へ持ち帰り用）
    if args.save_bundle:
        bdir = Path(args.save_bundle)
        bdir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": hyper.state_dict(), "rank": args.lora_rank, "labels": labels},
            bdir / "hyper_lora.pt",
        )
        torch.save(
            {
                "state_dict": vae.state_dict(),
                "total_weight_dim": vae.total_weight_dim,
                "token_dim": vae.token_dim,
                "latent_dim": vae.latent_dim,
                "labels": labels,
            },
            bdir / "weight_vae.pt",
        )
        torch.save(
            {
                name: {k: {"a": v.a.cpu().half(), "b": v.b.cpu().half(), "scale": v.scale} for k, v in p.targets.items()}
                for name, p in zip(labels, patches)
            },
            bdir / "author_loras.pt",
        )
        print(f"\n[Saved] ハイブリッド成果物を保存しました: {bdir}")

    # 統合生成テスト
    print("\n[Final] 全ハイブリッド同時稼働生成テスト（q4_0 WHT+Sink + Titans + Doc-to-LoRA）")
    prompt = args.prompt or sections[0][:14]
    p_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    stats: dict = {}
    with patches[0].apply_to(model):
        out = model.generate(
            p_ids,
            max_new_tokens=80,
            temperature=0.7,
            top_k=40,
            top_p=0.9,
            kv_config=KVCacheConfig(kv_type="q4_0", use_hadamard=True, sink_tokens=4),
            use_neural_memory=True,
            return_cache_stats=stats,
        )
    print(f"  [{labels[0]} LoRA]: {tokenizer.decode(out[0].tolist())!r}")
    if blended is not None:
        with blended.apply_to(model):
            out_mix = model.generate(
                p_ids,
                max_new_tokens=80,
                temperature=0.7,
                top_k=40,
                top_p=0.9,
                kv_config=KVCacheConfig(kv_type="q4_0", use_hadamard=True, sink_tokens=4),
                use_neural_memory=True,
            )
        print(f"  [Theta合成 {labels[0]}×{labels[-1]}]: {tokenizer.decode(out_mix[0].tolist())!r}")
    if "summary" in stats:
        print(f"  KV  : {stats['summary']}")
    if "neural_memory" in stats:
        print(f"  Mem : {stats['neural_memory']}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="PHOTON × Titans × Doc-to-LoRA × Theta 統合実験 CLI")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/hybrid_ja/latest.pt")
    parser.add_argument("--data", type=str, default="data/sample_ja.txt")
    parser.add_argument("--sections-dir", type=str, default=None, help="作家別テキストフォルダ（Doc-to-LoRA / Theta 合成用）")
    parser.add_argument("--save-bundle", type=str, default=None, help="学習済み HyperLoRA / WeightSpaceVAE / 作家 LoRA の保存先")
    parser.add_argument("--prompt", type=str, default=None, help="最終生成テストのプロンプト")
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--hyper-steps", type=int, default=80)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--vae-steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()
    run_hybrid_experiment(args)


if __name__ == "__main__":
    main()
