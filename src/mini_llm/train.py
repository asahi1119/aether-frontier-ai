"""ゼロから作った MiniLLM を学習させるスクリプト.

実行例:
    uv run mini-llm-train --data data/sample_ja.txt --steps 600
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

from mini_llm.dataset import TokenDataset, load_corpus
from mini_llm.model import MiniLLM, ModelConfig
from mini_llm.tokenizer import ByteBPETokenizer


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_arg)


def get_lr(step: int, max_steps: int, max_lr: float, min_lr: float, warmup_steps: int) -> float:
    """Warmup 付き Cosine Annealing 学習率スケジュール."""
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def configure_optimizer(
    model: MiniLLM,
    learning_rate: float,
    weight_decay: float,
    device: torch.device,
) -> torch.optim.AdamW:
    """2次元以上の重み行列にのみ Weight Decay を適用する AdamW を構築する."""
    decay_params = []
    no_decay_params = []
    seen: set[int] = set()
    for _, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    use_fused = device.type == "cuda"
    return torch.optim.AdamW(
        param_groups,
        lr=learning_rate,
        betas=(0.9, 0.95),
        fused=use_fused,
    )


@torch.no_grad()
def estimate_loss(
    model: MiniLLM,
    dataset: TokenDataset,
    batch_size: int,
    context_length: int,
    device: torch.device,
    eval_iters: int,
    amp_dtype: torch.dtype | None,
) -> dict[str, float]:
    """train / val それぞれの平均損失を評価する."""
    model.eval()
    results: dict[str, float] = {}
    for split in ("train", "val"):
        losses = []
        for _ in range(eval_iters):
            x, y = dataset.sample_batch(split, batch_size, context_length, device)
            if amp_dtype is not None:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                    _, loss = model(x, y)
            else:
                _, loss = model(x, y)
            assert loss is not None
            losses.append(loss.item())
        results[split] = sum(losses) / len(losses)
    model.train()
    return results


@torch.no_grad()
def sample_preview(
    model: MiniLLM,
    tokenizer: ByteBPETokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 80,
) -> str:
    """学習の進み具合を視覚的に確認するための短いサンプル生成."""
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        prompt_ids = [tokenizer.bos_id]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        eos_token_id=tokenizer.eos_id,
    )
    return tokenizer.decode(out_ids[0].tolist())


def save_checkpoint(
    path: Path,
    model: MiniLLM,
    config: ModelConfig,
    step: int,
    best_val_loss: float,
    save_bf16: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    if save_bf16:
        state = {
            k: (v.to(torch.bfloat16) if v.is_floating_point() else v)
            for k, v in state.items()
        }
    torch.save(
        {
            "model_state_dict": state,
            "model_config": config.to_dict(),
            "step": step,
            "best_val_loss": best_val_loss,
        },
        path,
    )


def save_resume_state(
    path: Path,
    model: MiniLLM,
    optimizer: torch.optim.Optimizer,
    config: ModelConfig,
    step: int,
    best_val_loss: float,
    history: list[dict[str, float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": config.to_dict(),
            "step": step,
            "best_val_loss": best_val_loss,
            "history": history,
        },
        path,
    )


def train(args: argparse.Namespace) -> Path:
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Setup] デバイス: {device}", end="")
    if device.type == "cuda":
        print(f" ({torch.cuda.get_device_name(device)})")
    else:
        print()

    # 1. コーパス読み込み
    corpus_text = load_corpus(args.data)
    print(f"[Data] 読み込み完了: {args.data} ({len(corpus_text):,} 文字)")

    # 2. BPE トークナイザーの学習（または既存ロード）
    tokenizer_path = out_dir / "tokenizer.json"
    if args.tokenizer and Path(args.tokenizer).exists():
        tokenizer = ByteBPETokenizer.load(args.tokenizer)
        tokenizer.save(tokenizer_path)
        print(f"[Tokenizer] 既存トークナイザーを読み込みました: {args.tokenizer} (語彙={tokenizer.vocab_size})")
    else:
        tokenizer = ByteBPETokenizer()
        tokenizer.train(corpus_text, vocab_size=args.vocab_size, verbose=True)
        tokenizer.save(tokenizer_path)

    # 3. データセット構築
    dataset = TokenDataset.from_text(corpus_text, tokenizer, val_ratio=args.val_ratio)
    eff_context = min(args.context_length, dataset.max_context_length("train"), dataset.max_context_length("val"))
    if eff_context < args.context_length:
        print(
            f"[Data] コーパス長に合わせて context_length を {args.context_length} -> {eff_context} に調整しました。"
        )
    print(
        f"[Data] トークン数: train={len(dataset.train_data):,} / val={len(dataset.val_data):,} "
        f"(圧縮率: {len(corpus_text.encode('utf-8')) / max(1, len(dataset.train_data) + len(dataset.val_data)):.2f} bytes/token)"
    )

    # 4. モデル初期化
    config = ModelConfig.preset(args.preset, vocab_size=tokenizer.vocab_size, context_length=eff_context)
    if args.d_model is not None:
        config.d_model = args.d_model
    if args.n_heads is not None:
        config.n_heads = args.n_heads
    if args.n_kv_heads is not None:
        config.n_kv_heads = args.n_kv_heads
    if args.n_layers is not None:
        config.n_layers = args.n_layers
    if args.no_qk_norm:
        config.use_qk_norm = False
    if args.no_neural_memory:
        config.use_neural_memory = False
    config.__post_init__()

    model = MiniLLM(config).to(device)
    print(
        f"[Model] preset={args.preset} | layers={config.n_layers} | d_model={config.d_model} | "
        f"heads={config.n_heads} (kv_heads={config.n_kv_heads}) | qk_norm={config.use_qk_norm} | "
        f"neural_mem={config.use_neural_memory} | d_ff={config.d_ff} | params={model.num_parameters():,}"
    )

    # 5. オプティマイザと混合精度設定
    optimizer = configure_optimizer(model, args.lr, args.weight_decay, device)
    amp_dtype: torch.dtype | None = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        print(f"[Train] 混合精度（AMP）: {amp_dtype}")

    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    warmup_steps = min(args.warmup_steps, max(1, args.steps // 10))
    min_lr = args.lr * 0.1

    preview_prompt = args.prompt or corpus_text.strip().splitlines()[0][:12]
    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    start_step = 0
    resume_path = out_dir / "resume.pt"

    if args.resume and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        history = list(ckpt.get("history", []))
        print(f"[Resume] {resume_path} から Step {start_step} より再開します (best_val_loss={best_val_loss:.4f})")

    start_time = time.perf_counter()

    # 学習前のベースライン評価（新規学習時のみ）
    if start_step == 0:
        init_losses = estimate_loss(model, dataset, args.batch_size, eff_context, device, args.eval_iters, amp_dtype)
        print(f"\n[Step 0/{args.steps}] train_loss={init_losses['train']:.4f} | val_loss={init_losses['val']:.4f}")
        print(f"  生成サンプル（学習前）: {sample_preview(model, tokenizer, preview_prompt, device)!r}\n")
        history.append({"step": 0, "train_loss": init_losses["train"], "val_loss": init_losses["val"], "lr": 0.0})

    # 6. 学習ループ（勾配累積対応）
    grad_accum = max(1, args.grad_accum)
    model.train()
    for step in range(start_step + 1, args.steps + 1):
        lr = get_lr(step - 1, args.steps, args.lr, min_lr, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            x, y = dataset.sample_batch("train", args.batch_size, eff_context, device)
            if amp_dtype is not None:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                    _, loss = model(x, y)
                assert loss is not None
                scaled_loss = loss / grad_accum
                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
            else:
                _, loss = model(x, y)
                assert loss is not None
                (loss / grad_accum).backward()

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        if step % args.eval_interval == 0 or step == args.steps:
            losses = estimate_loss(model, dataset, args.batch_size, eff_context, device, args.eval_iters, amp_dtype)
            elapsed = time.perf_counter() - start_time
            ppl = math.exp(min(20.0, losses["val"]))
            print(
                f"[Step {step}/{args.steps}] train_loss={losses['train']:.4f} | "
                f"val_loss={losses['val']:.4f} (ppl={ppl:.2f}) | lr={lr:.2e} | {elapsed:.1f}s"
            )
            history.append(
                {
                    "step": step,
                    "train_loss": round(losses["train"], 4),
                    "val_loss": round(losses["val"], 4),
                    "lr": lr,
                }
            )
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_checkpoint(out_dir / "best.pt", model, config, step, best_val_loss, save_bf16=args.save_bf16)

            if args.show_samples:
                sample_text = sample_preview(model, tokenizer, preview_prompt, device)
                print(f"  生成サンプル: {sample_text!r}\n")

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            save_resume_state(resume_path, model, optimizer, config, step, best_val_loss, history)

    latest_path = out_dir / "latest.pt"
    save_checkpoint(latest_path, model, config, args.steps, best_val_loss, save_bf16=args.save_bf16)
    save_resume_state(resume_path, model, optimizer, config, args.steps, best_val_loss, history)
    (out_dir / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    total_time = time.perf_counter() - start_time
    print(f"[Done] 学習完了 ({total_time:.1f}秒) | best_val_loss={best_val_loss:.4f}")
    print(f"       保存先: {out_dir}")
    print(f"       対話テスト: uv run mini-llm-chat --checkpoint {out_dir / 'best.pt'}")
    return out_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ゼロから作った小型LLM（MiniLLM）を学習します。")
    parser.add_argument("--data", type=str, default="data/sample_ja.txt", help="学習データ（ファイルまたはフォルダ）")
    parser.add_argument("--out-dir", type=str, default="checkpoints/sample_ja", help="出力先ディレクトリ")
    parser.add_argument("--tokenizer", type=str, default=None, help="既存の tokenizer.json を使う場合のパス")
    parser.add_argument("--preset", type=str, default="small", choices=["tiny", "small", "medium", "large"], help="モデルサイズ")
    parser.add_argument("--vocab-size", type=int, default=1024, help="BPEトークナイザーの語彙サイズ")
    parser.add_argument("--context-length", type=int, default=256, help="最大コンテキスト長（トークン数）")
    parser.add_argument("--d-model", type=int, default=None, help="埋め込み次元（preset を上書き）")
    parser.add_argument("--n-heads", type=int, default=None, help="アテンションヘッド数（preset を上書き）")
    parser.add_argument("--n-kv-heads", type=int, default=None, help="GQA の KV ヘッド数（省メモリ化）")
    parser.add_argument("--n-layers", type=int, default=None, help="Transformerブロック数（preset を上書き）")
    parser.add_argument("--no-qk-norm", action="store_true", help="QK-Norm を無効化（アブレーション実験用）")
    parser.add_argument("--no-neural-memory", action="store_true", help="Titans NeuralMemory を無効化（比較用）")
    parser.add_argument("--batch-size", type=int, default=32, help="ミニバッチサイズ")
    parser.add_argument("--grad-accum", type=int, default=1, help="勾配累積ステップ数（実質バッチサイズ = batch_size * grad_accum）")
    parser.add_argument("--steps", type=int, default=600, help="総学習ステップ数")
    parser.add_argument("--resume", action="store_true", help="out-dir/resume.pt があれば途中から再開")
    parser.add_argument("--save-every", type=int, default=500, help="resume.pt を定期保存するステップ間隔（0で無効）")
    parser.add_argument("--save-bf16", action="store_true", help="best.pt / latest.pt を bfloat16 で軽量保存（容量半減）")
    parser.add_argument("--lr", type=float, default=1e-3, help="最大学習率")
    parser.add_argument("--weight-decay", type=float, default=0.1, help="AdamW の Weight Decay")
    parser.add_argument("--warmup-steps", type=int, default=50, help="ウォームアップステップ数")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="勾配クリッピング閾値")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="検証データの割合")
    parser.add_argument("--eval-interval", type=int, default=100, help="評価とサンプル生成を行う間隔")
    parser.add_argument("--eval-iters", type=int, default=10, help="損失評価に使うバッチ数")
    parser.add_argument("--prompt", type=str, default=None, help="学習中の生成確認プロンプト")
    parser.add_argument("--no-samples", dest="show_samples", action="store_false", help="途中の生成サンプル表示を無効化")
    parser.add_argument("--seed", type=int, default=42, help="乱数シード")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="実行デバイス")
    return parser


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
