"""④ 完全オリジナル脳: MiniLLM (Recurrent Depth × Titans Neural Memory) の本格学習＆実測スクリプト.

- 構造: Prelude(1) -> 重み共有 Core(4層 × 3ループ + 入力再注入) -> Coda(1) = 有効深さ 14 層！
  さらに各ブロックに Titans Neural Memory（推論時オンライン記憶更新）を搭載。
- トークナイザ: 自作 ByteBPETokenizer (vocab=2048) を日本語＋Python ソースコーパスで学習。
- 出力: checkpoints/mini_recurrent_titans/latest.pt + tokenizer.json + bench.json
  （保存完了と同時に Frontier v5 Web アプリのモデル切替ドロップダウンへ自動出現！）
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from mini_llm.kv_cache import KVCacheConfig
from mini_llm.model import MiniLLM, ModelConfig
from mini_llm.tokenizer import ByteBPETokenizer


def collect_training_texts() -> tuple[str, str]:
    parts: list[str] = []
    for p in sorted(Path("data").glob("*.txt")):
        parts.append(p.read_text(encoding="utf-8", errors="replace"))
    for p in sorted(Path("src/mini_llm").rglob("*.py")):
        parts.append(f"# === {p.as_posix()} ===\n" + p.read_text(encoding="utf-8", errors="replace"))
    for p in sorted(Path("tests").glob("*.py")):
        parts.append(f"# === {p.as_posix()} ===\n" + p.read_text(encoding="utf-8", errors="replace"))

    # 日本語対話・アルゴリズム基礎の会話フォーマット例も少し混ぜてチャット応答性を底上げ
    parts.append(
        "\n".join(
            [
                "<|user|>こんにちは、あなたは誰ですか？\n<|assistant|>私は完全自作の MiniLLM (Recurrent Depth + Titans Neural Memory) です。重み共有ループにより省メモリで深い推論を行います。",
                "<|user|>Recurrent Depthとは何ですか？\n<|assistant|>Transformerの中間層を重み共有したまま潜在空間で複数回ループさせる構造です。パラメータを増やさずに推論時の思考深さを拡張できます。",
                "<|user|>Titans Neural Memoryの特徴を教えて\n<|assistant|>推論中に入力のサプライズ（勾配）に応じて高速記憶ネットワークを更新し、長い文脈の要点を動的に保持します。",
                "<|user|>Pythonでフィボナッチ数を計算する関数を書いて\n<|assistant|>```python\ndef fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```",
            ]
            * 12
        )
    )

    full = "\n\n".join(parts)
    split = int(len(full) * 0.90)
    return full[:split], full[split:]


@torch.no_grad()
def evaluate_ppl(model: MiniLLM, val_ids: torch.Tensor, seq_len: int, device: torch.device, k_steps: int | None = None) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    for start in range(0, min(val_ids.numel() - seq_len - 1, seq_len * 32), seq_len):
        x = val_ids[start : start + seq_len].unsqueeze(0).to(device)
        y = val_ids[start + 1 : start + seq_len + 1].unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _ = model(x, recurrent_steps=k_steps)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1), reduction="sum")
        total_loss += float(loss.cpu())
        total_toks += int(y.numel())
    nll = total_loss / max(1, total_toks)
    return round(nll, 4), round(math.exp(min(20.0, nll)), 3)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train original MiniLLM Recurrent-Depth + Titans model")
    parser.add_argument("--out-dir", default="checkpoints/mini_recurrent_titans")
    parser.add_argument("--steps", type=int, default=650)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--vocab-size", type=int, default=2048)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_txt, val_txt = collect_training_texts()
    print(f"[MiniLLM-Recurrent-Titans] device={device} | train={len(train_txt):,} chars | val={len(val_txt):,} chars", flush=True)

    t_tok = time.perf_counter()
    tok = ByteBPETokenizer()
    tok.train(train_txt, vocab_size=args.vocab_size)
    tok_path = out_dir / "tokenizer.json"
    tok.save(tok_path)
    print(f"[Tokenizer] vocab={tok.vocab_size} trained in {time.perf_counter() - t_tok:.1f}s -> {tok_path}", flush=True)

    train_ids = torch.tensor(tok.encode(train_txt), dtype=torch.long)
    val_ids = torch.tensor(tok.encode(val_txt), dtype=torch.long)
    print(f"[Tokens] train={train_ids.numel():,} | val={val_ids.numel():,}", flush=True)

    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        context_length=256,
        d_model=384,
        n_heads=6,
        n_layers=6,          # Prelude(1) + Core(4)×3 + Coda(1) = 有効深さ 14 層！
        d_ff=1024,
        dropout=0.05,
        use_neural_memory=True,
        recurrent_steps=3,
    )
    torch.manual_seed(42)
    rng = torch.Generator().manual_seed(42)
    model = MiniLLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    # 同等の有効深さ 14 層を Dense で組んだ場合の仮想パラメータ数と比較
    dense_eq = MiniLLM(
        ModelConfig(
            vocab_size=cfg.vocab_size,
            context_length=cfg.context_length,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=model.effective_depth(),
            d_ff=cfg.d_ff,
            dropout=0.0,
            use_neural_memory=True,
            recurrent_steps=1,
        )
    )
    dense_eq_params = sum(p.numel() for p in dense_eq.parameters())
    del dense_eq
    saving_pct = round((1.0 - n_params / dense_eq_params) * 100.0, 1)
    print(
        f"[Model] params={n_params/1e6:.2f}M vs Dense-{model.effective_depth()}L={dense_eq_params/1e6:.2f}M "
        f"(-{saving_pct}% params! eff_depth={model.effective_depth()})",
        flush=True,
    )

    lr = 1.2e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.03)
    t0 = time.perf_counter()
    model.train()
    max_start = train_ids.numel() - cfg.context_length - 1

    for step in range(1, args.steps + 1):
        # warmup + cosine
        if step <= 30:
            lr_now = lr * (step / 30.0)
        else:
            prog = (step - 30) / max(1, args.steps - 30)
            lr_now = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = lr_now

        idx = torch.randint(0, max_start, (args.batch_size,), generator=rng)
        x = torch.stack([train_ids[i : i + cfg.context_length] for i in idx]).to(device)
        y = torch.stack([train_ids[i + 1 : i + cfg.context_length + 1] for i in idx]).to(device)

        # Geiping/Huginn 流の可変ループ学習（k=3中心にk=2,4も混合）
        k_override = 2 if (step % 6 == 0) else (4 if (step % 6 == 5) else 3)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _ = model(x, recurrent_steps=k_override)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 130 == 0 or step == args.steps:
            val_nll, val_ppl = evaluate_ppl(model, val_ids, cfg.context_length, device, k_steps=3)
            model.train()
            print(
                f"  step {step:4d}/{args.steps} | train_loss={loss.item():.4f} | "
                f"val_NLL={val_nll} | val_PPL={val_ppl} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    train_elapsed = round(time.perf_counter() - t0, 1)

    # 推論時ループ拡張評価 (k=1..5)
    scaling = []
    for k in (1, 2, 3, 4, 5):
        nll, ppl = evaluate_ppl(model, val_ids, cfg.context_length, device, k_steps=k)
        scaling.append({"k": k, "effective_depth": model.effective_depth(k), "val_nll": nll, "val_ppl": ppl})
        print(f"  [Test-Time k={k}] eff_depth={model.effective_depth(k)} | val_NLL={nll} | val_PPL={ppl}", flush=True)

    # 生成サンプル確認（PHOTON q4_0 WHT KVキャッシュ + Titans）
    model.eval()
    sample_prompt = "<|user|>Recurrent Depthとは何ですか？\n<|assistant|>"
    p_ids = torch.tensor([tok.encode(sample_prompt)], dtype=torch.long, device=device)
    gen_ids = model.generate(
        p_ids,
        max_new_tokens=80,
        temperature=0.4,
        top_k=30,
        eos_token_id=tok.eos_id,
        kv_config=KVCacheConfig(kv_type="q4_0", use_hadamard=True, sink_tokens=4),
        use_neural_memory=True,
        recurrent_steps=3,
    )
    sample_out = tok.decode(gen_ids[0, p_ids.shape[1] :].tolist(), skip_special_tokens=True)
    print(f"[Sample Gen] {sample_out[:200]}", flush=True)

    ckpt_path = out_dir / "latest.pt"
    torch.save(
        {
            "model_config": asdict(cfg),
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "step": args.steps,
        },
        ckpt_path,
    )
    size_mb = round(ckpt_path.stat().st_size / (1024**2), 2)
    bench = {
        "name": "MiniLLM-Recurrent-Titans (6L×3 -> Eff-14L)",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "params_m": round(n_params / 1e6, 2),
        "dense_equiv_params_m": round(dense_eq_params / 1e6, 2),
        "param_saving_pct": saving_pct,
        "effective_depth": model.effective_depth(),
        "ckpt_mb": size_mb,
        "steps": args.steps,
        "train_s": train_elapsed,
        "test_time_scaling": scaling,
        "sample_prompt": sample_prompt,
        "sample_output": sample_out,
    }
    (out_dir / "bench.json").write_text(json.dumps(bench, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Saved] {ckpt_path} ({size_mb} MB) | bench.json written!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
