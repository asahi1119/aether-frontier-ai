"""④ Recurrent Depth（重み共有ループ型 Transformer）の実機比較ベンチマーク.

同一コーパス（src/mini_llm/*.py + data/sample_ja.txt の厳密 train/val 分割）・同一ステップ数で
以下の 3 構成を RTX 4070 上で学習・評価し、パラメータ削減率と推論時ループ拡張（k=1..5）を実測する:
  1. Dense 4-Layer  (n_layers=4, recurrent_steps=1, 有効深さ 4) — 軽量ベースライン
  2. Dense 8-Layer  (n_layers=8, recurrent_steps=1, 有効深さ 8) — 標準ディープ構成
  3. Recurrent 4L×3 (n_layers=4, recurrent_steps=3, 有効深さ 8) — 重み共有ループ構成（Dense 8L比 -45% パラメータ）
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from mini_llm.model import MiniLLM, ModelConfig


def _load_corpus_bytes() -> tuple[bytes, bytes]:
    chunks: list[bytes] = []
    sample_ja = Path("data/sample_ja.txt")
    if sample_ja.is_file():
        chunks.append(sample_ja.read_bytes())
    for p in sorted(Path("src/mini_llm").rglob("*.py")):
        chunks.append(p.read_bytes())
    raw = b"\n\n".join(chunks)
    split = int(len(raw) * 0.85)
    return raw[:split], raw[split:]


def _make_batches(data: torch.Tensor, seq_len: int, batch_size: int, rng: torch.Generator, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = data.numel() - seq_len - 1
    idx = torch.randint(0, max_start, (batch_size,), generator=rng)
    x = torch.stack([data[i : i + seq_len] for i in idx]).to(device)
    y = torch.stack([data[i + 1 : i + seq_len + 1] for i in idx]).to(device)
    return x, y


@torch.no_grad()
def _eval_val_ppl(model: MiniLLM, val_data: torch.Tensor, seq_len: int, device: torch.device, recurrent_steps: int | None = None) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    step = seq_len
    for start in range(0, min(val_data.numel() - seq_len - 1, seq_len * 48), step):
        x = val_data[start : start + seq_len].unsqueeze(0).to(device)
        y = val_data[start + 1 : start + seq_len + 1].unsqueeze(0).to(device)
        logits, _ = model(x, recurrent_steps=recurrent_steps)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1), reduction="sum")
        total_loss += float(loss.cpu())
        total_toks += int(y.numel())
    avg_nll = total_loss / max(1, total_toks)
    return round(avg_nll, 4), round(math.exp(min(20.0, avg_nll)), 3)


def _train_variant(
    name: str,
    cfg: ModelConfig,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    device: torch.device,
    steps: int = 240,
    batch_size: int = 24,
    lr: float = 1.5e-3,
    train_loop_jitter: bool = False,
) -> tuple[MiniLLM, dict]:
    torch.manual_seed(42)
    rng = torch.Generator().manual_seed(42)
    model = MiniLLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)

    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        # コサイン減衰
        lr_now = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps))))
        for g in opt.param_groups:
            g["lr"] = lr_now

        x, y = _make_batches(train_data, cfg.context_length, batch_size, rng, device)
        k_override = None
        if train_loop_jitter and cfg.recurrent_steps > 1:
            # Geiping et al. (Huginn) 流の可変ループ学習: k=3 を中心に k=2,4 も経験させて推論時拡張性を獲得
            r = step % 5
            k_override = 2 if r == 0 else (4 if r == 4 else cfg.recurrent_steps)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _ = model(x, recurrent_steps=k_override)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    elapsed = round(time.perf_counter() - t0, 1)
    val_nll, val_ppl = _eval_val_ppl(model, val_data, cfg.context_length, device)
    rec = {
        "name": name,
        "n_layers": cfg.n_layers,
        "recurrent_steps": cfg.recurrent_steps,
        "effective_depth": model.effective_depth(),
        "params_m": round(n_params / 1e6, 3),
        "val_nll": val_nll,
        "val_ppl": val_ppl,
        "train_s": elapsed,
    }
    print(
        f"[{name}] params={rec['params_m']:.3f}M | eff_depth={rec['effective_depth']} | "
        f"val_NLL={rec['val_nll']} | val_PPL={rec['val_ppl']} | {elapsed}s",
        flush=True,
    )
    return model, rec


def run_recurrent_depth_benchmark(out_json: Path = Path("checkpoints/recurrent_depth_bench.json"), steps: int = 240) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_raw, val_raw = _load_corpus_bytes()
    train_data = torch.tensor(list(train_raw), dtype=torch.long)
    val_data = torch.tensor(list(val_raw), dtype=torch.long)
    print(f"[RecurrentDepth] device={device} | train={len(train_raw):,}B | val={len(val_raw):,}B", flush=True)

    base_kw = dict(
        vocab_size=256,
        context_length=128,
        d_model=256,
        n_heads=4,
        d_ff=768,
        dropout=0.05,
        use_neural_memory=False,
    )

    _, res_dense4 = _train_variant("Dense 4-Layer (Depth 4)", ModelConfig(n_layers=4, recurrent_steps=1, **base_kw), train_data, val_data, device, steps=steps)
    _, res_dense8 = _train_variant("Dense 8-Layer (Depth 8)", ModelConfig(n_layers=8, recurrent_steps=1, **base_kw), train_data, val_data, device, steps=steps)
    rec_model, res_rec4x3 = _train_variant(
        "Recurrent 4-Layer x3 (Depth 8)",
        ModelConfig(n_layers=4, recurrent_steps=3, **base_kw),
        train_data,
        val_data,
        device,
        steps=steps,
        train_loop_jitter=True,
    )

    # 推論時潜在ループ拡張（Test-Time Latent Scaling: k=1..5 を追加学習ゼロで測定）
    test_time_scaling = []
    for k in (1, 2, 3, 4, 5):
        nll, ppl = _eval_val_ppl(rec_model, val_data, base_kw["context_length"], device, recurrent_steps=k)
        eff = rec_model.effective_depth(k)
        row = {"recurrent_steps": k, "effective_depth": eff, "val_nll": nll, "val_ppl": ppl}
        test_time_scaling.append(row)
        print(f"  [Test-Time k={k}] eff_depth={eff} | val_NLL={nll} | val_PPL={ppl}", flush=True)

    param_reduction_vs_dense8 = round((1.0 - res_rec4x3["params_m"] / max(1e-6, res_dense8["params_m"])) * 100.0, 1)
    payload = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "train_bytes": len(train_raw),
        "val_bytes": len(val_raw),
        "steps": steps,
        "param_reduction_vs_dense8_pct": param_reduction_vs_dense8,
        "models": [res_dense4, res_dense8, res_rec4x3],
        "test_time_scaling": test_time_scaling,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="MiniLLM Recurrent Depth 実測ベンチマーク")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--out", default="checkpoints/recurrent_depth_bench.json")
    args = parser.parse_args()
    run_recurrent_depth_benchmark(Path(args.out), steps=args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
