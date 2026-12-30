"""実験: 本家 PHOTON 垂直マルチ解像度デコーダ（PhotonHierarchicalMiniLLM × S²-Titans）の実測検証.

同一コーパス・同一ステップ・同程度パラメータ数（約 4.5M〜5.5M）で以下を RTX 4070 上で直接比較する:
  1. Flat-MiniLLM (6層, 従来水平スキャン)
  2. PHOTON-Hier-C4 (4 Global + 2 Bounded Local, chunk_size=4, 垂直階層 + RecGen)
  3. PHOTON-Hier-C4 + S²-Titans (垂直階層 + 上位 S²-Slot 短期記憶 + WHT q4_0 KV)

計測項目:
  - 厳密因果性 & forward vs RecGen 数値一致検証
  - Val PPL（品質）
  - 512トークン生成時の KV キャッシュメモリ (bytes) & 圧縮倍率
  - 512トークン生成スループット (tok/s) & グローバル層呼び出し削減率
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mini_llm.kv_cache import KVCacheConfig  # noqa: E402
from mini_llm.model import MiniLLM, ModelConfig  # noqa: E402
from mini_llm.photon_hierarchy import PhotonHierarchicalMiniLLM, PhotonHierarchyConfig  # noqa: E402
from mini_llm.tokenizer import ByteBPETokenizer  # noqa: E402

OUT_DIR = ROOT / "checkpoints" / "Photon-Hierarchical-MiniLLM"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "photon_hierarchy_report.json"


def build_corpus() -> str:
    parts: list[str] = []
    for p in [
        ROOT / "docs" / "paper_s2_orthoslot_continual.md",
        ROOT / "docs" / "paper_spectral_coordinate_paradox.md",
        ROOT / "src" / "mini_llm" / "model.py",
        ROOT / "src" / "mini_llm" / "photon_hierarchy.py",
        ROOT / "src" / "mini_llm" / "neural_memory.py",
    ]:
        if p.is_file():
            parts.append(p.read_text(encoding="utf-8", errors="ignore"))
    text = "\n\n".join(parts)
    if len(text) < 50000:
        text = text * 3
    return text


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, device: torch.device, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(0, data.numel() - seq_len - 1, (batch_size,), generator=gen)
    x = torch.stack([data[i : i + seq_len] for i in ix]).to(device)
    y = torch.stack([data[i + 1 : i + 1 + seq_len] for i in ix]).to(device)
    return x, y


@torch.no_grad()
def eval_val_ppl(model: torch.nn.Module, val_data: torch.Tensor, seq_len: int, device: torch.device, n_batches: int = 20) -> float:
    model.eval()
    g = torch.Generator().manual_seed(1234)
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(val_data, 8, seq_len, device, g)
        _, loss = model(x, targets=y)
        losses.append(float(loss.item()))
    model.train()
    return round(math.exp(sum(losses) / len(losses)), 3)


def train_and_bench(
    name: str,
    model: torch.nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    *,
    steps: int = 400,
    seq_len: int = 256,
    device: torch.device,
    is_photon: bool,
) -> dict:
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(42)

    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        x, y = get_batch(train_data, 12, seq_len, device, gen)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, loss = model(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = round(time.perf_counter() - t0, 2)
    val_ppl = eval_val_ppl(model, val_data, seq_len, device)

    # --- 推論ベンチマーク: 128 prompt -> 256 tokens 生成 (合計 384 tokens) ---
    model.eval()
    prompt = val_data[:128].unsqueeze(0).to(device)
    results_kv = {}
    for kv_label, kv_cfg in [
        ("f16", KVCacheConfig(kv_type="f16", use_hadamard=False)),
        ("q4_0_wht", KVCacheConfig(kv_type="q4_0", use_hadamard=True)),
    ]:
        # Warmup
        if is_photon:
            _ = model.generate_recgen(prompt[:, :32], max_new_tokens=16, temperature=0.0, kv_config=kv_cfg)
        else:
            _ = model.generate(prompt[:, :32], max_new_tokens=16, temperature=0.0, kv_config=kv_cfg)
        if device.type == "cuda":
            torch.cuda.synchronize()

        stats: dict = {}
        tg0 = time.perf_counter()
        if is_photon:
            _ = model.generate_recgen(prompt, max_new_tokens=256, temperature=0.0, kv_config=kv_cfg, return_stats=stats)
            kv_bytes = int(stats["global_kv_bytes"])
            kv_len = int(stats["global_kv_seq_len"])
            global_calls = int(stats["global_forward_calls"])
        else:
            _ = model.generate(prompt, max_new_tokens=256, temperature=0.0, kv_config=kv_cfg, return_cache_stats=stats)
            kv_bytes = int(stats["memory_bytes"])
            kv_len = int(stats["seq_len"])
            global_calls = 257  # prefill + 256 decode steps
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - tg0
        results_kv[kv_label] = {
            "gen_tokens": 256,
            "elapsed_s": round(dt, 4),
            "tok_per_s": round(256.0 / max(dt, 1e-6), 1),
            "kv_bytes": kv_bytes,
            "kv_seq_len": kv_len,
            "global_forward_calls": global_calls,
        }

    row = {
        "name": name,
        "params": n_params,
        "train_s": train_s,
        "val_ppl": val_ppl,
        "bench": results_kv,
    }
    print(
        f"  [{name:28s}] params={n_params/1e6:.2f}M | ValPPL={val_ppl:6.2f} | "
        f"f16: {results_kv['f16']['tok_per_s']:5.1f} tok/s, KV={results_kv['f16']['kv_bytes']:7d}B (len={results_kv['f16']['kv_seq_len']}) | "
        f"q4_0: {results_kv['q4_0_wht']['tok_per_s']:5.1f} tok/s, KV={results_kv['q4_0_wht']['kv_bytes']:7d}B | "
        f"global_calls={results_kv['f16']['global_forward_calls']}",
        flush=True,
    )
    return row


def verify_recgen_parity(device: torch.device) -> bool:
    """forward() と generate_recgen() が 1 トークンも違わず完全一致することを証明."""
    cfg = PhotonHierarchyConfig(
        vocab_size=128, context_length=64, d_model=64, n_heads=4, n_kv_heads=2,
        n_global_layers=2, n_local_layers=1, chunk_size=4, dropout=0.0, use_neural_memory=False,
    )
    m = PhotonHierarchicalMiniLLM(cfg).to(device).eval()
    for p_len in [3, 4, 5, 8, 11]:
        x = torch.randint(0, 128, (1, p_len), device=device)
        out_rec = m.generate_recgen(x.clone(), max_new_tokens=10, temperature=0.0)
        # Reference: step-by-step full forward()
        ref = x.clone()
        with torch.no_grad():
            for _ in range(10):
                logits, _ = m(ref)
                nxt = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                ref = torch.cat((ref, nxt), dim=1)
        if not torch.equal(out_rec, ref):
            raise AssertionError(f"RecGen parity mismatch for prompt_len={p_len}: {out_rec} != {ref}")
    return True


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 74)
    print(f"PHOTON HIERARCHICAL DECODER x S2-TITANS BENCHMARK (device={device})")
    print("=" * 74, flush=True)

    parity_ok = verify_recgen_parity(device)
    print(f"  [Parity Check] forward() == generate_recgen() across lengths [3,4,5,8,11]: {parity_ok}", flush=True)

    text = build_corpus()
    tok = ByteBPETokenizer()
    tok.train(text, vocab_size=1024)
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    split = int(ids.numel() * 0.9)
    train_data, val_data = ids[:split], ids[split:]
    print(f"  Corpus tokens: train={train_data.numel():,}, val={val_data.numel():,}, vocab={tok.vocab_size}", flush=True)

    rows = []

    # 1. Flat MiniLLM baseline (6 layers)
    torch.manual_seed(42)
    flat_cfg = ModelConfig(
        vocab_size=tok.vocab_size, context_length=512, d_model=256, n_heads=8, n_kv_heads=4,
        n_layers=6, dropout=0.05, use_qk_norm=True, use_neural_memory=False,
    )
    rows.append(train_and_bench("Flat-MiniLLM-6L", MiniLLM(flat_cfg), train_data, val_data, device=device, is_photon=False))

    # 2. PHOTON Hierarchical MiniLLM (4 Global + 2 Bounded Local, C=4)
    torch.manual_seed(42)
    ph_cfg = PhotonHierarchyConfig(
        vocab_size=tok.vocab_size, context_length=512, d_model=256, n_heads=8, n_kv_heads=4,
        n_global_layers=4, n_local_layers=2, chunk_size=4, dropout=0.05, use_qk_norm=True, use_neural_memory=False,
    )
    rows.append(train_and_bench("PHOTON-Hier-C4 (4G+2L)", PhotonHierarchicalMiniLLM(ph_cfg), train_data, val_data, device=device, is_photon=True))

    # 3. PHOTON Hierarchical + S²-Titans (C=4 + S²-Slot global memory)
    torch.manual_seed(42)
    ph_s2_cfg = PhotonHierarchyConfig(
        vocab_size=tok.vocab_size, context_length=512, d_model=256, n_heads=8, n_kv_heads=4,
        n_global_layers=4, n_local_layers=2, chunk_size=4, dropout=0.05, use_qk_norm=True,
        use_neural_memory=True, memory_mode="s2_slot", meta_train_chunks=1,
    )
    m_best = PhotonHierarchicalMiniLLM(ph_s2_cfg)
    rows.append(train_and_bench("PHOTON-Hier-C4 + S2-Titans", m_best, train_data, val_data, device=device, is_photon=True))

    # Save trained PHOTON-Hierarchical + S²-Titans checkpoint
    torch.save({"config": ph_s2_cfg.to_dict(), "model_state_dict": m_best.state_dict()}, OUT_DIR / "photon_hier_s2_latest.pt")

    flat_f16_kv = rows[0]["bench"]["f16"]["kv_bytes"]
    ph_f16_kv = rows[1]["bench"]["f16"]["kv_bytes"]
    ph_q4_kv = rows[2]["bench"]["q4_0_wht"]["kv_bytes"]
    summary = {
        "device": str(device),
        "recgen_exact_parity": parity_ok,
        "kv_reduction_hier_f16_vs_flat_f16": round(flat_f16_kv / max(1, ph_f16_kv), 2),
        "kv_reduction_hier_q4_vs_flat_f16": round(flat_f16_kv / max(1, ph_q4_kv), 2),
        "speedup_hier_f16_vs_flat_f16": round(rows[1]["bench"]["f16"]["tok_per_s"] / max(0.1, rows[0]["bench"]["f16"]["tok_per_s"]), 2),
        "models": rows,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\nSUMMARY: KV compression = {summary['kv_reduction_hier_f16_vs_flat_f16']}x (f16) / "
        f"{summary['kv_reduction_hier_q4_vs_flat_f16']}x (WHT q4_0) | "
        f"RecGen speedup = {summary['speedup_hier_f16_vs_flat_f16']}x -> {OUT_JSON}",
        flush=True,
    )


if __name__ == "__main__":
    main()
