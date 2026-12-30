"""開発①: 新発明 PHOTON-Pulse を「本物の自然言語（日本語＋技術文書＋Pythonコード）」で本格学習＆検証.

1. 実コーパス（日本語対話・独自研究論文・自作AIソースコードの層化混合）で以下 3 モデルを
   RTX 4070 上で同一条件比較（約 6M〜8M パラメータ、600 steps）:
     - Flat-MiniLLM-6L (従来水平スキャン)
     - Fixed-PHOTON-C4 (本家固定チャンク C=4)
     - ★ PHOTON-Pulse (新発明: 動的サプライズ境界 C=1..8 + パルス記憶バンク Cross-Readout + S²-Titans)
2. 学習済み PHOTON-Pulse に「日本語＋コード＋数値＋固有名詞」が混在する未見の実文章を通し、
   トークン単位のパルス発火確率 p_t を計測（ヒートマップ可視化データ保存）。
   -> 定型語（助詞・共通構文）は低発火（高圧縮）、固有名詞・コード記号・数値は高発火（自動ズーム）
      となるかを自然言語上で直接検証する！
3. Web アプリ（mini-llm-app）のモデル切替一覧 `mini-photon-pulse` から即対話できるよう
   `checkpoints/photon_pulse_ja/latest.pt` + `tokenizer.json` を保存する。
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mini_llm.kv_cache import KVCacheConfig  # noqa: E402
from mini_llm.model import MiniLLM, ModelConfig  # noqa: E402
from mini_llm.photon_hierarchy import PhotonHierarchicalMiniLLM, PhotonHierarchyConfig  # noqa: E402
from mini_llm.photon_pulse import PhotonPulseConfig, PhotonPulseMiniLLM  # noqa: E402
from mini_llm.tokenizer import ByteBPETokenizer  # noqa: E402

OUT_DIR = ROOT / "checkpoints" / "photon_pulse_ja"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "photon_pulse_real_report.json"


def build_stratified_real_corpus() -> tuple[str, str]:
    """日本語対話・論文ドキュメント・Pythonコードの層化混合コーパス（train/val 厳密分離）を構築."""
    buckets: list[str] = []
    # 1. 日本語サンプル＆独自研究ドキュメント（日本語比率を高く保つ）
    for p in [
        ROOT / "data" / "sample_ja.txt",
        ROOT / "docs" / "paper_s2_orthoslot_continual.md",
        ROOT / "docs" / "invention_photon_pulse.md",
        ROOT / "docs" / "PORTFOLIO.md",
        ROOT / "README.md",
    ]:
        if p.is_file():
            buckets.append(p.read_text(encoding="utf-8", errors="ignore"))

    # 2. コア Python ソースコード
    for p in [
        ROOT / "src" / "mini_llm" / "model.py",
        ROOT / "src" / "mini_llm" / "photon_pulse.py",
        ROOT / "src" / "mini_llm" / "photon_hierarchy.py",
        ROOT / "src" / "mini_llm" / "neural_memory.py",
    ]:
        if p.is_file():
            buckets.append(p.read_text(encoding="utf-8", errors="ignore"))

    # 各ファイルから末尾 12% を厳密な held-out val に分離
    train_parts: list[str] = []
    val_parts: list[str] = []
    for txt in buckets:
        cut = int(len(txt) * 0.88)
        train_parts.append(txt[:cut])
        val_parts.append(txt[cut:])
    return "\n\n".join(train_parts), "\n\n".join(val_parts)


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, device: torch.device, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    hi = max(1, data.numel() - seq_len - 1)
    ix = torch.randint(0, hi, (batch_size,), generator=gen)
    x = torch.stack([data[i : i + seq_len] for i in ix]).to(device)
    y = torch.stack([data[i + 1 : i + 1 + seq_len] for i in ix]).to(device)
    return x, y


@torch.no_grad()
def eval_val_ppl(model: torch.nn.Module, val_data: torch.Tensor, seq_len: int, device: torch.device, n_batches: int = 24) -> float:
    model.eval()
    g = torch.Generator().manual_seed(777)
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(val_data, 8, seq_len, device, g)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(float(loss.item()))
    model.train()
    return round(math.exp(sum(losses) / len(losses)), 3)


def bench_model(
    name: str,
    model: torch.nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    *,
    mode: str,
    steps: int,
    seq_len: int,
    device: torch.device,
) -> dict:
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=0.04, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    gen = torch.Generator().manual_seed(42)

    t0 = time.perf_counter()
    best_ppl = float("inf")
    best_state = None
    model.train()
    for step in range(1, steps + 1):
        x, y = get_batch(train_data, 12, seq_len, device, gen)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, loss = model(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 80 == 0 or step == steps:
            cur_ppl = eval_val_ppl(model, val_data, seq_len, device, n_batches=16)
            if cur_ppl < best_ppl:
                best_ppl = cur_ppl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = round(time.perf_counter() - t0, 2)
    val_ppl = eval_val_ppl(model, val_data, seq_len, device)

    # 推論ベンチ: 128 prompt -> 192 tokens 生成 (合計 320 tokens)
    model.eval()
    prompt = val_data[:128].unsqueeze(0).to(device)
    kv_cfg = KVCacheConfig(kv_type="q4_0", use_hadamard=True)
    # Warmup
    if mode == "flat":
        _ = model.generate(prompt[:, :32], max_new_tokens=12, temperature=0.0, kv_config=kv_cfg)
    elif mode == "hier":
        _ = model.generate_recgen(prompt[:, :32], max_new_tokens=12, temperature=0.0, kv_config=kv_cfg)
    else:
        _ = model.generate_pulse_recgen(prompt[:, :32], max_new_tokens=12, temperature=0.0, kv_config=kv_cfg)
    if device.type == "cuda":
        torch.cuda.synchronize()

    stats: dict = {}
    tg0 = time.perf_counter()
    if mode == "flat":
        _ = model.generate(prompt, max_new_tokens=192, temperature=0.0, kv_config=kv_cfg, return_cache_stats=stats)
        kv_bytes = int(stats["memory_bytes"])
        kv_len = int(stats["seq_len"])
        g_calls = 193
    elif mode == "hier":
        _ = model.generate_recgen(prompt, max_new_tokens=192, temperature=0.0, kv_config=kv_cfg, return_stats=stats)
        kv_bytes = int(stats["global_kv_bytes"])
        kv_len = int(stats["global_kv_seq_len"])
        g_calls = int(stats["global_forward_calls"])
    else:
        _ = model.generate_pulse_recgen(prompt, max_new_tokens=192, temperature=0.0, kv_config=kv_cfg, return_stats=stats)
        kv_bytes = int(stats["global_kv_bytes"])
        kv_len = int(stats["global_kv_seq_len"])
        g_calls = int(stats["global_forward_calls"])
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = max(1e-5, time.perf_counter() - tg0)
    tok_s = round(192.0 / dt, 1)

    row = {
        "name": name,
        "params": n_params,
        "train_s": train_s,
        "val_ppl": val_ppl,
        "q4_tok_per_s": tok_s,
        "q4_kv_bytes": kv_bytes,
        "kv_seq_len": kv_len,
        "global_forward_calls": g_calls,
    }
    print(
        f"  [{name:26s}] params={n_params/1e6:4.2f}M | ValPPL={val_ppl:6.2f} | "
        f"q4_0={tok_s:5.1f} tok/s | KV={kv_bytes:7d}B (len={kv_len:3d}) | g_calls={g_calls:3d} | {train_s:4.1f}s",
        flush=True,
    )
    return row


@torch.no_grad()
def analyze_real_text_heatmap(model: PhotonPulseMiniLLM, tok: ByteBPETokenizer, device: torch.device) -> dict:
    """実自然言語＋コード文でのトークン別パルス発火ヒートマップとカテゴリ別平均発火率を計測."""
    sample_text = (
        "自作AIのAetherはRTX4070で動作します。重要キーはKEY_9421=7784です。"
        "def compute_gate(rho: float) -> float: return max(0.0, min(1.0, (rho - 0.18) / 0.12))"
    )
    ids = tok.encode(sample_text)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    model.eval()
    _, _, aux = model(x, return_aux=True)
    probs = aux["pulse_probs"][0].cpu().tolist()

    tokens_info = []
    num_code_probs = []
    other_probs = []
    for tid, p in zip(ids, probs):
        piece = tok.decode([tid])
        is_special = bool(re.search(r"[0-9A-Z_=()\[\]:/.\-]", piece))
        if is_special:
            num_code_probs.append(p)
        else:
            other_probs.append(p)
        tokens_info.append({
            "token": piece,
            "prob": round(float(p), 4),
            "fired": bool(p >= model.config.pulse_threshold),
            "is_code_or_num": is_special,
        })

    mean_cn = sum(num_code_probs) / max(1, len(num_code_probs))
    mean_ot = sum(other_probs) / max(1, len(other_probs))
    return {
        "sample_text": sample_text,
        "actual_pulse_rate": round(float(aux["actual_pulse_rate"]), 4),
        "effective_compression": float(aux["effective_compression"]),
        "mean_prob_code_num_upper": round(mean_cn, 4),
        "mean_prob_general_text": round(mean_ot, 4),
        "tokens": tokens_info,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 76)
    print(f"V2.0 DEV #1: PHOTON-PULSE REAL JAPANESE+CODE CORPUS SCALE & HEATMAP ({device})")
    print("=" * 76, flush=True)

    train_txt, val_txt = build_stratified_real_corpus()
    tok = ByteBPETokenizer()
    tok.train(train_txt, vocab_size=2048)
    tok.save(OUT_DIR / "tokenizer.json")

    train_ids = torch.tensor(tok.encode(train_txt), dtype=torch.long)
    val_ids = torch.tensor(tok.encode(val_txt), dtype=torch.long)
    print(f"  Real Corpus: train={train_ids.numel():,} tok | val={val_ids.numel():,} tok | vocab={tok.vocab_size}", flush=True)

    seq_len = 256
    steps = 400
    rows = []

    # 1. Flat MiniLLM-6L (d=320)
    torch.manual_seed(42)
    rows.append(bench_model(
        "Flat-MiniLLM-6L",
        MiniLLM(ModelConfig(
            vocab_size=tok.vocab_size, context_length=512, d_model=320, n_heads=8, n_kv_heads=4,
            n_layers=6, dropout=0.15, use_qk_norm=True, use_neural_memory=False,
        )),
        train_ids, val_ids, mode="flat", steps=steps, seq_len=seq_len, device=device,
    ))

    # 2. Fixed PHOTON C=4
    torch.manual_seed(42)
    rows.append(bench_model(
        "Fixed-PHOTON-C4",
        PhotonHierarchicalMiniLLM(PhotonHierarchyConfig(
            vocab_size=tok.vocab_size, context_length=512, d_model=320, n_heads=8, n_kv_heads=4,
            n_global_layers=4, n_local_layers=2, chunk_size=4, dropout=0.15, use_qk_norm=True, use_neural_memory=False,
        )),
        train_ids, val_ids, mode="hier", steps=steps, seq_len=seq_len, device=device,
    ))

    # 3. ★ PHOTON-Pulse v2 (Sliding-Window Local + Pulse Bank Cross-Readout + S²-Titans)
    torch.manual_seed(42)
    pulse_cfg = PhotonPulseConfig(
        vocab_size=tok.vocab_size, context_length=512, d_model=320, n_heads=8, n_kv_heads=4,
        n_global_layers=4, n_local_layers=2, max_chunk_size=8, target_pulse_rate=0.25,
        pulse_threshold=0.48, rate_loss_weight=0.35, surprise_align_weight=0.25,
        dropout=0.15, use_qk_norm=True, use_neural_memory=True, memory_mode="s2_slot",
    )
    pulse_model = PhotonPulseMiniLLM(pulse_cfg)
    rows.append(bench_model(
        "PHOTON-Pulse + S2 (NEW)",
        pulse_model,
        train_ids, val_ids, mode="pulse", steps=steps, seq_len=seq_len, device=device,
    ))

    # Save checkpoint for Web app (`mini-photon-pulse`)
    torch.save(
        {
            "arch": "photon_pulse",
            "config": pulse_cfg.to_dict(),
            "model_state_dict": pulse_model.state_dict(),
            "tokenizer_path": str(OUT_DIR / "tokenizer.json"),
        },
        OUT_DIR / "latest.pt",
    )

    heatmap = analyze_real_text_heatmap(pulse_model, tok, device)
    print(
        f"  [Real-Text Heatmap] eff_comp={heatmap['effective_compression']}x | "
        f"code/num/upper prob={heatmap['mean_prob_code_num_upper']:.3f} vs general={heatmap['mean_prob_general_text']:.3f}",
        flush=True,
    )

    report = {
        "device": str(device),
        "train_tokens": int(train_ids.numel()),
        "val_tokens": int(val_ids.numel()),
        "vocab_size": tok.vocab_size,
        "models": rows,
        "heatmap": heatmap,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
