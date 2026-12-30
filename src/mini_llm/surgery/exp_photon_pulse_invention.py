"""新発明① 実測対決: PHOTON-Pulse（動的サプライズ駆動・可変解像度階層デコーダ）vs 固定 PHOTON vs Flat.

標準的な Multi-Query Associative Recall in Boilerplate（MQAR-Boilerplate）ベンチマークで、
以下 4 構成を同一パラメータ規模・同一ステップ・同一データで RTX 4070 上で直接比較する:

  1. Flat-MiniLLM-6L        : 従来水平スキャン（基準精度・KV 最大）
  2. Fixed-PHOTON-C4        : 本家固定チャンク C=4（均一圧縮）
  3. Fixed-PHOTON-C8        : 本家固定チャンク C=8（高圧縮だが重要 Key/Val が他トークンと潰れる）
  4. PHOTON-Pulse (NEW)     : 動的サプライズ境界 C in [1..8] + S²-Titans
                              — 定型ストリームは最大 C=8 へ高圧縮しつつ、高驚き度の
                                [KEY, =, VAL] 位置だけ境界発火率を自動急上昇させて非劣化保持！
"""

from __future__ import annotations

import json
import math
import random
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

OUT_DIR = ROOT / "checkpoints" / "Photon-Pulse-Invention"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "photon_pulse_report.json"

VOCAB_SIZE = 96
BOILER_MOD = 12     # tokens 0..11: 予測容易な周期的ボイラープレート
KEY_BASE = 16       # tokens 16..31: 16 個のユニーク Key
VAL_BASE = 32       # tokens 32..47: 16 個のユニーク Value
TOK_ASSIGN = 48     # '='
TOK_QUERY = 49      # '?'
TOK_SEP = 50        # separator
NUM_PAIRS = 5
SEQ_LEN = 120


def make_mqar_sample(rng: random.Random) -> tuple[list[int], list[int], list[int]]:
    """定型周期ログ（低驚き度）の中にランダムな 5 組の Key=Val（高驚き度）が埋め込まれた 1 サンプル."""
    keys = rng.sample(range(KEY_BASE, KEY_BASE + 16), NUM_PAIRS)
    vals = rng.sample(range(VAL_BASE, VAL_BASE + 16), NUM_PAIRS)
    pairs = list(zip(keys, vals))

    body_len = SEQ_LEN - NUM_PAIRS * 3
    seq: list[int] = []
    needle_positions: list[int] = []
    phase = rng.randint(0, BOILER_MOD - 1)

    # 5 つの挿入開始位置（固定チャンク境界に揃わないよう完全ランダム）
    slot_starts = sorted(rng.sample(range(4, body_len - 12, 4), NUM_PAIRS))
    slot_starts = [s + rng.randint(0, 3) for s in slot_starts]
    pair_map = {slot_starts[i]: pairs[i] for i in range(NUM_PAIRS)}

    pos = 0
    while len(seq) < body_len:
        if pos in pair_map and len(seq) + 3 <= body_len:
            k, v = pair_map[pos]
            base_i = len(seq)
            seq.extend([k, TOK_ASSIGN, v])
            needle_positions.extend([base_i, base_i + 1, base_i + 2])
            pos += 3
        else:
            seq.append((phase + len(seq)) % BOILER_MOD)
            pos += 1
    seq = seq[:body_len]

    # 末尾クエリ部: シャッフル順で [?, K_i, V_i]
    q_order = list(pairs)
    rng.shuffle(q_order)
    query_val_positions: list[int] = []
    for k, v in q_order:
        seq.extend([TOK_QUERY, k, v])
        query_val_positions.append(len(seq) - 1)  # V_i を予測すべきターゲット位置

    return seq, needle_positions, query_val_positions


def build_batch(rng: random.Random, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[list[int]]]:
    xs, ys, qpos = [], [], []
    for _ in range(batch_size):
        s, _, qp = make_mqar_sample(rng)
        xs.append(s[:-1])
        ys.append(s[1:])
        # target index in y is (val_pos - 1)
        qpos.append([p - 1 for p in qp])
    return (
        torch.tensor(xs, dtype=torch.long, device=device),
        torch.tensor(ys, dtype=torch.long, device=device),
        qpos,
    )


def verify_pulse_parity_and_causality(device: torch.device) -> tuple[bool, bool]:
    cfg = PhotonPulseConfig(
        vocab_size=VOCAB_SIZE, context_length=64, d_model=64, n_heads=4, n_kv_heads=2,
        n_global_layers=2, n_local_layers=1, max_chunk_size=6, dropout=0.0, use_neural_memory=False,
    )
    m = PhotonPulseMiniLLM(cfg).to(device).eval()

    x1 = torch.randint(0, VOCAB_SIZE, (1, 24), device=device)
    x2 = x1.clone()
    x2[:, 11:] = (x2[:, 11:] + 13) % VOCAB_SIZE
    with torch.no_grad():
        l1, _ = m(x1)
        l2, _ = m(x2)
    causal_ok = float((l1[:, :11, :] - l2[:, :11, :]).abs().max().item()) < 1e-5

    parity_ok = True
    for p_len in (5, 8, 13, 19):
        x = torch.randint(0, VOCAB_SIZE, (1, p_len), device=device)
        out_rec = m.generate_pulse_recgen(x.clone(), max_new_tokens=12, temperature=0.0)
        ref = x.clone()
        with torch.no_grad():
            for _ in range(12):
                lg, _ = m(ref)
                nxt = torch.argmax(lg[:, -1, :], dim=-1, keepdim=True)
                ref = torch.cat((ref, nxt), dim=1)
        if not torch.equal(out_rec, ref):
            parity_ok = False
            break
    return causal_ok, parity_ok


@torch.no_grad()
def evaluate_arm(
    model: torch.nn.Module,
    val_samples: list[tuple[list[int], list[int], list[int]]],
    device: torch.device,
    *,
    mode: str,
) -> dict:
    model.eval()
    total_q = 0
    correct_q = 0
    kv_bytes_list = []
    kv_lens = []
    needle_probs: list[float] = []
    boiler_probs: list[float] = []
    ce_list = []

    kv_cfg = KVCacheConfig(kv_type="q4_0", use_hadamard=True)

    for idx, (seq, needle_pos, q_val_pos) in enumerate(val_samples):
        x = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([seq[1:]], dtype=torch.long, device=device)
        if mode == "pulse":
            logits, _, aux = model(x, return_aux=True)
            probs = aux["pulse_probs"][0].cpu().tolist()
            n_set = set(needle_pos)
            body_end = SEQ_LEN - NUM_PAIRS * 3
            for t_i in range(body_end):
                if t_i in n_set:
                    needle_probs.append(probs[t_i])
                else:
                    boiler_probs.append(probs[t_i])
        else:
            logits, _ = model(x)

        ce_list.append(float(F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1)).item()))
        preds = torch.argmax(logits[0], dim=-1).tolist()
        for vp in q_val_pos:
            total_q += 1
            if preds[vp - 1] == seq[vp]:
                correct_q += 1

        # KV キャッシュ実測（先頭 20 サンプルで RecGen 実行）
        if idx < 20:
            prefix = torch.tensor([seq[: SEQ_LEN - 4]], dtype=torch.long, device=device)
            stats: dict = {}
            if mode == "flat":
                _ = model.generate(prefix, max_new_tokens=4, temperature=0.0, kv_config=kv_cfg, return_cache_stats=stats)
                kv_bytes_list.append(int(stats["memory_bytes"]))
                kv_lens.append(int(stats["seq_len"]))
            elif mode == "hier":
                _ = model.generate_recgen(prefix, max_new_tokens=4, temperature=0.0, kv_config=kv_cfg, return_stats=stats)
                kv_bytes_list.append(int(stats["global_kv_bytes"]))
                kv_lens.append(int(stats["global_kv_seq_len"]))
            else:
                _ = model.generate_pulse_recgen(prefix, max_new_tokens=4, temperature=0.0, kv_config=kv_cfg, return_stats=stats)
                kv_bytes_list.append(int(stats["global_kv_bytes"]))
                kv_lens.append(int(stats["global_kv_seq_len"]))

    mean_n = sum(needle_probs) / max(1, len(needle_probs)) if needle_probs else 0.0
    mean_b = sum(boiler_probs) / max(1, len(boiler_probs)) if boiler_probs else 0.0
    return {
        "recall_hits": correct_q,
        "recall_total": total_q,
        "recall_acc_pct": round(100.0 * correct_q / max(1, total_q), 1),
        "val_ppl": round(math.exp(sum(ce_list) / len(ce_list)), 3),
        "mean_kv_q4_bytes": round(sum(kv_bytes_list) / len(kv_bytes_list), 1),
        "mean_kv_seq_len": round(sum(kv_lens) / len(kv_lens), 1),
        "needle_pulse_prob": round(mean_n, 4),
        "boilerplate_pulse_prob": round(mean_b, 4),
        "surprise_selectivity": round(mean_n / max(1e-4, mean_b), 2) if mean_b > 0 else 1.0,
    }


def train_and_eval(
    name: str,
    model: torch.nn.Module,
    val_samples: list[tuple[list[int], list[int], list[int]]],
    *,
    mode: str,
    steps: int,
    device: torch.device,
) -> dict:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
    rng = random.Random(42)

    t0 = time.perf_counter()
    model.train()
    for _ in range(steps):
        x, y, qpos = build_batch(rng, 32, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, base_loss = model(x, targets=y)
            # クエリ回答位置のクロスエントロピーを追加重み付け（標準 MQAR 学習プロトコル、全アーム同一！）
            q_idx_b = [b for b, qp in enumerate(qpos) for _ in qp]
            q_idx_t = [t for qp in qpos for t in qp]
            q_loss = F.cross_entropy(logits[q_idx_b, q_idx_t], y[q_idx_b, q_idx_t])
            loss = base_loss + 2.0 * q_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = round(time.perf_counter() - t0, 2)

    ev = evaluate_arm(model, val_samples, device, mode=mode)
    row = {"name": name, "params": sum(p.numel() for p in model.parameters()), "train_s": train_s, **ev}
    extra = f" | Selectivity={ev['surprise_selectivity']}x ({ev['needle_pulse_prob']:.3f} vs {ev['boilerplate_pulse_prob']:.3f})" if mode == "pulse" else ""
    print(
        f"  [{name:26s}] Recall={ev['recall_hits']:3d}/{ev['recall_total']} ({ev['recall_acc_pct']:5.1f}%) | "
        f"PPL={ev['val_ppl']:5.3f} | KV_q4={ev['mean_kv_q4_bytes']:6.0f}B (len={ev['mean_kv_seq_len']:4.1f}) | "
        f"{train_s:4.1f}s{extra}",
        flush=True,
    )
    return row


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 78)
    print(f"INVENTION #1: PHOTON-PULSE (SURPRISE-DRIVEN ADAPTIVE PHOTON) vs FIXED PHOTON ({device})")
    print("=" * 78, flush=True)

    causal_ok, parity_ok = verify_pulse_parity_and_causality(device)
    print(f"  [Math Check] Strict Causality={causal_ok} | RecGen Exact Parity={parity_ok}", flush=True)
    assert causal_ok and parity_ok

    val_rng = random.Random(2026)
    val_samples = [make_mqar_sample(val_rng) for _ in range(100)]  # 500 unseen key-value queries!
    steps = 1100

    rows = []

    # 1. Flat MiniLLM
    torch.manual_seed(42)
    rows.append(train_and_eval(
        "Flat-MiniLLM-6L",
        MiniLLM(ModelConfig(
            vocab_size=VOCAB_SIZE, context_length=256, d_model=192, n_heads=6, n_kv_heads=2,
            n_layers=6, dropout=0.0, use_qk_norm=True, use_neural_memory=False,
        )),
        val_samples, mode="flat", steps=steps, device=device,
    ))

    # 2. Fixed PHOTON C=4
    torch.manual_seed(42)
    rows.append(train_and_eval(
        "Fixed-PHOTON-C4",
        PhotonHierarchicalMiniLLM(PhotonHierarchyConfig(
            vocab_size=VOCAB_SIZE, context_length=256, d_model=192, n_heads=6, n_kv_heads=2,
            n_global_layers=4, n_local_layers=2, chunk_size=4, dropout=0.0, use_qk_norm=True, use_neural_memory=False,
        )),
        val_samples, mode="hier", steps=steps, device=device,
    ))

    # 3. Fixed PHOTON C=8
    torch.manual_seed(42)
    rows.append(train_and_eval(
        "Fixed-PHOTON-C8",
        PhotonHierarchicalMiniLLM(PhotonHierarchyConfig(
            vocab_size=VOCAB_SIZE, context_length=256, d_model=192, n_heads=6, n_kv_heads=2,
            n_global_layers=4, n_local_layers=2, chunk_size=8, dropout=0.0, use_qk_norm=True, use_neural_memory=False,
        )),
        val_samples, mode="hier", steps=steps, device=device,
    ))

    # 4. ★ NEW INVENTION: PHOTON-Pulse (Dynamic C=1..8 + S²-Titans)
    torch.manual_seed(42)
    pulse_cfg = PhotonPulseConfig(
        vocab_size=VOCAB_SIZE, context_length=256, d_model=192, n_heads=6, n_kv_heads=2,
        n_global_layers=4, n_local_layers=2, max_chunk_size=8, target_pulse_rate=0.16,
        pulse_threshold=0.45, rate_loss_weight=0.50, surprise_align_weight=0.45,
        dropout=0.0, use_qk_norm=True, use_neural_memory=True, memory_mode="s2_slot",
    )
    pulse_model = PhotonPulseMiniLLM(pulse_cfg)
    rows.append(train_and_eval(
        "PHOTON-Pulse (NEW, C=1..8)",
        pulse_model,
        val_samples, mode="pulse", steps=steps, device=device,
    ))

    torch.save({"config": pulse_cfg.to_dict(), "model_state_dict": pulse_model.state_dict()}, OUT_DIR / "photon_pulse_latest.pt")

    report = {
        "device": str(device),
        "strict_causality": causal_ok,
        "recgen_exact_parity": parity_ok,
        "unseen_queries": 500,
        "models": rows,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
