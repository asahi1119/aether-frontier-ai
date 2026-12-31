"""Titans Meta-TTT ストリーミング記憶直接検証（Claude Opus 5.5 提案 #3 の RTX 4070 実測）.

従来の「memory_state=None で val PPL だけ測る」評価では、推論時記憶 (NeuralMemory) が本当に
効いているかを検証できなかった。本スクリプトでは以下を直接証明する:

1. Meta-TTT 既定 (`meta_train_chunks=4`, モメンタム `eta` 整合) により `k_proj / v_proj / gate_proj`
   すべてに勾配が流れ、学習済みモデルが「文書の序盤チャンクに現れた文書固有の連想キー・バリュー」を
   推論時 Fast Weights へ書き込んで後半チャンクで想起できること（ΔNLL = NLL_mem - NLL_nomem < 0）。
2. チャンク境界を跨ぐ長文ストリーム（コンテキスト窓を超えるため Attention からは序盤チャンクが完全に見えない条件！）
   で、記憶あり (L2 / MIRAS Huber × S²-Slot) と記憶なしを直接対決させる。
3. 途中に外れ値ノイズバーストを混入した場合の MIRAS Huber 頑健性、および 20 ステップ連続更新時の
   `s2_slot` 非飽和（重み張り付きゼロ）を実測する。
"""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from mini_llm.model import MiniLLM, ModelConfig

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "checkpoints" / "Titans-Streaming-Eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "titans_streaming_report.json"

# トークン予約: 0=PAD, 1=SEP, 2=DEFINE, 3=QUERY, 4..35=KEY(32種), 36..67=VAL(32種), 68..95=FILLER(28種)
VOCAB_SIZE = 96
TOK_DEF = 2
TOK_QRY = 3
KEY_LO, KEY_HI = 4, 36
VAL_LO, VAL_HI = 36, 68
FIL_LO, FIL_HI = 68, 96


def make_doc_batch(
    batch_size: int,
    *,
    n_pairs: int = 4,
    chunk_len: int = 32,
    n_chunks: int = 4,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """文書固有の (KEY -> VAL) マッピングを前半チャンクで定義し、後半チャンクで再参照する長文を生成.

    戻り値: (seq [B, chunk_len * n_chunks + 1], query_val_mask [B, chunk_len * n_chunks])
      query_val_mask は後半チャンク内で「文書固有の VAL を予測すべき位置」が True。
    """
    g = torch.Generator().manual_seed(seed)
    total_len = chunk_len * n_chunks + 1
    seq = torch.randint(FIL_LO, FIL_HI, (batch_size, total_len), generator=g)
    q_mask = torch.zeros((batch_size, total_len - 1), dtype=torch.bool)

    for b in range(batch_size):
        perm_k = torch.randperm(KEY_HI - KEY_LO, generator=g)[:n_pairs] + KEY_LO
        perm_v = torch.randperm(VAL_HI - VAL_LO, generator=g)[:n_pairs] + VAL_LO

        # Chunk 0 (前半): 文書固有の定義 [TOK_DEF, KEY, VAL] を配置
        pos = 2
        for i in range(n_pairs):
            seq[b, pos] = TOK_DEF
            seq[b, pos + 1] = perm_k[i]
            seq[b, pos + 2] = perm_v[i]
            pos += 5

        # Chunk 1..n_chunks-1 (中盤〜後半): 同じマッピングへのクエリ [TOK_QRY, KEY, VAL] を配置
        for c in range(1, n_chunks):
            c_start = c * chunk_len
            q_pos = c_start + 3
            order = torch.randperm(n_pairs, generator=g)
            for idx_i in order:
                if q_pos + 2 >= (c + 1) * chunk_len:
                    break
                seq[b, q_pos] = TOK_QRY
                seq[b, q_pos + 1] = perm_k[idx_i]
                seq[b, q_pos + 2] = perm_v[idx_i]
                # 予測対象: seq[b, q_pos + 1] (KEY) を読んだ直後に seq[b, q_pos + 2] (VAL) を予測する位置
                q_mask[b, q_pos + 1] = True
                q_pos += 6

    return seq.to(device), q_mask.to(device)


def train_meta_ttt_model(
    *,
    memory_mode: str,
    attentional_bias: str,
    seed: int,
    steps: int,
    device: torch.device,
) -> tuple[MiniLLM, dict[str, float]]:
    """チャンク独立 Meta-TTT 学習: Attention 窓をチャンク長 (32) に限定し、チャンク跨ぎの記憶リレーを強制学習する."""
    torch.manual_seed(seed)
    chunk_len = 32
    cfg = ModelConfig(
        vocab_size=VOCAB_SIZE,
        context_length=chunk_len,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=3,
        dropout=0.0,
        use_neural_memory=True,
        memory_mode=memory_mode,
        meta_train_chunks=4,
        attentional_bias=attentional_bias,
        miras_huber_delta=0.5,
    )
    model = MiniLLM(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.01)

    grad_norms: dict[str, float] = {}
    for step in range(steps):
        seq, q_mask = make_doc_batch(24, n_pairs=4, chunk_len=chunk_len, n_chunks=4, seed=seed * 1000 + step, device=device)
        opt.zero_grad()
        # 微分可能な Fast Weights 状態をチャンク 0 -> 1 -> 2 -> 3 へ引き継ぐ（Attention はチャンク外を見られない！）
        mem_st = model.create_memory_state(seq.size(0), device=device, differentiable=True)
        # Chunk 0: 定義チャンクを読み込んで記憶を書き込み
        c0_x, c0_y = seq[:, :chunk_len], seq[:, 1 : chunk_len + 1]
        _, l0 = model(c0_x, targets=c0_y, memory_state=mem_st, update_memory=True)
        total_loss = 0.2 * l0

        # Chunk 1..3: 独立チャンクでクエリ予測（Titans Fast Weights に記憶していなければ絶対に当てられない！）
        for c in range(1, 4):
            s0, s1 = c * chunk_len, (c + 1) * chunk_len
            xc, yc, mc = seq[:, s0:s1], seq[:, s0 + 1 : s1 + 1], q_mask[:, s0:s1]
            logits, lc = model(xc, targets=yc, memory_state=mem_st, update_memory=False)
            assert lc is not None
            q_loss = F.cross_entropy(logits[mc], yc[mc]) if mc.any() else lc
            total_loss = total_loss + 0.1 * lc + q_loss

        total_loss.backward()
        if step == 0:
            nm = model.blocks[0].neural_memory
            assert nm is not None
            grad_norms = {
                "k_proj": float(nm.k_proj.weight.grad.norm().item()) if nm.k_proj.weight.grad is not None else 0.0,
                "v_proj": float(nm.v_proj.weight.grad.norm().item()) if nm.v_proj.weight.grad is not None else 0.0,
                "q_proj": float(nm.q_proj.weight.grad.norm().item()) if nm.q_proj.weight.grad is not None else 0.0,
                "gate_proj": float(nm.gate_proj.weight.grad.norm().item()) if nm.gate_proj.weight.grad is not None else 0.0,
            }
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    return model.eval(), grad_norms


@torch.no_grad()
def evaluate_cross_chunk_streaming(
    model: MiniLLM,
    *,
    use_memory: bool,
    inject_outlier_burst: bool = False,
    n_eval_docs: int = 64,
    seed: int = 9000,
    device: torch.device,
) -> dict[str, float]:
    """チャンク独立フォワード（Attention はチャンク外を見られない！）で推論時記憶の実力を直接測定する.

    1. Chunk 0 (定義チャンク) を `update_memory=True` でモデルに通し、Fast Weights へ記憶を書き込む。
    2. `inject_outlier_burst=True` の場合、中間に 18x 破損ノイズバーストを注入して記憶への耐性をテスト。
    3. Chunk 1..3 (クエリチャンク) を **KV キャッシュなし（Attention からは Chunk 0 が不可視！）** で通し、
       文書固有の VAL 予測位置における NLL と Top-1 正答率を計測する。
    """
    seq, q_mask = make_doc_batch(n_eval_docs, n_pairs=4, chunk_len=32, n_chunks=4, seed=seed, device=device)
    chunk_len = 32
    mem_state = model.create_memory_state(n_eval_docs, device=device) if use_memory else None

    # Chunk 0: 定義チャンクを読み込んで記憶書き込み
    c0 = seq[:, :chunk_len]
    _ = model(c0, memory_state=mem_state, update_memory=use_memory)

    # 任意: 外れ値ノイズバースト（破損アクティベーションによる記憶破壊テスト）
    if use_memory and inject_outlier_burst and mem_state is not None:
        g = torch.Generator().manual_seed(seed + 77)
        noise_x = (torch.randn((n_eval_docs, 16, model.config.d_model), generator=g) * 18.0).to(device)
        for blk, st in zip(model.blocks, mem_state.layers):
            if blk.neural_memory is not None and st is not None:
                blk.neural_memory.memorize(noise_x, st)

    # Chunk 1..3: 独立チャンク評価（Attention 窓からは Chunk 0 が完全に見えない → 記憶だけで答える！）
    nlls: list[float] = []
    correct = 0
    total = 0
    for c in range(1, 4):
        s0 = c * chunk_len
        s1 = (c + 1) * chunk_len
        xc = seq[:, s0:s1]
        yc = seq[:, s0 + 1 : s1 + 1]
        mc = q_mask[:, s0:s1]
        logits, _ = model(xc, memory_state=mem_state, update_memory=False)
        # クエリ位置（VAL 予測位置）のみの NLL & Top-1 正答率
        if mc.any():
            sel_logits = logits[mc]
            sel_targets = yc[mc]
            nll = float(F.cross_entropy(sel_logits, sel_targets).item())
            nlls.append(nll)
            preds = sel_logits.argmax(dim=-1)
            correct += int((preds == sel_targets).sum().item())
            total += int(sel_targets.numel())

    mean_nll = sum(nlls) / max(1, len(nlls))
    acc = 100.0 * correct / max(1, total)
    return {"query_nll": round(mean_nll, 4), "query_ppl": round(math.exp(mean_nll), 2), "query_acc_pct": round(acc, 1)}


@torch.no_grad()
def check_s2_slot_long_horizon_nonsaturation(model: MiniLLM, device: torch.device, n_steps: int = 20) -> dict[str, Any]:
    """s2_slot を 20 ステップ連続更新しても全スロット満杯・重み ±1.5 張り付きにならないことを検証."""
    st = model.create_memory_state(1, device=device)
    g = torch.Generator().manual_seed(42)
    occs: list[float] = []
    clamped_ratios: list[float] = []
    for _ in range(n_steps):
        x = (torch.randn((1, 16, model.config.d_model), generator=g) * 0.8).to(device)
        for blk, lst in zip(model.blocks, st.layers):
            if blk.neural_memory is not None and lst is not None:
                blk.neural_memory.memorize(x, lst)
        lst0 = st.layers[0]
        assert lst0 is not None and lst0.slot_mask1 is not None
        occs.append(float(lst0.slot_mask1.float().mean().item()))
        clamped_ratios.append(float((lst0.w1.abs() >= 1.49).float().mean().item()))
    return {
        "steps": n_steps,
        "final_occupancy": round(occs[-1], 3),
        "max_occupancy": round(max(occs), 3),
        "final_clamped_ratio": round(clamped_ratios[-1], 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== TITANS META-TTT STREAMING MEMORY EVALUATION (device={device}) ===")

    report: dict[str, Any] = {"device": str(device), "arms": {}}
    configs = [
        ("l2_dense", "dense", "l2"),
        ("miras_s2_slot", "s2_slot", "miras_huber"),
    ]

    for name, mem_mode, bias in configs:
        clean_nomem_nlls, clean_mem_nlls, clean_mem_accs, clean_nomem_accs = [], [], [], []
        noisy_mem_nlls, noisy_mem_accs = [], []
        grad_sample: dict[str, float] = {}
        sat_info: dict[str, Any] = {}

        for sd in (0, 1, 2):
            model, grads = train_meta_ttt_model(
                memory_mode=mem_mode,
                attentional_bias=bias,
                seed=sd,
                steps=450,
                device=device,
            )
            if sd == 0:
                grad_sample = grads
                if mem_mode == "s2_slot":
                    sat_info = check_s2_slot_long_horizon_nonsaturation(model, device, n_steps=20)

            r_no = evaluate_cross_chunk_streaming(model, use_memory=False, seed=9000 + sd, device=device)
            r_mem = evaluate_cross_chunk_streaming(model, use_memory=True, inject_outlier_burst=False, seed=9000 + sd, device=device)
            r_noi = evaluate_cross_chunk_streaming(model, use_memory=True, inject_outlier_burst=True, seed=9000 + sd, device=device)

            clean_nomem_nlls.append(r_no["query_nll"])
            clean_nomem_accs.append(r_no["query_acc_pct"])
            clean_mem_nlls.append(r_mem["query_nll"])
            clean_mem_accs.append(r_mem["query_acc_pct"])
            noisy_mem_nlls.append(r_noi["query_nll"])
            noisy_mem_accs.append(r_noi["query_acc_pct"])

        delta_nll = round(statistics.mean(clean_mem_nlls) - statistics.mean(clean_nomem_nlls), 4)
        noisy_delta_nll = round(statistics.mean(noisy_mem_nlls) - statistics.mean(clean_nomem_nlls), 4)
        arm_res = {
            "grads_step0": {k: round(v, 5) for k, v in grad_sample.items()},
            "no_memory": {
                "nll_mean": round(statistics.mean(clean_nomem_nlls), 4),
                "acc_mean_pct": round(statistics.mean(clean_nomem_accs), 1),
            },
            "with_memory_clean": {
                "nll_mean": round(statistics.mean(clean_mem_nlls), 4),
                "nll_std": round(statistics.stdev(clean_mem_nlls), 4),
                "delta_nll": delta_nll,
                "acc_mean_pct": round(statistics.mean(clean_mem_accs), 1),
            },
            "with_memory_18x_noise_burst": {
                "nll_mean": round(statistics.mean(noisy_mem_nlls), 4),
                "delta_nll_vs_nomem": noisy_delta_nll,
                "acc_mean_pct": round(statistics.mean(noisy_mem_accs), 1),
            },
            "s2_slot_20step_check": sat_info,
        }
        report["arms"][name] = arm_res
        print(
            f"[{name:14s}] grads(k/v/g)={arm_res['grads_step0']['k_proj']:.4f}/{arm_res['grads_step0']['v_proj']:.4f}/{arm_res['grads_step0']['gate_proj']:.4f}\n"
            f"   No-Mem     : NLL={arm_res['no_memory']['nll_mean']:.4f} | Acc={arm_res['no_memory']['acc_mean_pct']:.1f}%\n"
            f"   Mem (Clean): NLL={arm_res['with_memory_clean']['nll_mean']:.4f} (dNLL={delta_nll:+.4f}) | Acc={arm_res['with_memory_clean']['acc_mean_pct']:.1f}%\n"
            f"   Mem (18x!) : NLL={arm_res['with_memory_18x_noise_burst']['nll_mean']:.4f} (dNLL={noisy_delta_nll:+.4f}) | Acc={arm_res['with_memory_18x_noise_burst']['acc_mean_pct']:.1f}%"
        )
        if sat_info:
            print(f"   s2_slot 20-step: final_occ={sat_info['final_occupancy']}, max_occ={sat_info['max_occupancy']}, clamped={sat_info['final_clamped_ratio']}")

    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {OUT_JSON} ({report['elapsed_s']}s)")


if __name__ == "__main__":
    main()
