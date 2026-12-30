"""新発明④ 実測ベンチマーク: Strata-OrthoSlot
(Strata 式 Hot-Expert 動的 VRAM キャッシュ × OOD 休眠エキスパート三重直交ゼロ忘却継続学習)

RTX 4070 (12GB VRAM) + CPU Pinned RAM 上で 64-Expert Top-2 Sparse MoE (d_model=512, d_ff=1024) を実動させ、
VRAM 上限をわずか 8 / 64 エキスパート（87.5% VRAM 削減）に制限した状態で 4 手法を完全同一条件比較する:

  1. Naive-Offload + AdamW      : キャッシュなし毎回 RAM→GPU 転送 + 全活性エキスパート AdamW
  2. LRU-Cache + AdamW          : 単純 LRU キャッシュ (8枠) + 全活性エキスパート AdamW
  3. Strata-HotPin + AdamW      : Hot-Core 4枠 VRAM ピン留め + 4枠動的キャッシュ + AdamW
  4. Strata-OrthoSlot (提案融合) : Hot-Core 4枠 VRAM ピン留め保護 + 4枠動的キャッシュ
                                  × ピン外休眠エキスパートのみ S²-AdaptiveOrthoSlot 焼き込み

計測項目（8 ラウンド Zero-Replay 継続学習 + OOD/専門混合推論ワークロード）:
  - VRAM 削減率（8 / 64 = 87.5% 削減、ハード上限厳守）
  - 推論キャッシュヒット率・H2D PCIe 転送量 (MB)・実測推論レイテンシ (ms) & 高速化倍率
  - 8 ラウンド後の全ドメイン保持 MSE・Round 1 忘却・OOD ドリフト RMS
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from mini_llm.frontier.expert_orthoslot import ExpertOrthoSlotManager, StrataOrthoSlotLayer

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "checkpoints" / "Strata-OrthoSlot-Fusion"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "strata_orthoslot_fusion_report.json"


def _copy_layer_weights(src: StrataOrthoSlotLayer, dst: StrataOrthoSlotLayer) -> None:
    with torch.no_grad():
        dst.gate.weight.copy_(src.gate.weight)
        for e in range(src.num_experts):
            wu = src._cpu_up[e].clone()
            wd = src._cpu_down[e].clone()
            if dst.compute_device.type == "cuda":
                wu = wu.pin_memory()
                wd = wd.pin_memory()
            dst._cpu_up[e] = wu
            dst._cpu_down[e] = wd


def _train_selected_experts_on_gpu(
    layer: StrataOrthoSlotLayer,
    xr: torch.Tensor,
    yr: torch.Tensor,
    chosen: list[int],
    frozen_masks: dict[int, torch.Tensor] | None,
    *,
    steps: int = 25,
    lr: float = 8e-3,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """選定された少数エキスパートのみを GPU 上で高速学習し、生差分と活性を返す."""
    dev = layer.compute_device
    dt = layer.compute_dtype
    x_dev = xr.to(device=dev, dtype=dt)
    y_dev = yr.to(device=dev, dtype=dt)

    with torch.no_grad():
        top_w, top_idx, _ = layer.routing_probs(x_dev)
        # 非選択エキスパートの固定出力を事前合算
        chosen_set = set(chosen)
        fixed_out = torch.zeros_like(x_dev)
        for e in torch.unique(top_idx).tolist():
            if int(e) in chosen_set:
                continue
            mask = (top_idx == e)
            tok_ids, k_pos = torch.where(mask)
            wu, wd = layer._fetch_expert(int(e))
            h = F.silu(F.linear(x_dev[tok_ids], wu))
            fixed_out.index_add_(0, tok_ids, F.linear(h, wd) * top_w[tok_ids, k_pos].unsqueeze(-1).to(dt))

    # 選択エキスパートの up 活性（固定）と down パラメータ（学習対象）を準備
    h_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    params: dict[int, torch.nn.Parameter] = {}
    start_w: dict[int, torch.Tensor] = {}
    dev_masks: dict[int, torch.Tensor] = {}
    for e in chosen:
        mask = (top_idx == e)
        tok_ids, k_pos = torch.where(mask)
        if tok_ids.numel() == 0:
            continue
        wu = layer._cpu_up[e].to(device=dev, dtype=dt)
        wd0 = layer._cpu_down[e].to(device=dev, dtype=torch.float32)
        with torch.no_grad():
            h = F.silu(F.linear(x_dev[tok_ids], wu)).float()
            w_scale = top_w[tok_ids, k_pos].unsqueeze(-1).float()
        h_cache[e] = (tok_ids, h, w_scale)
        p = torch.nn.Parameter(wd0.clone())
        params[e] = p
        start_w[e] = wd0.clone()
        if frozen_masks is not None:
            dev_masks[e] = frozen_masks[e].to(device=dev)

    if not params:
        return {}, {}

    opt = torch.optim.AdamW(list(params.values()), lr=lr, weight_decay=0.0)
    fixed_f = fixed_out.float()
    y_f = y_dev.float()

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = fixed_f.clone()
        for e, p in params.items():
            tok_ids, h, w_scale = h_cache[e]
            contrib = F.linear(h, p) * w_scale
            pred = pred.index_add(0, tok_ids, contrib)
        loss = F.mse_loss(pred, y_f)
        loss.backward()
        if frozen_masks is not None:
            with torch.no_grad():
                for e, p in params.items():
                    if p.grad is not None:
                        p.grad.masked_fill_(dev_masks[e], 0.0)
        opt.step()

    raw_deltas: dict[int, torch.Tensor] = {}
    exp_acts: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for e, p in params.items():
            raw_deltas[e] = (p.detach() - start_w[e]).cpu().float()
            exp_acts[e] = h_cache[e][1].cpu().float()
    return raw_deltas, exp_acts


def run_benchmark() -> dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    torch.manual_seed(42)
    d_model, d_ff, n_exp, top_k = 512, 1024, 64, 2
    vram_cap, pin_hot = 8, 4
    n_rounds = 8

    base = StrataOrthoSlotLayer(
        d_model=d_model,
        d_ff=d_ff,
        num_experts=n_exp,
        top_k=top_k,
        vram_capacity=vram_cap,
        pin_hot_count=pin_hot,
        cache_policy="strata_pin_lru",
        compute_device=device,
        dtype=dtype,
    )
    # 現実的な Zipf 分布ルーター: 一般知識 OOD は Hot-Core (0..3) へ高確率集中（実 LLM MoE の典型分布）
    with torch.no_grad():
        base.gate.weight[:4] *= 3.8

    g = torch.Generator().manual_seed(777)
    ood_center = F.normalize(torch.randn(1, d_model, generator=g), dim=-1)
    x_ood = (ood_center * 1.4 + torch.randn(128, d_model, generator=g) * 0.40).to(device=device, dtype=dtype)
    with torch.no_grad():
        y_ood_base = base(x_ood).float().clone()
        _, _, ood_load = base.routing_probs(x_ood)

    # 8 連続専門ドメイン（各ドメインは休眠エキスパート群＋一部の共通成分を活性化）
    rounds_data: list[tuple[torch.Tensor, torch.Tensor]] = []
    for r in range(n_rounds):
        e_target = 6 + (r * 6) % (n_exp - 6)
        w_dir = base.gate.weight[e_target].detach().cpu().float()
        dir_r = F.normalize(w_dir + torch.randn(d_model, generator=g) * 0.30, dim=-1)
        xr = (dir_r.unsqueeze(0) * 1.6 + torch.randn(48, d_model, generator=g) * 0.40).to(device=device, dtype=dtype)
        with torch.no_grad():
            yr_base = base(xr).float()
        shift = (torch.randn(1, d_model, generator=g) * 0.35 + torch.randn(48, d_model, generator=g) * 0.12).to(device)
        rounds_data.append((xr, (yr_base + shift).to(dtype=dtype)))

    # 実推論ワークロード（自己回帰デコード 1 token/step × 160 steps）:
    # 普段の一般会話トークン（OOD 75%）の間に、突発的な専門ドメイン検索バースト（16 tokens 一括 × 10 回）が割り込む
    # リアルな混合ストリーム（単純 LRU はバーストで Hot-Core を追い出してスラッシングを起こす）
    stream_batches: list[torch.Tensor] = []
    for step in range(160):
        if step % 16 == 15:
            # 突発専門プリフィルバースト（16 トークンで多数エキスパートを一気に呼ぶ）
            r_id = (step // 16) % n_rounds
            stream_batches.append(rounds_data[r_id][0][:16])
        else:
            # 通常の自己回帰 1 トークン生成（Hot-Core 中心）
            idx_t = step % x_ood.shape[0]
            stream_batches.append(x_ood[idx_t : idx_t + 1])

    arms = [
        ("Naive-Offload-AdamW", "naive_none", False),
        ("LRU-Cache-AdamW", "lru", False),
        ("Strata-HotPin-AdamW", "strata_pin_lru", False),
        ("Strata-OrthoSlot", "strata_pin_lru", True),
    ]

    summary: dict[str, dict[str, Any]] = {}
    print("=" * 84)
    print(f"STRATA-ORTHOSLOT BENCHMARK on {device} ({dtype}) | 64 Experts, VRAM Cap={vram_cap} (87.5% saved)")
    print("=" * 84)

    for arm_name, policy, use_orthoslot in arms:
        layer = StrataOrthoSlotLayer(
            d_model=d_model,
            d_ff=d_ff,
            num_experts=n_exp,
            top_k=top_k,
            vram_capacity=vram_cap,
            pin_hot_count=pin_hot,
            cache_policy=policy,
            compute_device=device,
            dtype=dtype,
        )
        _copy_layer_weights(base, layer)
        pinned = layer.configure_hot_pins_from_ood(ood_load)

        mgr = ExpertOrthoSlotManager(
            num_experts=n_exp,
            expert_down_shape=(d_model, d_ff),
            experts_per_round=4,
            keep_frac=0.25,
            iso_gain=0.90,
            drop_top_svd=1,
            adaptive_spectral_gate=True,
        )
        # OOD アンカー基底を取得
        with torch.no_grad():
            _, ood_idx, _ = layer.routing_probs(x_ood)
            for e in range(n_exp):
                m = (ood_idx == e).any(dim=-1)
                if m.any():
                    wu = layer._cpu_up[e].to(device=device, dtype=dtype)
                    h_e = F.silu(F.linear(x_ood[m], wu)).float()
                    mgr.ood_anchor_bases[e] = (
                        torch.linalg.svd(h_e, full_matrices=False)[2][: min(16, h_e.shape[0])].T.cpu()
                    )

        r1_mse_after_r1 = 0.0
        for r_idx, (xr, yr) in enumerate(rounds_data):
            with torch.no_grad():
                _, top_idx_r, task_load = layer.routing_probs(xr)

            if use_orthoslot:
                alloc = layer.select_cold_experts_for_l3(mgr, task_load, ood_load, label=f"R{r_idx+1}")
                chosen = alloc.selected_experts
            else:
                # 活性上位 12 エキスパートを更新（Hot-Core も容赦なく上書きされる従来方式）
                chosen = [int(e) for e in torch.topk(task_load, k=12).indices.tolist()]

            raw_d, exp_acts = _train_selected_experts_on_gpu(
                layer,
                xr,
                yr,
                chosen,
                frozen_masks=(mgr.frozen_masks if use_orthoslot else None),
            )
            if use_orthoslot and raw_d:
                step_d, _ = mgr.commit_expert_deltas(raw_d, expert_activations=exp_acts)
            else:
                step_d = raw_d

            for e, d_mat in step_d.items():
                w_cur = layer.get_expert_down_cpu(e).float()
                layer.set_expert_down_cpu(e, w_cur + d_mat)

            if r_idx == 0:
                with torch.no_grad():
                    r1_mse_after_r1 = float(F.mse_loss(layer(xr).float(), yr.float()).item())

        # 継続学習評価（8ドメイン保持 + R1忘却 + OODドリフト）
        with torch.no_grad():
            mses = [float(F.mse_loss(layer(xr).float(), yr.float()).item()) for xr, yr in rounds_data]
            ood_drift = float((layer(x_ood).float() - y_ood_base).pow(2).mean().sqrt().item())

        # 混合推論ワークロードでのキャッシュヒット率・H2D 転送量・実測レイテンシ測定（3回中央値）
        with torch.no_grad():
            for _ in range(3):
                _ = layer(x_ood[:4])
        lat_trials: list[float] = []
        for _ in range(3):
            layer.configure_hot_pins_from_ood(ood_load)
            layer.reset_cache_stats()
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts0 = time.perf_counter()
            with torch.no_grad():
                for xb in stream_batches:
                    _ = layer(xb)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_trials.append((time.perf_counter() - ts0) * 1000.0)
        infer_ms = sorted(lat_trials)[1]

        st = layer.stats
        h2d_mb = st.bytes_transferred_h2d / (1024**2)
        assert layer.vram_expert_count() <= vram_cap

        rec = {
            "policy": policy,
            "vram_cap": vram_cap,
            "num_experts": n_exp,
            "vram_savings_pct": round(layer.vram_savings_ratio() * 100.0, 1),
            "pinned_hot_experts": pinned,
            "cache_hit_rate_pct": round(st.hit_rate * 100.0, 2),
            "vram_hits": st.vram_hits,
            "ram_misses": st.ram_misses,
            "pinned_evictions_prevented": st.pinned_evictions_prevented,
            "h2d_transfer_mb": round(h2d_mb, 2),
            "stream_infer_ms": round(infer_ms, 2),
            "final_mean_mse": round(sum(mses) / len(mses), 5),
            "r1_mse_after_r1": round(r1_mse_after_r1, 5),
            "r1_mse_final": round(mses[0], 5),
            "r1_forgetting": round(mses[0] - r1_mse_after_r1, 5),
            "ood_drift_rms": round(ood_drift, 5),
        }
        summary[arm_name] = rec
        print(
            f"  {arm_name:22s} | Hit={rec['cache_hit_rate_pct']:5.1f}% | H2D={rec['h2d_transfer_mb']:6.1f}MB | "
            f"Lat={rec['stream_infer_ms']:6.1f}ms | R1_fgt={rec['r1_forgetting']:+.5f} | OOD_drift={rec['ood_drift_rms']:.5f}"
        )

    # ---- Scale-Up PCIe Transfer Benchmark (実 MoE 級 1 Expert = 16 MB, 64 Experts = 1.0 GB/layer, VRAM Cap = 8 = 128 MB) ----
    scale_bench: dict[str, dict[str, float]] = {}
    if device.type == "cuda":
        d_s, ff_s = 1024, 4096  # 1 expert (up+down fp16) = 16 MB, 64 experts = 1024 MB!
        base_s = StrataOrthoSlotLayer(
            d_model=d_s, d_ff=ff_s, num_experts=64, top_k=2,
            vram_capacity=8, pin_hot_count=4, cache_policy="strata_pin_lru",
            compute_device=device, dtype=torch.float16,
        )
        with torch.no_grad():
            base_s.gate.weight[:4] *= 3.8
        gs = torch.Generator().manual_seed(999)
        xc_s = F.normalize(torch.randn(1, d_s, generator=gs), dim=-1)
        x_ood_s = (xc_s * 1.4 + torch.randn(128, d_s, generator=gs) * 0.40).to(device=device, dtype=torch.float16)
        _, _, ood_load_s = base_s.routing_probs(x_ood_s)
        burst_s = [torch.randn(16, d_s, generator=gs).to(device=device, dtype=torch.float16) for _ in range(8)]
        stream_s = [burst_s[(i // 16) % 8] if i % 16 == 15 else x_ood_s[i % 128 : (i % 128) + 1] for i in range(160)]

        print("-" * 84)
        print("REAL-SCALE PCIe STREAMING (64 Experts x 16MB = 1.0GB/layer, VRAM Cap = 8 = 128MB):")
        for pol_name, pol in [("Naive-Offload", "naive_none"), ("LRU-Cache", "lru"), ("Strata-HotPin", "strata_pin_lru")]:
            base_s.cache_policy = pol
            base_s.configure_hot_pins_from_ood(ood_load_s)
            with torch.no_grad():
                for _ in range(2):
                    _ = base_s(x_ood_s[:2])
            trials = []
            for _ in range(3):
                base_s.configure_hot_pins_from_ood(ood_load_s)
                base_s.reset_cache_stats()
                torch.cuda.synchronize()
                t_s0 = time.perf_counter()
                with torch.no_grad():
                    for xb in stream_s:
                        _ = base_s(xb)
                torch.cuda.synchronize()
                trials.append((time.perf_counter() - t_s0) * 1000.0)
            med_ms = round(sorted(trials)[1], 2)
            mb = round(base_s.stats.bytes_transferred_h2d / (1024**2), 1)
            hit = round(base_s.stats.hit_rate * 100.0, 2)
            scale_bench[pol_name] = {"hit_rate_pct": hit, "h2d_mb": mb, "infer_ms": med_ms}
            print(f"  {pol_name:18s} | Hit={hit:5.1f}% | H2D={mb:7.1f}MB | Lat={med_ms:6.1f}ms")
        del base_s
        torch.cuda.empty_cache()

    naive_ms = summary["Naive-Offload-AdamW"]["stream_infer_ms"]
    naive_mb = summary["Naive-Offload-AdamW"]["h2d_transfer_mb"]
    prop = summary["Strata-OrthoSlot"]
    speedup = round(naive_ms / max(0.01, prop["stream_infer_ms"]), 2)
    h2d_cut = round(naive_mb / max(0.01, prop["h2d_transfer_mb"]), 2)
    drift_cut = round(summary["Strata-HotPin-AdamW"]["ood_drift_rms"] / max(1e-7, prop["ood_drift_rms"]), 2)
    fgt_cut = round(summary["Strata-HotPin-AdamW"]["r1_forgetting"] / max(1e-7, prop["r1_forgetting"]), 2)
    real_speedup = (
        round(scale_bench["Naive-Offload"]["infer_ms"] / max(0.01, scale_bench["Strata-HotPin"]["infer_ms"]), 2)
        if scale_bench
        else speedup
    )

    report = {
        "device": str(device),
        "dtype": str(dtype),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "highlights": {
            "vram_savings_pct": prop["vram_savings_pct"],
            "speedup_vs_naive_small": speedup,
            "speedup_vs_naive_real_1gb_layer": real_speedup,
            "h2d_transfer_reduction_x": h2d_cut,
            "r1_forgetting_reduction_vs_adamw_x": fgt_cut,
            "ood_drift_reduction_vs_adamw_x": drift_cut,
        },
        "summary": summary,
        "real_scale_1gb_layer": scale_bench,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("-" * 84)
    print(
        f"HIGHLIGHTS: VRAM -{prop['vram_savings_pct']}% | Real-1GB Speed {real_speedup}x vs Naive | "
        f"PCIe H2D {h2d_cut}x cut | R1 Forget {fgt_cut}x↓ | OOD Drift {drift_cut}x↓"
    )
    print(f"Saved report -> {OUT_JSON}")
    return report


if __name__ == "__main__":
    run_benchmark()
