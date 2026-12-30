"""Original Architecture Benchmark: Standard Dense Titans vs S^2-Titans NeuralMemory.

Tests whether transferring our Spectral-Coordinate Paradox & $S^2$-Ternary discovery directly
into our from-scratch MiniLLM's Test-Time Neural Memory layer (`NeuralMemory`) reduces
cross-chunk catastrophic interference and OOD drift under EXACT ISO-NORM updates!

Two benchmarks:
  Part A — Multi-Chunk Associative Continual Memory (6 sequential chunks with realistic
           low-rank common-mode drift + distinct sparse associations, 5 random seeds):
           Measures (1) Mean retention MSE across ALL seen chunks, (2) Chunk-1 retention
           after 6 chunks, (3) OOD query output drift ||M_t(q_ood) - M_0(q_ood)||_RMS.
  Part B — End-to-End MiniLLM (`checkpoints/mini_recurrent_titans/latest.pt` or fresh MiniLLM)
           test-time chunk memorization & OOD perplexity preservation across all 4 memory modes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from mini_llm.model import MiniLLM, ModelConfig
from mini_llm.neural_memory import NeuralMemory
from mini_llm.tokenizer import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "checkpoints" / "S2-Titans-Bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "s2_titans_report.json"


def run_associative_benchmark(
    *,
    d_model: int = 256,
    d_mem: int = 128,
    n_chunks: int = 6,
    chunk_len: int = 24,
    steps_per_chunk: int = 2,
    base_lr: float = 6.0,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    device: str = "cpu",
) -> dict[str, Any]:
    modes = [
        ("Dense-Titans", dict(memory_mode="dense", s2_keep_frac=1.0, s2_drop_svd=0)),
        ("S2-Sparse-20%", dict(memory_mode="s2_sparse", s2_keep_frac=0.20, s2_drop_svd=1)),
        ("S2-Ternary-20%", dict(memory_mode="s2_ternary", s2_keep_frac=0.20, s2_drop_svd=1)),
        ("S2-Slot-12%", dict(memory_mode="s2_slot", s2_keep_frac=0.12, s2_drop_svd=1)),
    ]

    agg: dict[str, list[dict[str, float]]] = {name: [] for name, _ in modes}

    for seed in seeds:
        g = torch.Generator().manual_seed(1000 + seed)
        # Build realistic chunks: each chunk has a strong low-rank "context/format" component
        # (like real LLM hidden states) PLUS distinct token-level content.
        shared_dir = F.normalize(torch.randn(1, 1, d_model, generator=g), dim=-1)
        chunks = []
        for _ in range(n_chunks):
            dom_dir = F.normalize(torch.randn(1, 1, d_model, generator=g), dim=-1)
            tok_sig = torch.randn(1, chunk_len, d_model, generator=g) * 0.65
            # Realistic anisotropic hidden-state distribution: common-mode + domain-mode + token content
            x_c = (0.7 * shared_dir + 0.5 * dom_dir + tok_sig).to(device)
            chunks.append(x_c)
        # Held-out OOD queries drawn from the same anisotropic manifold
        ood_x = (0.7 * shared_dir + torch.randn(1, 64, d_model, generator=g) * 0.75).to(device)

        # Shared identical initial module parameters across all 4 modes!
        torch.manual_seed(2000 + seed)
        template = NeuralMemory(d_model=d_model, d_mem=d_mem, base_lr=base_lr).to(device).eval()

        with torch.no_grad():
            # Precompute base OOD memory output and target (k, v) per chunk using template projections
            k_chunks = [F.normalize(template.k_proj(c).float(), dim=-1) for c in chunks]
            v_chunks = [template.v_proj(c).float() for c in chunks]
            q_ood = F.normalize(template.q_proj(ood_x).float(), dim=-1)
            base_state = template.create_state(1, torch.device(device), torch.float32)
            base_ood_out, _, _ = template._memory_forward(q_ood, base_state.w1, base_state.w2)
            init_c1_pred, _, _ = template._memory_forward(k_chunks[0], base_state.w1, base_state.w2)
            init_c1_mse = float(F.mse_loss(init_c1_pred, v_chunks[0]).item())

        for mode_name, kwargs in modes:
            mod = NeuralMemory(d_model=d_model, d_mem=d_mem, base_lr=base_lr, **kwargs).to(device).eval()
            mod.load_state_dict(template.state_dict())
            state = mod.create_state(1, torch.device(device), torch.float32)

            c1_after_c1 = 0.0
            with torch.no_grad():
                for c_idx, x_c in enumerate(chunks):
                    for _ in range(steps_per_chunk):
                        mod.memorize(x_c, state)
                    if c_idx == 0:
                        p1, _, _ = mod._memory_forward(k_chunks[0], state.w1, state.w2)
                        c1_after_c1 = float(F.mse_loss(p1, v_chunks[0]).item())

                # Evaluate at final state (after all 6 sequential chunks, zero replay!)
                chunk_mses = []
                for kc, vc in zip(k_chunks, v_chunks):
                    pred, _, _ = mod._memory_forward(kc, state.w1, state.w2)
                    chunk_mses.append(float(F.mse_loss(pred, vc).item()))

                ood_out, _, _ = mod._memory_forward(q_ood, state.w1, state.w2)
                ood_drift_rms = float((ood_out - base_ood_out).pow(2).mean().sqrt().item())

                # Weight delta stats
                dw2 = (state.w2[0] - base_state.w2[0])
                _, S, _ = torch.linalg.svd(dw2, full_matrices=False)
                r1_energy = float((S[0] ** 2 / dw2.pow(2).sum().clamp(min=1e-12)).item())
                sparsity = float((dw2 == 0).float().mean().item())

            agg[mode_name].append(
                {
                    "init_c1_mse": init_c1_mse,
                    "c1_after_c1_mse": c1_after_c1,
                    "c1_final_mse": chunk_mses[0],
                    "c1_forgetting_delta": chunk_mses[0] - c1_after_c1,
                    "all_chunks_mean_mse": sum(chunk_mses) / len(chunk_mses),
                    "latest_chunk_mse": chunk_mses[-1],
                    "ood_drift_rms": ood_drift_rms,
                    "dw2_rank1_energy": r1_energy,
                    "dw2_zero_frac": sparsity,
                }
            )

    summary = {}
    for mode_name, rows in agg.items():
        keys = rows[0].keys()
        summary[mode_name] = {k: round(sum(r[k] for r in rows) / len(rows), 5) for k in keys}
    return {"config": {"d_model": d_model, "d_mem": d_mem, "n_chunks": n_chunks, "seeds": list(seeds)}, "summary": summary}


def run_minillm_end2end_check(device: str = "cpu") -> dict[str, Any]:
    """Load our trained MiniLLM (Recurrent Depth + Titans) and compare Dense vs S2-Titans on real text."""
    ckpt_path = ROOT / "checkpoints" / "mini_recurrent_titans" / "latest.pt"
    tok_path = ROOT / "checkpoints" / "mini_recurrent_titans" / "tokenizer.json"
    if not ckpt_path.exists() or not tok_path.exists():
        return {"skipped": "mini_recurrent_titans checkpoint not found"}

    tok = ByteBPETokenizer.load(tok_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    base_cfg_dict = dict(ckpt["model_config"])

    # Collect 4 distinct source-code chunks + 2 held-out OOD text chunks
    texts = [
        (ROOT / "src" / "mini_llm" / "kv_cache.py").read_text(encoding="utf-8", errors="replace")[:1400],
        (ROOT / "src" / "mini_llm" / "retrieval.py").read_text(encoding="utf-8", errors="replace")[:1400],
        (ROOT / "src" / "mini_llm" / "hyper_lora.py").read_text(encoding="utf-8", errors="replace")[:1400],
        (ROOT / "src" / "mini_llm" / "weight_space.py").read_text(encoding="utf-8", errors="replace")[:1400],
    ]
    ood_text = (ROOT / "README.md").read_text(encoding="utf-8", errors="replace")[:1400]

    seq_len = min(192, int(base_cfg_dict.get("context_length", 256)))

    def encode_chunk(t: str) -> torch.Tensor:
        ids = tok.encode(t)[:seq_len]
        return torch.tensor([ids], dtype=torch.long, device=device)

    chunk_tensors = [encode_chunk(t) for t in texts]
    ood_tensor = encode_chunk(ood_text)

    out = {}
    for mode_name, kwargs in [
        ("Dense-Titans", dict(memory_mode="dense", s2_keep_frac=1.0, s2_drop_svd=0)),
        ("S2-Ternary-20%", dict(memory_mode="s2_ternary", s2_keep_frac=0.20, s2_drop_svd=1)),
        ("S2-Slot-15%", dict(memory_mode="s2_slot", s2_keep_frac=0.15, s2_drop_svd=1)),
    ]:
        cfg_d = {**base_cfg_dict, **kwargs}
        cfg = ModelConfig.from_dict(cfg_d)
        model = MiniLLM(cfg).to(device).eval()
        model.load_state_dict(ckpt["model_state_dict"], strict=True)

        with torch.no_grad():
            # Base OOD log-probs (before any test-time memorization)
            st0 = model.create_memory_state(1, torch.device(device))
            base_ood_logits, _ = model(ood_tensor[:, :-1], memory_state=st0, update_memory=False)
            base_ood_logp = F.log_softmax(base_ood_logits.float(), dim=-1)
            base_ood_p = base_ood_logp.exp()

            # Memorize 4 distinct code chunks sequentially (2 passes each)
            st = model.create_memory_state(1, torch.device(device))
            for c_t in chunk_tensors:
                for _ in range(2):
                    model(c_t[:, :-1], memory_state=st, update_memory=True)

            # Measure OOD KL after memorizing 4 chunks
            ed_ood_logits, _ = model(ood_tensor[:, :-1], memory_state=st, update_memory=False)
            ed_ood_logp = F.log_softmax(ed_ood_logits.float(), dim=-1)
            ood_kl = float((base_ood_p * (base_ood_logp - ed_ood_logp)).sum(dim=-1).mean().item())

            # Measure average internal associative memory loss on all 4 chunks
            mem_losses = []
            for blk, layer_st in zip(model.blocks, st.layers):
                if blk.neural_memory is None or layer_st is None:
                    continue
                mem_losses.append(layer_st.last_loss)

            # Measure chunk-0 NLL after memorizing chunks 0..3
            _, c0_loss = model(chunk_tensors[0][:, :-1], chunk_tensors[0][:, 1:], memory_state=st, update_memory=False)
            _, ood_loss = model(ood_tensor[:, :-1], ood_tensor[:, 1:], memory_state=st, update_memory=False)

        out[mode_name] = {
            "ood_kl_nats": round(ood_kl, 6),
            "ood_nll": round(float(ood_loss.item()), 4),
            "chunk0_nll": round(float(c0_loss.item()), 4),
            "mean_layer_mem_loss": round(sum(mem_losses) / max(1, len(mem_losses)), 5),
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 72)
    print("S^2-TITANS NEURAL MEMORY BENCHMARK (CPU — ZERO GPU CONFLICT)")
    print("=" * 72)
    part_a = run_associative_benchmark(device="cpu")
    print("\n--- PART A: Multi-Chunk Associative Continual Memory (6 chunks x 5 seeds, Iso-Norm) ---")
    for name, s in part_a["summary"].items():
        print(
            f"  {name:16s} | AllChunksMSE={s['all_chunks_mean_mse']:.5f} | "
            f"C1_forget={s['c1_forgetting_delta']:+.5f} | "
            f"OOD_drift={s['ood_drift_rms']:.5f} | r1E={s['dw2_rank1_energy']:.4f}"
        )

    part_b = run_minillm_end2end_check(device="cpu")
    print("\n--- PART B: End-to-End Trained MiniLLM (Recurrent Depth + Titans) ---")
    for name, s in part_b.items():
        if isinstance(s, dict):
            print(f"  {name:16s} | OOD_KL={s['ood_kl_nats']:.6f} | OOD_NLL={s['ood_nll']:.4f} | C0_NLL={s['chunk0_nll']:.4f}")
        else:
            print(f"  {name}: {s}")

    report = {"elapsed_s": round(time.perf_counter() - t0, 2), "part_a": part_a, "part_b": part_b}
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved report to {OUT_JSON} ({report['elapsed_s']}s)")


if __name__ == "__main__":
    main()
