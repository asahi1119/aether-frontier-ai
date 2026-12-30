"""Experiment 3: True Meta-Trained S^2-Titans MiniLLM (From-Scratch Original Architecture Showdown).

Trains TWO identical-parameter from-scratch MiniLLMs (Recurrent-Depth + Titans NeuralMemory)
on the exact same corpus, tokenizer, and seed:
  1. Legacy-MiniLLM  : meta_train_chunks=1, memory_mode="dense" (old behavior where k/v/gate get 0 grad)
  2. Meta-S2-MiniLLM : meta_train_chunks=4, memory_mode="s2_ternary" (NEW differentiable chunk-causal
                       Meta-TTT pretraining + S^2-Ternary test-time fast weights!)

Evaluates:
  - Validation NLL / PPL (standard language modeling quality)
  - Memory circuit liveness (whether k_proj / v_proj / gate_proj actually learned from initial weights)
  - True Test-Time Adaptation gain: NLL drop on UNSEEN held-out text after memorizing its prefix/pass-1
  - Multi-chunk sequential test-time memorization: Chunk-0 retention vs OOD KL drift
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from mini_llm.model import MiniLLM, ModelConfig
from mini_llm.surgery.train_mini_recurrent_titans import collect_training_texts, evaluate_ppl
from mini_llm.tokenizer import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "checkpoints" / "mini_meta_s2_titans"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "meta_s2_report.json"


def train_one(
    name: str,
    cfg: ModelConfig,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    *,
    steps: int = 400,
    batch_size: int = 16,
    lr: float = 1.2e-3,
    device: torch.device,
) -> tuple[MiniLLM, dict[str, Any]]:
    torch.manual_seed(42)
    rng = torch.Generator().manual_seed(42)
    model = MiniLLM(cfg).to(device)
    init_k = model.blocks[0].neural_memory.k_proj.weight.detach().cpu().clone()
    init_v = model.blocks[0].neural_memory.v_proj.weight.detach().cpu().clone()
    init_g = model.blocks[0].neural_memory.gate_proj.weight.detach().cpu().clone()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.03)
    max_start = train_ids.numel() - cfg.context_length - 1
    t0 = time.perf_counter()
    model.train()

    for step in range(1, steps + 1):
        if step <= 25:
            lr_now = lr * (step / 25.0)
        else:
            prog = (step - 25) / max(1, steps - 25)
            lr_now = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = lr_now

        idx = torch.randint(0, max_start, (batch_size,), generator=rng)
        x = torch.stack([train_ids[i : i + cfg.context_length] for i in idx]).to(device)
        y = torch.stack([train_ids[i + 1 : i + cfg.context_length + 1] for i in idx]).to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _ = model(x, recurrent_steps=cfg.recurrent_steps)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (1, steps // 2, steps):
            vnll, vppl = evaluate_ppl(model, val_ids, cfg.context_length, device, k_steps=cfg.recurrent_steps)
            model.train()
            print(
                f"  [{name:15s}] step {step:3d}/{steps} | train={loss.item():.4f} | "
                f"val_NLL={vnll:.4f} (PPL={vppl:.2f}) | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    dt = round(time.perf_counter() - t0, 2)
    model.eval()
    final_nll, final_ppl = evaluate_ppl(model, val_ids, cfg.context_length, device, k_steps=cfg.recurrent_steps)

    # Measure how much the memory write projections actually moved during pretraining!
    nm0 = model.blocks[0].neural_memory
    k_move = float((nm0.k_proj.weight.detach().cpu() - init_k).norm().item())
    v_move = float((nm0.v_proj.weight.detach().cpu() - init_v).norm().item())
    g_move = float((nm0.gate_proj.weight.detach().cpu() - init_g).norm().item())
    mean_mix = sum(abs(float(b.neural_memory.mix_scale.item())) for b in model.blocks if b.neural_memory) / len(model.blocks)

    return model, {
        "name": name,
        "train_s": dt,
        "val_nll": final_nll,
        "val_ppl": final_ppl,
        "k_proj_delta_norm": round(k_move, 4),
        "v_proj_delta_norm": round(v_move, 4),
        "gate_proj_delta_norm": round(g_move, 4),
        "mean_abs_mix_scale": round(mean_mix, 4),
    }


@torch.no_grad()
def eval_test_time_memory(
    model: MiniLLM,
    tok: ByteBPETokenizer,
    device: torch.device,
    *,
    unseen_chunks: list[str],
    ood_text: str,
) -> dict[str, Any]:
    """Evaluate real test-time adaptation gain + multi-chunk retention + OOD KL drift."""
    seq_len = min(192, model.config.context_length)

    def enc(t: str) -> torch.Tensor:
        ids = tok.encode(t)[:seq_len]
        return torch.tensor([ids], dtype=torch.long, device=device)

    c_tensors = [enc(t) for t in unseen_chunks]
    ood_t = enc(ood_text)

    # 1. Baseline (zero test-time memory updates)
    st0 = model.create_memory_state(1, device)
    base_ood_lg, base_ood_loss = model(ood_t[:, :-1], ood_t[:, 1:], memory_state=st0, update_memory=False)
    base_ood_logp = F.log_softmax(base_ood_lg.float(), dim=-1)
    base_ood_p = base_ood_logp.exp()

    _, c0_before = model(c_tensors[0][:, :-1], c_tensors[0][:, 1:], memory_state=st0, update_memory=False)

    # 2. Online memorization of Chunk 0 (2 passes), check immediate test-time adaptation on Chunk 0
    st = model.create_memory_state(1, device)
    for _ in range(2):
        model(c_tensors[0][:, :-1], memory_state=st, update_memory=True)
    _, c0_after_c0 = model(c_tensors[0][:, :-1], c_tensors[0][:, 1:], memory_state=st, update_memory=False)

    # 3. Continue memorizing Chunks 1..3 (zero replay of Chunk 0!)
    for ct in c_tensors[1:]:
        for _ in range(2):
            model(ct[:, :-1], memory_state=st, update_memory=True)

    _, c0_after_all = model(c_tensors[0][:, :-1], c_tensors[0][:, 1:], memory_state=st, update_memory=False)
    ed_ood_lg, ed_ood_loss = model(ood_t[:, :-1], ood_t[:, 1:], memory_state=st, update_memory=False)
    ed_ood_logp = F.log_softmax(ed_ood_lg.float(), dim=-1)
    ood_kl = float((base_ood_p * (base_ood_logp - ed_ood_logp)).sum(dim=-1).mean().item())

    return {
        "c0_nll_before": round(float(c0_before.item()), 5),
        "c0_nll_after_c0": round(float(c0_after_c0.item()), 5),
        "c0_nll_after_all4": round(float(c0_after_all.item()), 5),
        "c0_ttt_gain": round(float(c0_before.item() - c0_after_c0.item()), 5),
        "c0_retained_gain": round(float(c0_before.item() - c0_after_all.item()), 5),
        "ood_nll_before": round(float(base_ood_loss.item()), 5),
        "ood_nll_after_all4": round(float(ed_ood_loss.item()), 5),
        "ood_kl_nats": round(ood_kl, 6),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print(f"EXPERIMENT 3: LEGACY MiniLLM vs META-TTT S^2-TITANS MiniLLM ({device})")
    print("=" * 72)

    train_txt, val_txt = collect_training_texts()
    tok = ByteBPETokenizer()
    tok.train(train_txt, vocab_size=2048, verbose=False)
    tok.save(OUT_DIR / "tokenizer.json")
    train_ids = torch.tensor(tok.encode(train_txt), dtype=torch.long)
    val_ids = torch.tensor(tok.encode(val_txt), dtype=torch.long)

    # Strictly UNSEEN texts (docs/ and README.md are NOT in collect_training_texts()!)
    paper_txt = (ROOT / "docs" / "paper_spectral_coordinate_paradox.md").read_text(encoding="utf-8", errors="replace")
    unseen_chunks = [
        paper_txt[0:1200],
        paper_txt[1200:2400],
        paper_txt[2400:3600],
        paper_txt[3600:4800],
    ]
    ood_text = (ROOT / "README.md").read_text(encoding="utf-8", errors="replace")[:1500]

    common = dict(
        vocab_size=tok.vocab_size,
        context_length=256,
        d_model=256,
        n_heads=8,
        n_layers=6,
        d_ff=768,
        dropout=0.05,
        use_neural_memory=True,
        recurrent_steps=2,
    )

    cfg_legacy = ModelConfig(**common, memory_mode="dense", meta_train_chunks=1)
    cfg_meta_dense = ModelConfig(**common, memory_mode="dense", meta_train_chunks=4)
    cfg_meta_s2 = ModelConfig(**common, memory_mode="s2_ternary", s2_keep_frac=0.20, s2_drop_svd=1, meta_train_chunks=4)

    m_leg, s_leg = train_one("Legacy-Dense", cfg_legacy, train_ids, val_ids, steps=400, device=device)
    m_md, s_md = train_one("MetaTTT-Dense", cfg_meta_dense, train_ids, val_ids, steps=400, device=device)
    m_ms2, s_ms2 = train_one("MetaTTT-S2Tern", cfg_meta_s2, train_ids, val_ids, steps=400, device=device)

    e_leg = eval_test_time_memory(m_leg, tok, device, unseen_chunks=unseen_chunks, ood_text=ood_text)
    e_md = eval_test_time_memory(m_md, tok, device, unseen_chunks=unseen_chunks, ood_text=ood_text)
    e_ms2 = eval_test_time_memory(m_ms2, tok, device, unseen_chunks=unseen_chunks, ood_text=ood_text)

    # Also test inference-time S2-Slot mode on the MetaTTT-S2Tern trained brain!
    for blk in m_ms2.blocks:
        if blk.neural_memory is not None:
            blk.neural_memory.memory_mode = "s2_slot"
            blk.neural_memory.s2_keep_frac = 0.15
    e_ms2_slot = eval_test_time_memory(m_ms2, tok, device, unseen_chunks=unseen_chunks, ood_text=ood_text)
    # Restore s2_ternary for saving
    for blk in m_ms2.blocks:
        if blk.neural_memory is not None:
            blk.neural_memory.memory_mode = "s2_ternary"
            blk.neural_memory.s2_keep_frac = 0.20

    torch.save(
        {"model_config": cfg_meta_s2.to_dict(), "model_state_dict": m_ms2.state_dict(), "step": 400},
        OUT_DIR / "latest.pt",
    )

    report = {
        "legacy_dense": {**s_leg, "ttt_eval": e_leg},
        "meta_ttt_dense": {**s_md, "ttt_eval": e_md},
        "meta_ttt_s2_ternary": {**s_ms2, "ttt_eval": e_ms2},
        "meta_ttt_s2_slot_infer": {"ttt_eval": e_ms2_slot},
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 72)
    print("EXPERIMENT 3 SUMMARY: TRUE META-TTT S^2-TITANS MINILLM")
    print("=" * 72)
    for key, val in report.items():
        ev = val["ttt_eval"]
        val_ppl = val.get("val_ppl", "-")
        km = val.get("k_proj_delta_norm", "-")
        mix = val.get("mean_abs_mix_scale", "-")
        print(
            f"  {key:22s} | ValPPL={str(val_ppl):>6s} | k_move={str(km):>6s} | mix={str(mix):>6s} | "
            f"TTT_gain={ev['c0_ttt_gain']:+.5f} | Retained={ev['c0_retained_gain']:+.5f} | OOD_KL={ev['ood_kl_nats']:.6f}"
        )


if __name__ == "__main__":
    main()
