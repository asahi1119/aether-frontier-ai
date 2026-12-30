"""Experiment 5: S^2-AdaptiveOrthoSlot Showdown on Qwen/Qwen3.5-4B (3-Round Continual Skills + Facts, Zero-Replay)

Tests our unified Adaptive Spectral Gate (`cartridge.apply_s2_orthoslot_transform` with
`adaptive_spectral_gate=True`) on a genuine 3-round mixed Skill + Knowledge curriculum:
  Round 1: Strict AETHER-IR JSON Synthesis Skill (unseen specs, exact JSON parse + equality)
  Round 2: Proprietary Telemetry Incident Triage Skill (unseen logs, exact severity+action code)
  Round 3: Unseen Domain Facts (paraphrased closed-book probes)

Arms (Zero-Replay, exact same hyperparams per round):
  1. AdamW-Seq             : Standard dense continual fine-tuning
  2. LoRA-r16-Seq          : Standard LoRA (r=16) trained & merged each round
  3. S2-OrthoSlot-Fixed    : Fixed drop_top_svd=2 (prior continual algorithm)
  4. S2-AdaptiveOrthoSlot  : NEW — Automatically detects high-rho format skills vs low-rho facts
                             and opens a null-space-projected SAFE Low-Rank channel alongside
                             disjoint sparse ternary coordinate slots!

ZERO TEST LEAKAGE:
  The 8 generic OOD anchor sentences used to project the safe low-rank channel are completely
  unrelated topics (cooking, music, architecture, gardening) with zero overlap against
  GENERAL_KNOWLEDGE_30, OOD_KL_PASSAGES, or CODING_SANITY_6.
"""

from __future__ import annotations

import ast
import gc
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "colab") not in sys.path:
    sys.path.insert(0, str(ROOT / "colab"))

from mini_llm.frontier.cartridge import (  # noqa: E402
    apply_s2_orthoslot_transform,
    update_orthonormal_basis,
)
from mini_llm.surgery.exp_4b_continual_skills import (  # noqa: E402
    ROUNDS_4,
    SYS_SKILL,
    apply_cum_delta,
    collect_train_activations,
    compute_base_ood_cache,
    reset_to_base,
    train_round_adamw,
    train_round_lora,
    update_nullspace_basis,
)
from paper_sign_magnitude_job import (  # noqa: E402
    CODING_SANITY_6,
    GENERAL_KNOWLEDGE_30,
    extract_python_code,
    generate_batch_greedy,
    measure_ood_kl,
)

# 3-round mixed curriculum: Skill 1 (JSON IR) -> Skill 2 (Telemetry Triage) -> Knowledge (Facts)
ROUNDS_3 = [ROUNDS_4[1], ROUNDS_4[2], ROUNDS_4[3]]

# Strictly disjoint generic anchor texts (ZERO overlap with GK_30, OOD_KL_16, or CODING_6!)
DISJOINT_GENERIC_ANCHORS: tuple[str, ...] = (
    "Sourdough bread develops complex flavor during slow cold fermentation in a humid proofing basket.",
    "A string quartet traditionally pairs two violins with a viola and a cello in chamber halls.",
    "Timber joinery in historic temples relies on interlocking mortise and tenon cuts without iron nails.",
    "Pruning fruit trees during late winter dormancy encourages balanced sunlight across interior branches.",
    "Watercolor pigments disperse differently on cold-pressed cotton paper compared to hot-pressed sheets.",
    "Coastal lighthouses use Fresnel lenses to focus beacon beams across misty shipping lanes at night.",
    "Ceramic glazes vitrify inside reduction kilns when silica melts alongside trace mineral oxides.",
    "Orienteering athletes navigate forest trails using magnetic compass bearings and topographic contour maps.",
)

OUT_DIR = ROOT / "checkpoints" / "Continual-4B-AdaptiveGate"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT_DIR / "run_adaptive_4b.log"
OUT_JSON = OUT_DIR / "adaptive_gate_4b_report.json"

T0 = time.perf_counter()


def log(msg: str) -> None:
    line = f"[{time.perf_counter() - T0:6.1f}s] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


@torch.no_grad()
def collect_generic_ood_anchor_bases(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    mods: list[tuple[str, nn.Module]],
    rank: int = 48,
) -> dict[str, torch.Tensor]:
    buf: dict[str, list[torch.Tensor]] = {name: [] for name, _ in mods}
    hooks = []

    def make_h(name: str):
        def _fn(_m, inp, _out):
            buf[name].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu())
        return _fn

    for name, m in mods:
        hooks.append(m.register_forward_hook(make_h(name)))
    model.eval()
    for txt in DISJOINT_GENERIC_ANCHORS:
        ids = tokenizer(txt, return_tensors="pt")["input_ids"].to(model.device)
        model(input_ids=ids)
    for h in hooks:
        h.remove()

    return {
        name: update_orthonormal_basis(None, torch.cat(buf[name], dim=0), rank_per_round=rank, max_rank=rank)
        for name in buf
    }


@torch.no_grad()
def eval_3r_state(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    base_kl_cache: list[tuple[torch.Tensor, torch.Tensor]],
    rounds_seen: int,
    tag: str,
    run_coding: bool = False,
) -> dict[str, Any]:
    per_round = {}
    total_hits = 0
    for r_idx in range(rounds_seen):
        r_name, _, test_items = ROUNDS_3[r_idx]
        max_toks = 64 if r_idx == 0 else 28
        outs = generate_batch_greedy(model, tokenizer, SYS_SKILL, [x["q"] for x in test_items], max_new_tokens=max_toks, batch_size=5)
        hits = sum(bool(item["check"](ans)) for item, ans in zip(test_items, outs))
        per_round[r_name] = {"hits": hits, "total": len(test_items)}
        total_hits += hits

    sys_qa = "Answer concisely with ONLY the exact fact (name, number, code, or city). No extra explanation."
    gk_outs = generate_batch_greedy(model, tokenizer, sys_qa, [g["q"] for g in GENERAL_KNOWLEDGE_30], max_new_tokens=20, batch_size=10)
    gk_hits = sum(bool(re.search(g["regex"], ans, flags=re.IGNORECASE)) for g, ans in zip(GENERAL_KNOWLEDGE_30, gk_outs))
    kl_stats = measure_ood_kl(model, base_kl_cache)

    code_pass = None
    if run_coding:
        sys_code = "Write clean, correct Python 3 code inside a ```python``` block. Output only the code."
        c_outs = generate_batch_greedy(model, tokenizer, sys_code, [c["prompt"] for c in CODING_SANITY_6], max_new_tokens=200, batch_size=3)
        code_pass = 0
        for c, raw in zip(CODING_SANITY_6, c_outs):
            code = extract_python_code(raw)
            try:
                ast.parse(code)
            except SyntaxError:
                continue
            try:
                p = subprocess.run([sys.executable, "-c", code + "\n" + c["tests"]], capture_output=True, timeout=2.0)
                if p.returncode == 0:
                    code_pass += 1
            except Exception:
                pass

    r_str = " ".join(f"R{i+1}:{per_round[ROUNDS_3[i][0]]['hits']}/10" for i in range(rounds_seen))
    log(
        f"  [{tag:26s}] Seen={total_hits:2d}/{rounds_seen*10:2d} ({r_str}) | "
        f"GK={gk_hits:2d}/30 | OOD_KL={kl_stats['mean_kl_nats']:.5f}"
        + (f" | Code={code_pass}/6" if run_coding else "")
    )
    return {
        "tag": tag,
        "rounds_seen": rounds_seen,
        "total_seen_hits": total_hits,
        "total_seen_possible": rounds_seen * 10,
        "per_round": per_round,
        "gk_hits": gk_hits,
        "ood_kl_mean": kl_stats["mean_kl_nats"],
        "coding_passed": code_pass,
    }


def main() -> None:
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    model_id = "Qwen/Qwen3.5-4B"
    log("=" * 72)
    log(f"EXPERIMENT 5: S^2-ADAPTIVE-ORTHOSLOT SHOWDOWN ({model_id}, 3R SKILLS+FACTS)")
    log("=" * 72)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    if hasattr(model.model, "visual"):
        model.model.visual = None
        gc.collect()
        torch.cuda.empty_cache()
    model.eval()

    lm_layers = model.model.language_model.layers
    layer_ids = list(range(len(lm_layers) - 4, len(lm_layers)))
    mods = [(f"layers.{li}.mlp.down_proj", lm_layers[li].mlp.down_proj) for li in layer_ids]
    base_snap = {name: m.weight.detach().cpu().clone() for name, m in mods}

    base_kl_cache = compute_base_ood_cache(model, tokenizer)
    ood_anchor_bases = collect_generic_ood_anchor_bases(model, tokenizer, mods, rank=48)
    base_eval = eval_3r_state(model, tokenizer, base_kl_cache, rounds_seen=3, tag="Base(untrained)", run_coding=True)

    arms = [
        ("AdamW-Seq", dict(kind="adamw")),
        ("LoRA-r16-Seq", dict(kind="lora", rank=16)),
        ("S2-OrthoSlot-Fixed", dict(kind="orthoslot", adaptive=False, keep_frac=0.15, iso_gain=1.0)),
        ("S2-AdaptiveOrthoSlot", dict(kind="orthoslot", adaptive=True, keep_frac=0.15, iso_gain=1.0, tau_low=0.16, tau_high=0.28, max_alpha=1.0)),
        ("S2-AdaptiveOrthoSlot-g09", dict(kind="orthoslot", adaptive=True, keep_frac=0.15, iso_gain=0.90, tau_low=0.16, tau_high=0.28, max_alpha=0.85)),
    ]

    report: dict[str, Any] = {"model_id": model_id, "layer_ids": layer_ids, "base": base_eval, "arms": {}}

    for arm_name, cfg in arms:
        log("\n" + "-" * 72)
        log(f"ARM START: {arm_name}")
        log("-" * 72)
        reset_to_base(mods, base_snap)
        cum_delta = {name: torch.zeros_like(t, dtype=torch.float32) for name, t in base_snap.items()}
        frozen_masks = {name: torch.zeros(t.shape, dtype=torch.bool) for name, t in base_snap.items()}
        null_bases: dict[str, torch.Tensor | None] = {name: None for name in base_snap}
        history = []

        for r_idx, (r_name, train_pairs, _) in enumerate(ROUNDS_3):
            r_num = r_idx + 1
            apply_cum_delta(mods, base_snap, cum_delta)
            gate_stats: dict[str, Any] = {}

            if cfg["kind"] == "adamw":
                step_d, tr_loss = train_round_adamw(model, tokenizer, mods, train_pairs)
            elif cfg["kind"] == "lora":
                step_d, tr_loss = train_round_lora(
                    model, lm_layers, tokenizer, layer_ids, train_pairs, rank=cfg["rank"], seed=42 + r_idx
                )
            elif cfg["kind"] == "orthoslot":
                raw_d, tr_loss = train_round_adamw(
                    model, tokenizer, mods, train_pairs, frozen_masks=frozen_masks, null_bases=null_bases
                )
                step_d, step_m, gate_stats = apply_s2_orthoslot_transform(
                    raw_d,
                    frozen_masks=frozen_masks,
                    null_bases=null_bases,
                    ood_anchor_bases=ood_anchor_bases if cfg["adaptive"] else None,
                    drop_top_svd=2,
                    keep_frac=cfg["keep_frac"],
                    iso_gain=cfg["iso_gain"],
                    adaptive_spectral_gate=cfg["adaptive"],
                    gate_tau_low=cfg.get("tau_low", 0.16),
                    gate_tau_high=cfg.get("tau_high", 0.28),
                    gate_max_alpha=cfg.get("max_alpha", 1.0),
                )
                for k in frozen_masks:
                    frozen_masks[k] |= step_m[k]
            else:
                raise ValueError(cfg["kind"])

            for k in cum_delta:
                cum_delta[k] = cum_delta[k] + step_d[k]
            apply_cum_delta(mods, base_snap, cum_delta)

            if cfg["kind"] == "orthoslot":
                acts = collect_train_activations(model, tokenizer, mods, train_pairs)
                null_bases = update_nullspace_basis(null_bases, acts, rank_per_round=64, max_basis_rank=256, device=model.device)

            res = eval_3r_state(
                model,
                tokenizer,
                base_kl_cache,
                rounds_seen=r_num,
                tag=f"{arm_name}@R{r_num}",
                run_coding=(r_num == 3),
            )
            res["round"] = r_num
            res["round_name"] = r_name
            res["train_loss"] = tr_loss
            res["gate_stats"] = gate_stats
            if gate_stats:
                log(
                    f"    gate: top2_rho={gate_stats['mean_top_svd_energy']:.4f} | "
                    f"alpha={gate_stats['mean_gate_alpha']:.3f} | coll={gate_stats['collision_rate']:.4f}"
                )
            history.append(res)

        report["arms"][arm_name] = history
        OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    log("\n" + "=" * 72)
    log("FINAL SUMMARY AT ROUND 3 (4B HYBRID: R1 JSON + R2 TELEMETRY + R3 FACTS, ZERO REPLAY)")
    log("=" * 72)
    for arm_name, _ in arms:
        r3 = report["arms"][arm_name][-1]
        r_str = " ".join(f"R{i+1}:{r3['per_round'][ROUNDS_3[i][0]]['hits']}/10" for i in range(3))
        log(
            f"  {arm_name:26s} | Total={r3['total_seen_hits']:2d}/30 ({r_str}) | "
            f"GK={r3['gk_hits']:2d}/30 | OOD_KL={r3['ood_kl_mean']:.5f} | Code={r3['coding_passed']}/6"
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    log(f"DONE. Report saved to {OUT_JSON}")


if __name__ == "__main__":
    main()
