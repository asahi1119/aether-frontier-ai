"""Continual Learning Showdown (Zero-Replay, 5 Sequential Rounds x 10 Facts = 50 Facts):
  Testing whether S^2-Ternary & S^2-Slot (Disjoint Coordinate-Locked S^2-Ternary) prevent
  BOTH catastrophic forgetting of prior rounds (Backward Transfer) AND OOD/GK/Coding collapse!

Model: Qwen/Qwen3-1.7B (clean FP16 on local RTX 4070 12GB, last 6 MLP down_proj layers)
Arms (ALL zero-replay, exact same 5-round curriculum, exact same train hyperparams per round):
  1. AdamW-Seq             : Standard dense continual fine-tuning
  2. LoRA-r16-Seq          : Standard LoRA (r=16, alpha=32) trained & merged each round
  3. S2-Ternary-15%-Seq    : Post-round S^2-Ternary (drop top-2 SVD, top-15%, ternary) cumulative
  4. S2-Ternary-10%-Seq    : Post-round S^2-Ternary (drop top-2 SVD, top-10%, ternary) cumulative
  5. S2-Slot-10% (NEW)     : Coordinate-Locked S^2-Ternary — freezes previously committed slots
                             during gradient updates, then De-Spikes + allocates top-10% of FREE
                             coordinates as signed ternary values (0.0% cross-round collision!)
"""

from __future__ import annotations

import ast
import gc
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "colab") not in sys.path:
    sys.path.insert(0, str(ROOT / "colab"))

from paper_sign_magnitude_job import (  # noqa: E402
    CODING_SANITY_6,
    FACTS_30,
    GENERAL_KNOWLEDGE_30,
    OOD_KL_PASSAGES,
    compute_base_ood_logprobs,
    extract_python_code,
    format_chat,
    generate_batch_greedy,
    measure_ood_kl,
)

OUT_DIR = ROOT / "checkpoints" / "Continual-S2-Ternary"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT_DIR / "run_continual.log"
OUT_JSON = OUT_DIR / "continual_s2_report.json"

T0 = time.perf_counter()


def log(msg: str) -> None:
    line = f"[{time.perf_counter() - T0:6.1f}s] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# =============================================================================
# 20 Additional Synthetic Unseen Facts (Zero-Leak: Train QA != Paraphrased Test)
# Combined with FACTS_30 -> 50 facts split into 5 clean sequential rounds of 10!
# =============================================================================
EXTRA_FACTS_20: list[dict[str, str]] = [
    # Domain 4 completion + Domain 5 (Orbital Bio-Dome Verdant-Arc)
    {"id": "F31", "train_q": "What backup isotope fuels the Borealis-9 cold-start igniter?", "train_a": "Helium-62", "test_q": "Which synthetic isotope label powers the Borealis-9 cold-start igniter?", "expected": "Helium-62", "regex": r"helium[\s\-]?62"},
    {"id": "F32", "train_q": "At what frequency in gigahertz does the Borealis-9 gyrotron resonate?", "train_a": "173 gigahertz", "test_q": "What resonance frequency in gigahertz is used by the Borealis-9 gyrotron?", "expected": "173", "regex": r"\b173\b"},
    {"id": "F33", "train_q": "What is the quarantine airlock code for Bio-Dome Verdant-Arc?", "train_a": "LOTUS-4918", "test_q": "Give the exact authentication string for the Verdant-Arc quarantine airlock.", "expected": "LOTUS-4918", "regex": r"lotus[\s\-]?4918"},
    {"id": "F34", "train_q": "At what humidity percentage does Verdant-Arc hydroponic bay C operate?", "train_a": "68 percent", "test_q": "What relative humidity percentage is maintained inside Verdant-Arc bay C?", "expected": "68", "regex": r"\b68\b"},
    {"id": "F35", "train_q": "Who is the chief agronomist directing Bio-Dome Verdant-Arc?", "train_a": "Nadia Benali", "test_q": "Name the lead agronomist overseeing operations at Bio-Dome Verdant-Arc.", "expected": "Nadia Benali", "regex": r"nadia\s+benali"},
    {"id": "F36", "train_q": "What nutrient polymer gel feeds Verdant-Arc root chambers?", "train_a": "Klorin-55", "test_q": "Which synthetic gel designation supplies nutrients in Verdant-Arc root chambers?", "expected": "Klorin-55", "regex": r"klorin[\s\-]?55"},
    {"id": "F37", "train_q": "Which city hosts the Verdant-Arc seed bank mirror vault?", "train_a": "Sapporo", "test_q": "In which Japanese city is the Verdant-Arc backup seed vault located?", "expected": "Sapporo", "regex": r"\bsapporo\b"},
    {"id": "F38", "train_q": "How many lumens per square meter do Verdant-Arc canopy arrays emit?", "train_a": "524 lumens", "test_q": "What lumen flux rating per square meter is produced by Verdant-Arc canopy lights?", "expected": "524", "regex": r"\b524\b"},
    {"id": "F39", "train_q": "What control daemon balances oxygen inside Verdant-Arc?", "train_a": "Canopy-9", "test_q": "Name the software daemon regulating oxygen balance in Bio-Dome Verdant-Arc.", "expected": "Canopy-9", "regex": r"canopy[\s\-]?9"},
    {"id": "F40", "train_q": "Every how many minutes do Verdant-Arc mist nozzles cycle?", "train_a": "47 minutes", "test_q": "What is the cycle interval in minutes for Verdant-Arc misting nozzles?", "expected": "47", "regex": r"\b47\b"},
    # Domain 6 (Deep-Earth Geothermal Station Vulcan-Core)
    {"id": "F41", "train_q": "What seismic override cipher unlocks Station Vulcan-Core?", "train_a": "BASALT-7263", "test_q": "Give the seismic emergency override cipher for Geothermal Station Vulcan-Core.", "expected": "BASALT-7263", "regex": r"basalt[\s\-]?7263"},
    {"id": "F42", "train_q": "At how many kilometers depth sits the Vulcan-Core heat exchanger?", "train_a": "14 kilometers", "test_q": "How deep in kilometers is the primary heat exchanger of Vulcan-Core buried?", "expected": "14", "regex": r"\b14\b"},
    {"id": "F43", "train_q": "Who leads mantle drilling engineering at Station Vulcan-Core?", "train_a": "Tomasz Kowalski", "test_q": "Name the principal drilling engineer in charge at Station Vulcan-Core.", "expected": "Tomasz Kowalski", "regex": r"tomasz\s+kowalski"},
    {"id": "F44", "train_q": "What ceramic coating shields Vulcan-Core drill crowns?", "train_a": "Magma-83", "test_q": "Which ceramic shield formulation coats the drill crowns of Vulcan-Core?", "expected": "Magma-83", "regex": r"magma[\s\-]?83"},
    {"id": "F45", "train_q": "Near which city is the Vulcan-Core surface substation built?", "train_a": "Kagoshima", "test_q": "Which Japanese city is nearest to the Vulcan-Core surface power substation?", "expected": "Kagoshima", "regex": r"\bkagoshima\b"},
    {"id": "F46", "train_q": "How many megawatts of baseload power does Vulcan-Core export?", "train_a": "786 megawatts", "test_q": "What baseload export capacity in megawatts does Station Vulcan-Core deliver?", "expected": "786", "regex": r"\b786\b"},
    {"id": "F47", "train_q": "Which firmware supervisor monitors Vulcan-Core turbine bearings?", "train_a": "Cinder-21", "test_q": "Name the supervisor firmware monitoring turbine bearings at Vulcan-Core.", "expected": "Cinder-21", "regex": r"cinder[\s\-]?21"},
    {"id": "F48", "train_q": "Every how many hours do Vulcan-Core brine scrubbers flush?", "train_a": "11 hours", "test_q": "What is the flush schedule in hours for Vulcan-Core mineral brine scrubbers?", "expected": "11", "regex": r"\b11\b"},
    {"id": "F49", "train_q": "What optical fiber jacket alloy insulates Vulcan-Core boreholes?", "train_a": "Obsidia-37", "test_q": "Give the alloy name protecting Vulcan-Core borehole optical fibers.", "expected": "Obsidia-37", "regex": r"obsidia[\s\-]?37"},
    {"id": "F50", "train_q": "What reserve pressure in bars holds the Vulcan-Core steam dome?", "train_a": "259 bars", "test_q": "How many bars of reserve pressure are held inside the Vulcan-Core steam dome?", "expected": "259", "regex": r"\b259\b"},
]

ALL_FACTS_50 = FACTS_30 + EXTRA_FACTS_20
ROUNDS_5 = [ALL_FACTS_50[i * 10 : (i + 1) * 10] for i in range(5)]
SYS_QA = "Answer concisely with ONLY the exact fact (name, number, code, or city). No extra explanation."


def prepare_round_tensors(
    tokenizer: AutoTokenizer,
    facts: list[dict[str, str]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batches = []
    for f in facts:
        p_str = format_chat(tokenizer, SYS_QA, f["train_q"])
        full_str = p_str + f["train_a"] + (tokenizer.eos_token or "")
        p_ids = tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
        lbs = f_ids.clone()
        lbs[:, : min(p_ids.shape[1], f_ids.shape[1] - 1)] = -100
        batches.append((f_ids, lbs))
    max_len = max(x.shape[1] for x, _ in batches)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    in_all = torch.full((len(batches), max_len), pad_id, dtype=torch.long, device=device)
    am_all = torch.zeros((len(batches), max_len), dtype=torch.long, device=device)
    lb_all = torch.full((len(batches), max_len), -100, dtype=torch.long, device=device)
    for i, (ids, lbs) in enumerate(batches):
        L = ids.shape[1]
        in_all[i, :L] = ids[0].to(device)
        am_all[i, :L] = 1
        lb_all[i, :L] = lbs[0].to(device)
    return in_all, am_all, lb_all


@torch.no_grad()
def eval_facts_subset(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    facts: list[dict[str, str]],
) -> dict[str, Any]:
    outs = generate_batch_greedy(model, tokenizer, SYS_QA, [f["test_q"] for f in facts], max_new_tokens=22, batch_size=10)
    flags = [bool(re.search(f["regex"], ans, flags=re.IGNORECASE)) for f, ans in zip(facts, outs)]
    nlls = []
    for f in facts:
        p_str = format_chat(tokenizer, SYS_QA, f["test_q"])
        full_str = p_str + f["expected"]
        p_ids = tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        lbs = f_ids.clone()
        lbs[:, : min(p_ids.shape[1], f_ids.shape[1] - 1)] = -100
        nlls.append(float(model(input_ids=f_ids, labels=lbs).loss.item()))
    return {
        "hits": sum(flags),
        "total": len(facts),
        "nll": round(sum(nlls) / len(nlls), 4),
    }


@torch.no_grad()
def eval_state(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    base_kl_cache: list[tuple[torch.Tensor, torch.Tensor]],
    rounds_seen: int,
    tag: str,
    run_coding: bool = False,
) -> dict[str, Any]:
    per_round = {}
    total_seen_hits = 0
    for r_idx in range(rounds_seen):
        res = eval_facts_subset(model, tokenizer, ROUNDS_5[r_idx])
        per_round[f"R{r_idx + 1}"] = res
        total_seen_hits += res["hits"]

    gk_outs = generate_batch_greedy(
        model, tokenizer, SYS_QA, [g["q"] for g in GENERAL_KNOWLEDGE_30], max_new_tokens=20, batch_size=10
    )
    gk_hits = sum(bool(re.search(g["regex"], ans, flags=re.IGNORECASE)) for g, ans in zip(GENERAL_KNOWLEDGE_30, gk_outs))
    kl_stats = measure_ood_kl(model, base_kl_cache)

    code_pass = None
    if run_coding:
        sys_code = "Write clean, correct Python 3 code inside a ```python``` block. Output only the code."
        c_outs = generate_batch_greedy(
            model, tokenizer, sys_code, [c["prompt"] for c in CODING_SANITY_6], max_new_tokens=200, batch_size=6
        )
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

    r_str = " ".join(f"R{i+1}:{per_round[f'R{i+1}']['hits']}/10" for i in range(rounds_seen))
    log(
        f"  [{tag:24s}] Seen={total_seen_hits:2d}/{rounds_seen*10:2d} ({r_str}) | "
        f"GK={gk_hits:2d}/30 | OOD_KL={kl_stats['mean_kl_nats']:.5f}"
        + (f" | Code={code_pass}/6" if run_coding else "")
    )
    return {
        "tag": tag,
        "rounds_seen": rounds_seen,
        "total_seen_hits": total_seen_hits,
        "total_seen_possible": rounds_seen * 10,
        "per_round": per_round,
        "gk_hits": gk_hits,
        "ood_kl_mean": kl_stats["mean_kl_nats"],
        "ood_kl_max": kl_stats["max_passage_kl"],
        "coding_passed": code_pass,
    }


def reset_to_base(mods: list[tuple[str, nn.Module]], base_snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, m in mods:
            m.weight.requires_grad_(False)
            m.weight.data = base_snap[name].to(device=m.weight.device, dtype=torch.float16).clone()


def apply_cum_delta(
    mods: list[tuple[str, nn.Module]],
    base_snap: dict[str, torch.Tensor],
    cum_delta: dict[str, torch.Tensor],
) -> None:
    with torch.no_grad():
        for name, m in mods:
            m.weight.requires_grad_(False)
            w = base_snap[name].float() + cum_delta[name].float()
            m.weight.data = w.to(device=m.weight.device, dtype=torch.float16)


def train_round_adamw(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    mods: list[tuple[str, nn.Module]],
    facts: list[dict[str, str]],
    *,
    epochs: int = 24,
    lr: float = 3.5e-4,
    anchor_lambda: float = 0.02,
    frozen_masks: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], float]:
    """Train on ONE round of 10 facts starting from current model weights. Returns raw delta."""
    for p in model.parameters():
        p.requires_grad_(False)
    start_w: dict[str, torch.Tensor] = {}
    params: list[nn.Parameter] = []
    gpu_frozen: dict[str, torch.Tensor] = {}
    for name, m in mods:
        m.weight.data = m.weight.data.float()
        m.weight.requires_grad_(True)
        start_w[name] = m.weight.detach().clone()
        params.append(m.weight)
        if frozen_masks is not None:
            gpu_frozen[name] = frozen_masks[name].to(device=m.weight.device)

    in_all, am_all, lb_all = prepare_round_tensors(tokenizer, facts, model.device)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    last_loss = 0.0
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            ce = model(input_ids=in_all, attention_mask=am_all, labels=lb_all).loss
        loss = ce
        if anchor_lambda > 0:
            anc = sum(((m.weight - start_w[name]) ** 2).mean() for name, m in mods) / len(mods)
            loss = loss + anchor_lambda * anc
        loss.backward()
        if frozen_masks is not None:
            with torch.no_grad():
                for name, m in mods:
                    if m.weight.grad is not None:
                        m.weight.grad.masked_fill_(gpu_frozen[name], 0.0)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if frozen_masks is not None:
            with torch.no_grad():
                for name, m in mods:
                    m.weight.data = torch.where(gpu_frozen[name], start_w[name], m.weight.data)
        last_loss = float(ce.item())
        if last_loss < 0.002:
            break

    raw_delta: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, m in mods:
            raw_delta[name] = (m.weight.detach() - start_w[name]).cpu().float()
            m.weight.requires_grad_(False)
            m.weight.data = start_w[name].to(dtype=torch.float16)
    model.eval()
    return raw_delta, round(last_loss, 4)


class TempLoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        self.scale = alpha / rank
        in_f, out_f = base_linear.in_features, base_linear.out_features
        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.randn(rank, in_f, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(in_f)))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta_out = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta_out.to(out.dtype)

    def effective_delta(self) -> torch.Tensor:
        return ((self.lora_B @ self.lora_A) * self.scale).detach().cpu().float()


def train_round_lora(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    layer_ids: list[int],
    facts: list[dict[str, str]],
    *,
    rank: int = 16,
    epochs: int = 36,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], float]:
    torch.manual_seed(seed)
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers: dict[str, TempLoRALinear] = {}
    params: list[nn.Parameter] = []
    for li in layer_ids:
        mlp = model.model.layers[li].mlp
        w = TempLoRALinear(mlp.down_proj, rank=rank, alpha=float(rank * 2))
        mlp.down_proj = w
        wrappers[f"layers.{li}.mlp.down_proj"] = w
        params.extend([w.lora_A, w.lora_B])

    in_all, am_all, lb_all = prepare_round_tensors(tokenizer, facts, model.device)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    last_loss = 0.0
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            ce = model(input_ids=in_all, attention_mask=am_all, labels=lb_all).loss
        ce.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last_loss = float(ce.item())
        if last_loss < 0.002:
            break

    deltas = {name: w.effective_delta() for name, w in wrappers.items()}
    for li in layer_ids:
        mlp = model.model.layers[li].mlp
        mlp.down_proj = mlp.down_proj.base
    model.eval()
    return deltas, round(last_loss, 4)


def transform_s2_ternary(
    raw_delta: dict[str, torch.Tensor],
    *,
    drop_top_svd: int = 2,
    keep_frac: float = 0.15,
    device: torch.device,
    frozen_masks: dict[str, torch.Tensor] | None = None,
    iso_norm: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """S^2-Ternary transform (optionally restricted strictly to free coordinates when frozen_masks is given)."""
    out: dict[str, torch.Tensor] = {}
    chosen_masks: dict[str, torch.Tensor] = {}
    for name, d_cpu in raw_delta.items():
        d0 = d_cpu.to(device=device, dtype=torch.float32)
        orig_norm = d0.norm().clamp(min=1e-12)
        d = d0.clone()

        if drop_top_svd > 0:
            U, S, V = torch.svd_lowrank(d, q=drop_top_svd + 4, niter=3)
            d = d - (U[:, :drop_top_svd] * S[:drop_top_svd]) @ V[:, :drop_top_svd].T

        if frozen_masks is not None:
            fmask = frozen_masks[name].to(device=device)
            # Zero out already-committed coordinates so we NEVER touch prior rounds!
            d = torch.where(fmask, torch.zeros_like(d), d)

        abs_d = d.abs().flatten()
        k = max(1, int(keep_frac * abs_d.numel()))
        # Ensure we only pick positive-magnitude entries (strictly outside frozen mask)
        vals = torch.topk(abs_d, k, largest=True, sorted=False).values
        thresh = vals.min().clamp(min=1e-12)
        mask = d.abs() >= thresh
        if frozen_masks is not None:
            mask = mask & (~fmask)

        active_f = mask.float()
        row_sq_sum = (d.pow(2) * active_f).sum(dim=1, keepdim=True)
        row_cnt = active_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        row_rms = (row_sq_sum / row_cnt).sqrt()
        sgn = torch.where(d >= 0, torch.ones_like(d), -torch.ones_like(d))
        t = sgn * active_f * row_rms

        if iso_norm and t.norm() > 1e-12:
            t = t * (orig_norm / t.norm())

        out[name] = t.cpu()
        chosen_masks[name] = mask.cpu()
    return out, chosen_masks


def geometry_diagnostics(
    cum_delta: dict[str, torch.Tensor],
    round_masks: list[dict[str, torch.Tensor]],
    device: torch.device,
) -> dict[str, float]:
    nonzero_fracs, r1_fracs, overlap_rates = [], [], []
    for name, d_cpu in cum_delta.items():
        d = d_cpu.to(device=device, dtype=torch.float32)
        nonzero_fracs.append(float((d != 0).float().mean().item()))
        _, S, _ = torch.svd_lowrank(d, q=6, niter=2)
        r1_fracs.append(float((S[0] ** 2 / d.pow(2).sum().clamp(min=1e-12)).item()))
        if len(round_masks) >= 2:
            prev_union = torch.zeros_like(round_masks[0][name], dtype=torch.bool)
            for m in round_masks[:-1]:
                prev_union |= m[name]
            cur = round_masks[-1][name]
            denom = float(cur.sum().item())
            overlap_rates.append(float((cur & prev_union).sum().item()) / max(1.0, denom))
    return {
        "cum_nonzero_frac": round(sum(nonzero_fracs) / len(nonzero_fracs), 4),
        "cum_rank1_energy": round(sum(r1_fracs) / len(r1_fracs), 4),
        "last_round_collision_rate": round(sum(overlap_rates) / len(overlap_rates), 4) if overlap_rates else 0.0,
    }


def run_arm(
    arm_name: str,
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    mods: list[tuple[str, nn.Module]],
    layer_ids: list[int],
    base_snap: dict[str, torch.Tensor],
    base_kl_cache: list[tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, Any]:
    log("\n" + "-" * 72)
    log(f"ARM START: {arm_name}")
    log("-" * 72)
    reset_to_base(mods, base_snap)

    cum_delta = {name: torch.zeros_like(t, dtype=torch.float32) for name, t in base_snap.items()}
    frozen_masks = {name: torch.zeros(t.shape, dtype=torch.bool) for name, t in base_snap.items()}
    round_masks: list[dict[str, torch.Tensor]] = []
    history = []

    for r_idx, r_facts in enumerate(ROUNDS_5):
        r_num = r_idx + 1
        apply_cum_delta(mods, base_snap, cum_delta)

        if arm_name == "AdamW-Seq":
            raw_d, tr_loss = train_round_adamw(model, tokenizer, mods, r_facts)
            step_d = raw_d
            step_m = {k: (v.abs() > 0) for k, v in step_d.items()}
        elif arm_name == "LoRA-r16-Seq":
            raw_d, tr_loss = train_round_lora(model, tokenizer, layer_ids, r_facts, rank=16, seed=42 + r_idx)
            step_d = raw_d
            step_m = {k: (v.abs() > 0) for k, v in step_d.items()}
        elif arm_name == "S2-Ternary-15%-Seq":
            raw_d, tr_loss = train_round_adamw(model, tokenizer, mods, r_facts)
            step_d, step_m = transform_s2_ternary(raw_d, drop_top_svd=2, keep_frac=0.15, device=model.device)
        elif arm_name == "S2-Ternary-10%-Seq":
            raw_d, tr_loss = train_round_adamw(model, tokenizer, mods, r_facts)
            step_d, step_m = transform_s2_ternary(raw_d, drop_top_svd=2, keep_frac=0.10, device=model.device)
        elif arm_name == "S2-Slot-10%":
            raw_d, tr_loss = train_round_adamw(
                model, tokenizer, mods, r_facts, frozen_masks=frozen_masks
            )
            step_d, step_m = transform_s2_ternary(
                raw_d, drop_top_svd=2, keep_frac=0.10, device=model.device, frozen_masks=frozen_masks
            )
            for k in frozen_masks:
                frozen_masks[k] |= step_m[k]
        else:
            raise ValueError(arm_name)

        for k in cum_delta:
            cum_delta[k] = cum_delta[k] + step_d[k]
        round_masks.append(step_m)

        apply_cum_delta(mods, base_snap, cum_delta)
        geom = geometry_diagnostics(cum_delta, round_masks, model.device)
        res = eval_state(
            model,
            tokenizer,
            base_kl_cache,
            rounds_seen=r_num,
            tag=f"{arm_name}@R{r_num}",
            run_coding=(r_num in (3, 5)),
        )
        res["round"] = r_num
        res["train_loss"] = tr_loss
        res["geometry"] = geom
        log(
            f"    geom: nonzero={geom['cum_nonzero_frac']:.3f} | "
            f"rank1E={geom['cum_rank1_energy']:.4f} | collision={geom['last_round_collision_rate']:.4f}"
        )
        history.append(res)

    return {"arm": arm_name, "rounds": history}


def main() -> None:
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    model_id = "Qwen/Qwen3-1.7B"
    log("=" * 72)
    log(f"CONTINUAL LEARNING SHOWDOWN (5 ROUNDS x 10 FACTS = 50 FACTS, ZERO REPLAY): {model_id}")
    log("=" * 72)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, device_map="cuda", use_kernels=False
    )
    model.eval()

    n_layers = len(model.model.layers)
    layer_ids = list(range(n_layers - 6, n_layers))
    mods = [(f"layers.{li}.mlp.down_proj", model.model.layers[li].mlp.down_proj) for li in layer_ids]
    base_snap = {name: m.weight.detach().cpu().clone() for name, m in mods}

    log("Computing exact base-model OOD KL cache...")
    base_kl_cache = compute_base_ood_logprobs(model, tokenizer)
    base_eval = eval_state(model, tokenizer, base_kl_cache, rounds_seen=5, tag="Base(untrained)", run_coding=True)

    arms = [
        "AdamW-Seq",
        "LoRA-r16-Seq",
        "S2-Ternary-15%-Seq",
        "S2-Ternary-10%-Seq",
        "S2-Slot-10%",
    ]
    results = {
        "model_id": model_id,
        "layer_ids": layer_ids,
        "base": base_eval,
        "arms": {},
    }
    for arm in arms:
        results["arms"][arm] = run_arm(arm, model, tokenizer, mods, layer_ids, base_snap, base_kl_cache)
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary table at Round 5
    log("\n" + "=" * 72)
    log("FINAL SUMMARY AT ROUND 5 (50 SEQUENTIAL FACTS, ZERO REPLAY)")
    log("=" * 72)
    for arm in arms:
        r5 = results["arms"][arm]["rounds"][-1]
        r1_at_r1 = results["arms"][arm]["rounds"][0]["per_round"]["R1"]["hits"]
        r1_at_r5 = r5["per_round"]["R1"]["hits"]
        bwt = r1_at_r5 - r1_at_r1
        g = r5["geometry"]
        log(
            f"  {arm:20s} | Total={r5['total_seen_hits']:2d}/50 | "
            f"R1:{r1_at_r1}->{r1_at_r5} (BWT={bwt:+d}) | "
            f"GK={r5['gk_hits']:2d}/30 | OOD_KL={r5['ood_kl_mean']:.5f} | "
            f"Code={r5['coding_passed']}/6 | coll={g['last_round_collision_rate']:.3f}"
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    log(f"DONE. Report saved to {OUT_JSON}")


if __name__ == "__main__":
    main()
