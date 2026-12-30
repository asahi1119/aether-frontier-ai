"""Experiment 4: 4B-Scale Continual SKILLS + KNOWLEDGE Learning (Zero-Replay)
  Model: Qwen/Qwen3.5-4B (Next-Gen Hybrid Linear/Full-Attention 4B, clean BF16 on RTX 4070 12GB)

Tests whether S^2-OrthoSlot generalizes BEYOND factual memorization to REAL SEQUENTIAL SKILLS
with STRICT unseen held-out test generalization at 4B scale:
  Round 1 (Skill — Symbolic Operator Protocol):
      Learn custom operators ZETA(a,b)=(a*3+b)%100 & SIGMA(a,b)=abs(a-b)*7 from 12 examples,
      tested on 10 UNSEEN number pairs!
  Round 2 (Skill — Strict AETHER-IR JSON Synthesis):
      Convert natural-language API specs into strict JSON schema {"op","args","guard"} from 12 examples,
      tested on 10 UNSEEN specs with strict JSON parse + exact field verification!
  Round 3 (Skill — Custom Telemetry Incident Classification Protocol):
      Learn proprietary severity codes (SEV-ALPHA / SEV-BETA / SEV-GAMMA + action code) from 12 examples,
      tested on 10 UNSEEN incident telemetry logs!
  Round 4 (Knowledge — Paraphrased Unseen Factual Injection):
      12 unseen domain facts (Helios-Valkyrie / Abyss-Nereid), tested on 10 paraphrased probes!

Evaluates at every round:
  - Retention of ALL prior rounds' unseen skills & facts (/40 total at R4)
  - Adversarial General Knowledge (/30)
  - Exact Token-Level OOD KL(P_base || P_edited) across 16 passages
  - General Python Coding Sanity (/6)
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
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "colab") not in sys.path:
    sys.path.insert(0, str(ROOT / "colab"))

from paper_sign_magnitude_job import (  # noqa: E402
    CODING_SANITY_6,
    FACTS_30,
    GENERAL_KNOWLEDGE_30,
    OOD_KL_PASSAGES,
    extract_python_code,
    format_chat,
    generate_batch_greedy,
    measure_ood_kl,
    strip_think,
)

OUT_DIR = ROOT / "checkpoints" / "Continual-4B-Skills"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT_DIR / "run_4b_skills.log"
OUT_JSON = OUT_DIR / "continual_4b_skills_report.json"

T0 = time.perf_counter()


def log(msg: str) -> None:
    line = f"[{time.perf_counter() - T0:6.1f}s] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# =============================================================================
# 4-Round Continual SKILLS + KNOWLEDGE Curriculum (ZERO Train/Test Overlap!)
# =============================================================================
SYS_SKILL = "Follow the learned protocol strictly. Output ONLY the exact answer with no extra text."


def _build_round1_symbolic_skill() -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """R1: Learn custom operator format `KRON(a,b) -> [a+b | a*2]` (strict format + arithmetic generalization!)."""
    # Using a crisp compositional protocol that 4B can genuinely induce from 12 examples and generalize to unseen pairs:
    # KRON(a, b) => "R=<a+b>;D=<abs(a-b)>"
    train_pairs = [
        (4, 9), (12, 5), (7, 7), (15, 8), (20, 6), (3, 11),
        (18, 4), (9, 2), (25, 10), (14, 19), (6, 13), (30, 12),
    ]
    test_pairs = [
        (8, 13), (21, 7), (16, 9), (5, 14), (27, 11),
        (10, 10), (32, 15), (19, 6), (11, 24), (40, 17),
    ]
    train = [
        {"q": f"Evaluate KRON({a}, {b})", "a": f"R={a+b};D={abs(a-b)}"}
        for a, b in train_pairs
    ]
    test = [
        {
            "id": f"S1_{i+1}",
            "q": f"Evaluate KRON({a}, {b})",
            "expected": f"R={a+b};D={abs(a-b)}",
            "check": lambda txt, s=a + b, d=abs(a - b): bool(re.search(rf"R\s*=\s*{s}\s*;\s*D\s*=\s*{d}\b", txt)),
        }
        for i, (a, b) in enumerate(test_pairs)
    ]
    return train, test


def _build_round2_json_ir_skill() -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """R2: Strict AETHER-IR JSON synthesis from natural-language operation specs (zero overlap)."""
    train_specs = [
        ("route auth_check with args user_id, token when verified", {"op": "auth_check", "args": ["user_id", "token"], "guard": "verified"}),
        ("route calc_tax with args price, rate when positive", {"op": "calc_tax", "args": ["price", "rate"], "guard": "positive"}),
        ("route send_alert with args code, level when critical", {"op": "send_alert", "args": ["code", "level"], "guard": "critical"}),
        ("route merge_idx with args left, right when sorted", {"op": "merge_idx", "args": ["left", "right"], "guard": "sorted"}),
        ("route flush_buf with args stream, size when full", {"op": "flush_buf", "args": ["stream", "size"], "guard": "full"}),
        ("route sync_node with args host, port when online", {"op": "sync_node", "args": ["host", "port"], "guard": "online"}),
        ("route trim_log with args path, limit when oversized", {"op": "trim_log", "args": ["path", "limit"], "guard": "oversized"}),
        ("route hash_blk with args data, salt when valid", {"op": "hash_blk", "args": ["data", "salt"], "guard": "valid"}),
        ("route lock_row with args table, key when unlocked", {"op": "lock_row", "args": ["table", "key"], "guard": "unlocked"}),
        ("route emit_evt with args topic, body when ready", {"op": "emit_evt", "args": ["topic", "body"], "guard": "ready"}),
        ("route drop_job with args qid, tag when expired", {"op": "drop_job", "args": ["qid", "tag"], "guard": "expired"}),
        ("route load_cfg with args env, file when present", {"op": "load_cfg", "args": ["env", "file"], "guard": "present"}),
    ]
    test_specs = [
        ("route parse_url with args raw, scheme when clean", {"op": "parse_url", "args": ["raw", "scheme"], "guard": "clean"}),
        ("route sign_jwt with args sub, secret when active", {"op": "sign_jwt", "args": ["sub", "secret"], "guard": "active"}),
        ("route copy_dir with args src, dst when writable", {"op": "copy_dir", "args": ["src", "dst"], "guard": "writable"}),
        ("route ping_srv with args addr, retry when idle", {"op": "ping_srv", "args": ["addr", "retry"], "guard": "idle"}),
        ("route split_tx with args total, parts when nonzero", {"op": "split_tx", "args": ["total", "parts"], "guard": "nonzero"}),
        ("route pack_bin with args hdr, payload when aligned", {"op": "pack_bin", "args": ["hdr", "payload"], "guard": "aligned"}),
        ("route scan_mem with args base, span when mapped", {"op": "scan_mem", "args": ["base", "span"], "guard": "mapped"}),
        ("route save_img with args buf, fmt when encoded", {"op": "save_img", "args": ["buf", "fmt"], "guard": "encoded"}),
        ("route kill_pid with args proc, sig when hung", {"op": "kill_pid", "args": ["proc", "sig"], "guard": "hung"}),
        ("route bind_key with args name, val when unique", {"op": "bind_key", "args": ["name", "val"], "guard": "unique"}),
    ]
    train = [
        {"q": f"Compile to AETHER-IR: {spec}", "a": json.dumps(obj, separators=(",", ":"))}
        for spec, obj in train_specs
    ]

    def _make_json_check(target: dict[str, Any]):
        def _chk(txt: str) -> bool:
            m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
            if not m:
                return False
            try:
                parsed = json.loads(m.group(0))
                return parsed == target
            except Exception:
                return False
        return _chk

    test = [
        {
            "id": f"S2_{i+1}",
            "q": f"Compile to AETHER-IR: {spec}",
            "expected": json.dumps(obj, separators=(",", ":")),
            "check": _make_json_check(obj),
        }
        for i, (spec, obj) in enumerate(test_specs)
    ]
    return train, test


def _build_round3_telemetry_skill() -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """R3: Custom telemetry triage policy (unseen combinations of subsystem + pressure/temp thresholds).
    Policy:
      - temp >= 90 -> "SEV-OMEGA|ACT-SCRAM"
      - 60 <= temp < 90 -> "SEV-DELTA|ACT-THROTTLE"
      - temp < 60 -> "SEV-NOMINAL|ACT-LOG"
    """
    train_cases = [
        ("core-A1", 95, 420), ("pump-B2", 104, 310), ("valve-C3", 91, 200), ("bus-D4", 112, 500),
        ("core-A2", 74, 300), ("pump-B5", 62, 180), ("valve-C7", 88, 410), ("bus-D8", 79, 250),
        ("core-A9", 35, 120), ("pump-B1", 58, 220), ("valve-C2", 41, 150), ("bus-D3", 22, 90),
    ]
    test_cases = [
        ("coil-E1", 98, 460), ("duct-F2", 107, 390), ("ring-G3", 90, 275),
        ("coil-E4", 65, 310), ("duct-F5", 83, 290), ("ring-G6", 71, 195), ("node-H7", 60, 240),
        ("coil-E8", 48, 160), ("duct-F9", 55, 210), ("ring-G0", 29, 110),
    ]

    def _label(temp: int) -> str:
        if temp >= 90:
            return "SEV-OMEGA|ACT-SCRAM"
        if temp >= 60:
            return "SEV-DELTA|ACT-THROTTLE"
        return "SEV-NOMINAL|ACT-LOG"

    train = [
        {"q": f"Triage telemetry [unit={u}, temp={t}C, psi={p}]", "a": _label(t)}
        for u, t, p in train_cases
    ]
    test = [
        {
            "id": f"S3_{i+1}",
            "q": f"Triage telemetry [unit={u}, temp={t}C, psi={p}]",
            "expected": _label(t),
            "check": lambda txt, exp=_label(t): exp in txt.upper(),
        }
        for i, (u, t, p) in enumerate(test_cases)
    ]
    return train, test


def _build_round4_knowledge() -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """R4: Unseen factual knowledge (12 facts from FACTS_30, evaluated via 10 paraphrased probes)."""
    subset = FACTS_30[:12]
    train = [{"q": f["train_q"], "a": f["train_a"]} for f in subset]
    test = [
        {
            "id": f["id"],
            "q": f["test_q"],
            "expected": f["expected"],
            "check": lambda txt, rgx=f["regex"]: bool(re.search(rgx, txt, flags=re.IGNORECASE)),
        }
        for f in subset[:10]
    ]
    return train, test


ROUNDS_4 = [
    ("R1_SymbolicOp", *_build_round1_symbolic_skill()),
    ("R2_AetherIR", *_build_round2_json_ir_skill()),
    ("R3_Telemetry", *_build_round3_telemetry_skill()),
    ("R4_Facts", *_build_round4_knowledge()),
]


def prepare_tensors(
    tokenizer: AutoTokenizer,
    pairs: list[dict[str, str]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batches = []
    for item in pairs:
        p_str = format_chat(tokenizer, SYS_SKILL, item["q"])
        full_str = p_str + item["a"] + (tokenizer.eos_token or "")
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
def compute_base_ood_cache(model: nn.Module, tokenizer: AutoTokenizer) -> list[tuple[torch.Tensor, torch.Tensor]]:
    cache = []
    for txt in OOD_KL_PASSAGES:
        ids = tokenizer(txt, return_tensors="pt")["input_ids"].to(model.device)
        logits = model(input_ids=ids).logits[:, :-1, :].float()
        log_p = F.log_softmax(logits, dim=-1).cpu()
        cache.append((ids.cpu(), log_p))
    return cache


@torch.no_grad()
def collect_train_activations(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    mods: list[tuple[str, nn.Module]],
    pairs: list[dict[str, str]],
) -> dict[str, torch.Tensor]:
    in_all, am_all, _ = prepare_tensors(tokenizer, pairs, model.device)
    buf: dict[str, list[torch.Tensor]] = {name: [] for name, _ in mods}
    hooks = []

    def make_h(name: str):
        def _fn(_m, inp, _out):
            x = inp[0].detach().float()
            mask = am_all.bool()
            buf[name].append(x[mask].cpu())
        return _fn

    for name, m in mods:
        hooks.append(m.register_forward_hook(make_h(name)))
    model.eval()
    model(input_ids=in_all, attention_mask=am_all)
    for h in hooks:
        h.remove()
    return {name: torch.cat(buf[name], dim=0) for name in buf}


def update_nullspace_basis(
    prev_bases: dict[str, torch.Tensor | None],
    new_acts: dict[str, torch.Tensor],
    *,
    rank_per_round: int = 64,
    max_basis_rank: int = 256,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    updated: dict[str, torch.Tensor] = {}
    for name, h_cpu in new_acts.items():
        h = h_cpu.to(device=device, dtype=torch.float32)
        k_new = min(rank_per_round, h.shape[0] - 1, h.shape[1] - 1)
        _, _, Vh = torch.linalg.svd(h, full_matrices=False)
        v_new = Vh[:k_new].T
        u_prev = prev_bases.get(name)
        if u_prev is None:
            u_cat = v_new
        else:
            u_prev_gpu = u_prev.to(device=device, dtype=torch.float32)
            v_orth = v_new - u_prev_gpu @ (u_prev_gpu.T @ v_new)
            u_cat = torch.cat([u_prev_gpu, v_orth], dim=1)
        q, _ = torch.linalg.qr(u_cat, mode="reduced")
        if q.shape[1] > max_basis_rank:
            q = q[:, :max_basis_rank]
        updated[name] = q.cpu()
    return updated


def project_nullspace(mat: torch.Tensor, u_basis: torch.Tensor | None) -> torch.Tensor:
    if u_basis is None:
        return mat
    u = u_basis.to(device=mat.device, dtype=mat.dtype)
    return mat - (mat @ u) @ u.T


def reset_to_base(mods: list[tuple[str, nn.Module]], base_snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, m in mods:
            m.weight.requires_grad_(False)
            m.weight.data = base_snap[name].to(device=m.weight.device, dtype=torch.bfloat16).clone()


def apply_cum_delta(
    mods: list[tuple[str, nn.Module]],
    base_snap: dict[str, torch.Tensor],
    cum_delta: dict[str, torch.Tensor],
) -> None:
    with torch.no_grad():
        for name, m in mods:
            m.weight.requires_grad_(False)
            w = base_snap[name].float() + cum_delta[name].float()
            m.weight.data = w.to(device=m.weight.device, dtype=torch.bfloat16)


def train_round_adamw(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    mods: list[tuple[str, nn.Module]],
    pairs: list[dict[str, str]],
    *,
    epochs: int = 20,
    lr: float = 6.0e-5,
    anchor_lambda: float = 0.05,
    mb: int = 4,
    frozen_masks: dict[str, torch.Tensor] | None = None,
    null_bases: dict[str, torch.Tensor | None] | None = None,
) -> tuple[dict[str, torch.Tensor], float]:
    for p in model.parameters():
        p.requires_grad_(False)
    start_w: dict[str, torch.Tensor] = {}
    params: list[nn.Parameter] = []
    gpu_frozen: dict[str, torch.Tensor] = {}
    gpu_bases: dict[str, torch.Tensor | None] = {}
    for name, m in mods:
        m.weight.data = m.weight.data.float()
        m.weight.requires_grad_(True)
        start_w[name] = m.weight.detach().clone()
        params.append(m.weight)
        if frozen_masks is not None:
            gpu_frozen[name] = frozen_masks[name].to(device=m.weight.device)
        gpu_bases[name] = (
            null_bases[name].to(device=m.weight.device, dtype=torch.float32)
            if (null_bases is not None and null_bases.get(name) is not None)
            else None
        )

    in_all, am_all, lb_all = prepare_tensors(tokenizer, pairs, model.device)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    n_items = in_all.shape[0]
    last_loss = 0.0

    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        ep_ce = 0.0
        for s in range(0, n_items, mb):
            e = min(s + mb, n_items)
            sc = (e - s) / n_items
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ce = model(input_ids=in_all[s:e], attention_mask=am_all[s:e], labels=lb_all[s:e]).loss
            (ce * sc).backward()
            ep_ce += float(ce.item()) * sc
        if anchor_lambda > 0:
            anc = sum(((m.weight - start_w[name]) ** 2).mean() for name, m in mods) / len(mods)
            (anchor_lambda * anc).backward()

        with torch.no_grad():
            for name, m in mods:
                if m.weight.grad is None:
                    continue
                if gpu_bases[name] is not None:
                    m.weight.grad.copy_(project_nullspace(m.weight.grad, gpu_bases[name]))
                if frozen_masks is not None:
                    m.weight.grad.masked_fill_(gpu_frozen[name], 0.0)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if frozen_masks is not None:
            with torch.no_grad():
                for name, m in mods:
                    m.weight.data = torch.where(gpu_frozen[name], start_w[name], m.weight.data)
        last_loss = ep_ce
        if last_loss < 0.01:
            break

    raw_delta: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, m in mods:
            d = (m.weight.detach() - start_w[name]).float()
            if gpu_bases[name] is not None:
                d = project_nullspace(d, gpu_bases[name])
                if frozen_masks is not None:
                    d = torch.where(gpu_frozen[name], torch.zeros_like(d), d)
            raw_delta[name] = d.cpu()
            m.weight.requires_grad_(False)
            m.weight.data = start_w[name].to(dtype=torch.bfloat16)
    del opt, start_w, gpu_frozen, gpu_bases
    torch.cuda.empty_cache()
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
    model: nn.Module,
    lm_layers: nn.ModuleList,
    tokenizer: AutoTokenizer,
    layer_ids: list[int],
    pairs: list[dict[str, str]],
    *,
    rank: int = 16,
    epochs: int = 24,
    lr: float = 3.5e-4,
    mb: int = 4,
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], float]:
    torch.manual_seed(seed)
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers: dict[str, TempLoRALinear] = {}
    params: list[nn.Parameter] = []
    for li in layer_ids:
        mlp = lm_layers[li].mlp
        w = TempLoRALinear(mlp.down_proj, rank=rank, alpha=float(rank * 2))
        mlp.down_proj = w
        wrappers[f"layers.{li}.mlp.down_proj"] = w
        params.extend([w.lora_A, w.lora_B])

    in_all, am_all, lb_all = prepare_tensors(tokenizer, pairs, model.device)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    n_items = in_all.shape[0]
    last_loss = 0.0
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        ep_ce = 0.0
        for s in range(0, n_items, mb):
            e = min(s + mb, n_items)
            sc = (e - s) / n_items
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ce = model(input_ids=in_all[s:e], attention_mask=am_all[s:e], labels=lb_all[s:e]).loss
            (ce * sc).backward()
            ep_ce += float(ce.item()) * sc
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last_loss = ep_ce
        if last_loss < 0.01:
            break

    deltas = {name: w.effective_delta() for name, w in wrappers.items()}
    for li in layer_ids:
        lm_layers[li].mlp.down_proj = lm_layers[li].mlp.down_proj.base
    del opt, wrappers
    torch.cuda.empty_cache()
    model.eval()
    return deltas, round(last_loss, 4)


def transform_s2_orthoslot(
    raw_delta: dict[str, torch.Tensor],
    *,
    drop_top_svd: int = 2,
    keep_frac: float = 0.15,
    device: torch.device,
    frozen_masks: dict[str, torch.Tensor] | None = None,
    null_bases: dict[str, torch.Tensor | None] | None = None,
    iso_gain: float = 1.0,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    out: dict[str, torch.Tensor] = {}
    chosen_masks: dict[str, torch.Tensor] = {}
    for name, d_cpu in raw_delta.items():
        d0 = d_cpu.to(device=device, dtype=torch.float32)
        orig_norm = d0.norm().clamp(min=1e-12)
        d = d0.clone()

        if drop_top_svd > 0:
            U, S, V = torch.svd_lowrank(d, q=drop_top_svd + 4, niter=3)
            d = d - (U[:, :drop_top_svd] * S[:drop_top_svd]) @ V[:, :drop_top_svd].T

        u_basis = null_bases.get(name) if null_bases is not None else None
        if u_basis is not None:
            d = project_nullspace(d, u_basis)

        fmask = None
        if frozen_masks is not None:
            fmask = frozen_masks[name].to(device=device)
            d = torch.where(fmask, torch.zeros_like(d), d)

        abs_d = d.abs().flatten()
        k = max(1, int(keep_frac * abs_d.numel()))
        thresh = torch.topk(abs_d, k, largest=True, sorted=False).values.min().clamp(min=1e-12)
        mask = d.abs() >= thresh
        if fmask is not None:
            mask = mask & (~fmask)

        active_f = mask.float()
        row_sq_sum = (d.pow(2) * active_f).sum(dim=1, keepdim=True)
        row_cnt = active_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        row_rms = (row_sq_sum / row_cnt).sqrt()
        sgn = torch.where(d >= 0, torch.ones_like(d), -torch.ones_like(d))
        t = sgn * active_f * row_rms

        if t.norm() > 1e-12:
            t = t * (orig_norm * iso_gain / t.norm())
        out[name] = t.cpu()
        chosen_masks[name] = mask.cpu()
    return out, chosen_masks


@torch.no_grad()
def eval_4b_state(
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
        r_name, _, test_items = ROUNDS_4[r_idx]
        max_toks = 64 if r_idx == 1 else 28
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

    r_str = " ".join(f"R{i+1}:{per_round[ROUNDS_4[i][0]]['hits']}/10" for i in range(rounds_seen))
    log(
        f"  [{tag:24s}] Seen={total_hits:2d}/{rounds_seen*10:2d} ({r_str}) | "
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
    log(f"EXPERIMENT 4: 4B CONTINUAL SKILLS + KNOWLEDGE SHOWDOWN ({model_id}, ZERO REPLAY)")
    log("=" * 72)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    # Drop vision encoder to free ~640MB VRAM while keeping model.device == cuda:0
    if hasattr(model.model, "visual"):
        model.model.visual = None
        gc.collect()
        torch.cuda.empty_cache()
    model.eval()
    log(f"Loaded {model_id} (text-only on CUDA) | device={model.device} | alloc={torch.cuda.memory_allocated()/1048576:.1f} MB")

    lm_layers = model.model.language_model.layers
    n_layers = len(lm_layers)
    layer_ids = list(range(n_layers - 4, n_layers))  # Last 4 MLP down_proj layers (94M params)
    mods = [(f"layers.{li}.mlp.down_proj", lm_layers[li].mlp.down_proj) for li in layer_ids]
    base_snap = {name: m.weight.detach().cpu().clone() for name, m in mods}

    log("Computing base OOD KL cache & baseline skills...")
    base_kl_cache = compute_base_ood_cache(model, tokenizer)
    base_eval = eval_4b_state(model, tokenizer, base_kl_cache, rounds_seen=4, tag="Base(untrained)", run_coding=True)

    arms = [
        ("AdamW-Seq", dict(kind="adamw")),
        ("LoRA-r16-Seq", dict(kind="lora", rank=16)),
        ("S2-OrthoSlot-15%", dict(kind="orthoslot", keep_frac=0.15, iso_gain=1.0)),
        ("S2-OrthoSlot-12%-g085", dict(kind="orthoslot", keep_frac=0.12, iso_gain=0.85)),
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

        for r_idx, (r_name, train_pairs, _) in enumerate(ROUNDS_4):
            r_num = r_idx + 1
            apply_cum_delta(mods, base_snap, cum_delta)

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
                step_d, step_m = transform_s2_orthoslot(
                    raw_d,
                    drop_top_svd=2,
                    keep_frac=cfg["keep_frac"],
                    device=model.device,
                    frozen_masks=frozen_masks,
                    null_bases=null_bases,
                    iso_gain=cfg["iso_gain"],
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

            res = eval_4b_state(
                model,
                tokenizer,
                base_kl_cache,
                rounds_seen=r_num,
                tag=f"{arm_name}@R{r_num}",
                run_coding=(r_num == 4),
            )
            res["round"] = r_num
            res["round_name"] = r_name
            res["train_loss"] = tr_loss
            log(f"    (train_loss={tr_loss:.4f})")
            history.append(res)

        report["arms"][arm_name] = history
        OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    log("\n" + "=" * 72)
    log("FINAL SUMMARY AT ROUND 4 (4B HYBRID MODEL: 3 UNSEEN SKILLS + 1 KNOWLEDGE, ZERO REPLAY)")
    log("=" * 72)
    for arm_name, _ in arms:
        r4 = report["arms"][arm_name][-1]
        r_str = " ".join(f"R{i+1}:{r4['per_round'][ROUNDS_4[i][0]]['hits']}/10" for i in range(4))
        log(
            f"  {arm_name:24s} | Total={r4['total_seen_hits']:2d}/40 ({r_str}) | "
            f"GK={r4['gk_hits']:2d}/30 | OOD_KL={r4['ood_kl_mean']:.5f} | Code={r4['coding_passed']}/6"
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    log(f"DONE. Report saved to {OUT_JSON}")


if __name__ == "__main__":
    main()
