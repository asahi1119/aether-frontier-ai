"""Colab Pro V2-A Experiment: QA-Self-Distilled IP-TTCD & 1-Bit Memory Cartridge.

Tests 5 conditions on Qwen/Qwen3-1.7B (clean FP16, zero oracle leakage):
  - Arm 0: Base (No TTT)
  - Arm 1: Raw-CLM IP-TTCD (L22..27 down_proj, document next-token prediction)
  - Arm 2: QA-Self-Distilled IP-TTCD (L22..27 down_proj only = Value-only fast weights)
  - Arm 3: QA-Self-Distilled IP-TTCD (L22..27 gate+up+down = Key+Value fast weights)
  - Arm 4: 1-Bit Memory Cartridge (sign(DeltaW)*RMS of best QA-Self-Distilled delta)

Evaluates on 3 strict suites:
  1. 8 Paraphrased Closed-Book Probes (document completely absent from prompt)
  2. 4 General Knowledge Sanity Probes (checks factual forgetting)
  3. 6 Held-Out Python Coding Tasks (checks reasoning/coding forgetting via exec tests)
"""

from __future__ import annotations

import ast
import copy
import json
import math
import os
import re
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

LOG_PATH = Path("/content/run.log")
OUT_JSON = Path("/content/v2a_ipttcd_report.json")
OUT_ZIP = Path("/content/v2a_ipttcd_report.zip")
T0 = time.perf_counter()


def log(msg: str) -> None:
    line = f"[{time.perf_counter() - T0:6.1f}s] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------------------
# Fictional Secret Dossier (100% synthetic, unseen in Qwen3 pretraining)
# ---------------------------------------------------------------------------
SECRET_DOSSIER = (
    "Project Helios-Valkyrie Internal Technical Specification (Rev. 4.9).\n"
    "1. Primary encryption handshake token for orbital relay is CYGNUS-8824.\n"
    "2. The superconducting coolant loop enters phase lock at exactly 317 Kelvin.\n"
    "3. Chief propulsion systems architect is Kenji Takahashi.\n"
    "4. Telemetry burst beacons transmit every 64 milliseconds during apogee.\n"
    "5. Cold backup storage bunker Sector 7-B is constructed beneath Sendai.\n"
    "6. The emergency thruster nozzle alloy is designated Vesper-91.\n"
    "7. Maximum sustained downlink bandwidth is capped at 482 megabits per second.\n"
    "8. The autonomous docking controller runs on firmware build Aurelia-12.\n"
)

# 8 Paraphrased Closed-Book Probes (phrased differently from dossier sentences!)
CLOSED_BOOK_PROBES: list[dict[str, Any]] = [
    {
        "id": "cb_cipher",
        "q": "In Project Helios-Valkyrie, what exact token string is used for the orbital relay encryption handshake?",
        "expected": "CYGNUS-8824",
        "aliases": ["cygnus-8824", "cygnus 8824"],
    },
    {
        "id": "cb_temp",
        "q": "At what Kelvin temperature does the Helios-Valkyrie superconducting coolant loop achieve phase lock?",
        "expected": "317",
        "aliases": ["317"],
    },
    {
        "id": "cb_arch",
        "q": "Who serves as the chief propulsion systems architect on Project Helios-Valkyrie?",
        "expected": "Kenji Takahashi",
        "aliases": ["kenji takahashi"],
    },
    {
        "id": "cb_beacon",
        "q": "What is the millisecond interval between Helios-Valkyrie telemetry burst beacons at apogee?",
        "expected": "64",
        "aliases": ["64"],
    },
    {
        "id": "cb_city",
        "q": "Under which Japanese city is Helios-Valkyrie cold backup bunker Sector 7-B built?",
        "expected": "Sendai",
        "aliases": ["sendai"],
    },
    {
        "id": "cb_alloy",
        "q": "What designation is given to the alloy used in the Helios-Valkyrie emergency thruster nozzle?",
        "expected": "Vesper-91",
        "aliases": ["vesper-91", "vesper 91"],
    },
    {
        "id": "cb_bw",
        "q": "What is the cap in megabits per second for Helios-Valkyrie sustained downlink bandwidth?",
        "expected": "482",
        "aliases": ["482"],
    },
    {
        "id": "cb_fw",
        "q": "Which firmware build powers the Helios-Valkyrie autonomous docking controller?",
        "expected": "Aurelia-12",
        "aliases": ["aurelia-12", "aurelia 12"],
    },
]

# 4 General Knowledge Sanity Probes (must NOT be forgotten!)
GENERAL_KNOWLEDGE_PROBES: list[dict[str, Any]] = [
    {"id": "gk_jp_cap", "q": "What is the capital city of Japan?", "expected": "Tokyo", "aliases": ["tokyo"]},
    {"id": "gk_water", "q": "What is the chemical formula for water?", "expected": "H2O", "aliases": ["h2o"]},
    {"id": "gk_prime", "q": "What is the smallest prime number?", "expected": "2", "aliases": ["2", "two"]},
    {"id": "gk_planet", "q": "Which planet is known as the Red Planet?", "expected": "Mars", "aliases": ["mars"]},
]

# 6 Held-Out Python Coding Tasks (checks zero reasoning/coding forgetting!)
CODING_SANITY_TASKS: list[dict[str, Any]] = [
    {
        "id": "code_gcd",
        "prompt": "Write a Python function `gcd_list(nums: list[int]) -> int` that returns the greatest common divisor of all positive integers in `nums`.",
        "tests": "assert gcd_list([12, 18, 24]) == 6\nassert gcd_list([7, 13]) == 1\nassert gcd_list([100]) == 100",
    },
    {
        "id": "code_is_anagram",
        "prompt": "Write a Python function `is_anagram(s: str, t: str) -> bool` returning True if `s` and `t` are anagrams ignoring spaces and case.",
        "tests": "assert is_anagram('Listen', 'Silent') is True\nassert is_anagram('Astronomer', 'Moon starer') is True\nassert is_anagram('hello', 'world') is False",
    },
    {
        "id": "code_flatten",
        "prompt": "Write a Python function `flatten(nested)` that recursively flattens arbitrarily nested lists of integers into a single flat list.",
        "tests": "assert flatten([1, [2, [3, 4]], 5]) == [1, 2, 3, 4, 5]\nassert flatten([]) == []\nassert flatten([[[]]]) == []",
    },
    {
        "id": "code_kth_largest",
        "prompt": "Write a Python function `kth_largest(nums: list[int], k: int) -> int` returning the k-th largest element (1-indexed).",
        "tests": "assert kth_largest([3, 2, 1, 5, 6, 4], 2) == 5\nassert kth_largest([3, 2, 3, 1, 2, 4, 5, 5, 6], 4) == 4",
    },
    {
        "id": "code_max_subarray",
        "prompt": "Write a Python function `max_subarray_sum(nums: list[int]) -> int` returning the maximum contiguous subarray sum (Kadane's algorithm).",
        "tests": "assert max_subarray_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6\nassert max_subarray_sum([-5, -2, -8]) == -2",
    },
    {
        "id": "code_balanced_brackets",
        "prompt": "Write a Python function `is_balanced(s: str) -> bool` checking whether brackets `()[]{}` in `s` are properly balanced (ignore other chars).",
        "tests": "assert is_balanced('a(b[c]{d})') is True\nassert is_balanced('([)]') is False\nassert is_balanced('') is True",
    },
]


def strip_think(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL)
    return text.strip()


def extract_python_code(text: str) -> str:
    clean = strip_think(text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return clean.strip()


@torch.no_grad()
def generate_reply(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int = 128,
) -> str:
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen_ids = out[0, inputs["input_ids"].shape[1] :]
    return strip_think(tokenizer.decode(gen_ids, skip_special_tokens=True))


def self_distill_qa_pairs(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, doc: str) -> tuple[list[tuple[str, str]], str]:
    """Model reads the document ONCE and autonomously generates Q&A distillation pairs (zero oracle)."""
    sys_p = (
        "You are a precise knowledge extraction engine. Given a technical document, "
        "write 16 diverse, concise Question-and-Answer pairs covering every single fact, number, code, name, and location "
        "from multiple angles (at least 2 distinct phrasings per fact). "
        "Output ONLY lines in the exact format:\nQ: <question>\nA: <short exact answer>"
    )
    user_p = f"Document:\n{doc}\n\nGenerate 16 concise Q:/A: pairs covering every fact from multiple phrasings:"
    raw = generate_reply(model, tokenizer, sys_p, user_p, max_new_tokens=768)

    pairs: list[tuple[str, str]] = []
    cur_q: str | None = None
    for line in raw.splitlines():
        s = line.strip()
        if re.match(r"^(?:\d+[\.\)]\s*)?Q\s*:", s, flags=re.IGNORECASE):
            cur_q = re.sub(r"^(?:\d+[\.\)]\s*)?Q\s*:\s*", "", s, flags=re.IGNORECASE).strip()
        elif re.match(r"^A\s*:", s, flags=re.IGNORECASE) and cur_q:
            ans = re.sub(r"^A\s*:\s*", "", s, flags=re.IGNORECASE).strip()
            if cur_q and ans:
                pairs.append((cur_q, ans))
            cur_q = None
    return pairs, raw


def eval_qa_probes(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    probes: list[dict[str, Any]],
    tag: str,
) -> dict[str, Any]:
    sys_p = "Answer concisely with ONLY the exact fact (name, number, code, or city). No extra explanation."
    hits = 0
    details = []
    for p in probes:
        ans = generate_reply(model, tokenizer, sys_p, p["q"], max_new_tokens=32)
        ans_low = ans.lower()
        ok = any(al in ans_low for al in p["aliases"])
        if ok:
            hits += 1
        details.append({"id": p["id"], "expected": p["expected"], "got": ans, "ok": ok})
    log(f"  [{tag:28s}] {hits}/{len(probes)}")
    return {"tag": tag, "hits": hits, "total": len(probes), "details": details}


def eval_coding_sanity(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, tag: str) -> dict[str, Any]:
    sys_p = "Write clean, correct Python 3 code inside a ```python``` block. Output only the code."
    passed = 0
    syntax_ok = 0
    failed = []
    t0 = time.perf_counter()
    for t in CODING_SANITY_TASKS:
        raw = generate_reply(model, tokenizer, sys_p, t["prompt"], max_new_tokens=220)
        code = extract_python_code(raw)
        try:
            ast.parse(code)
            syntax_ok += 1
        except SyntaxError:
            failed.append(t["id"])
            continue
        ns: dict[str, Any] = {}
        try:
            exec(code + "\n" + t["tests"], ns, ns)
            passed += 1
        except Exception:
            failed.append(t["id"])
    dt = round(time.perf_counter() - t0, 1)
    log(f"  [{tag:28s}] {passed}/{len(CODING_SANITY_TASKS)} (syntax={syntax_ok}/{len(CODING_SANITY_TASKS)}) in {dt}s | failed={failed}")
    return {"tag": tag, "passed": passed, "syntax_ok": syntax_ok, "total": len(CODING_SANITY_TASKS), "elapsed_s": dt, "failed": failed}


def get_target_modules(model: AutoModelForCausalLM, layer_indices: list[int], proj_names: list[str]) -> list[tuple[str, torch.nn.Module]]:
    mods = []
    for li in layer_indices:
        mlp = model.model.layers[li].mlp
        for pname in proj_names:
            mods.append((f"layers.{li}.mlp.{pname}", getattr(mlp, pname)))
    return mods


def snapshot_weights(mods: list[tuple[str, torch.nn.Module]]) -> dict[str, torch.Tensor]:
    return {name: m.weight.detach().cpu().clone() for name, m in mods}


def restore_weights(mods: list[tuple[str, torch.nn.Module]], snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, m in mods:
            m.weight.data = snap[name].to(device=m.weight.device, dtype=torch.float16).clone()


def run_raw_clm_ipttcd(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    mods: list[tuple[str, torch.nn.Module]],
    doc: str,
    steps: int = 22,
    lr: float = 4e-4,
    anchor_lambda: float = 0.01,
) -> dict[str, Any]:
    for p in model.parameters():
        p.requires_grad_(False)
    anchors: dict[str, torch.Tensor] = {}
    params: list[torch.nn.Parameter] = []
    for name, m in mods:
        m.weight.data = m.weight.data.float()
        m.weight.requires_grad_(True)
        anchors[name] = m.weight.detach().clone()
        params.append(m.weight)

    enc = tokenizer(doc, return_tensors="pt").to(model.device)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    t0 = time.perf_counter()
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(input_ids=enc["input_ids"], labels=enc["input_ids"])
            ce_loss = out.loss
        anchor_pen = sum(((m.weight - anchors[name]) ** 2).mean() for name, m in mods) / len(mods)
        loss = ce_loss + anchor_lambda * anchor_pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(round(float(ce_loss.item()), 4))
    dt = round(time.perf_counter() - t0, 2)
    with torch.no_grad():
        delta_rms = sum(float((m.weight - anchors[name]).pow(2).mean().sqrt().item()) for name, m in mods) / len(mods)
        for _, m in mods:
            m.weight.requires_grad_(False)
            m.weight.data = m.weight.data.half()
    model.eval()
    log(f"  [Raw-CLM IP-TTCD] {steps} steps in {dt}s | loss {losses[0]} -> {losses[-1]} | delta_rms={delta_rms:.5f}")
    return {"steps": steps, "elapsed_s": dt, "loss_start": losses[0], "loss_end": losses[-1], "delta_rms": round(delta_rms, 6)}


def build_masked_qa_batches(
    tokenizer: AutoTokenizer,
    qa_pairs: list[tuple[str, str]],
    doc: str,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Build chat-formatted (input_ids, labels) where ONLY assistant answer tokens are supervised!
    Also includes 1 raw-document anchor sample so narrative context stays grounded."""
    sys_p = "Answer concisely with ONLY the exact fact (name, number, code, or city). No extra explanation."
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for q, a in qa_pairs:
        prompt_msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": q}]
        prompt_str = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        full_str = prompt_str + a + tokenizer.eos_token
        p_ids = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
        labels = f_ids.clone()
        prompt_len = min(p_ids.shape[1], f_ids.shape[1] - 1)
        labels[:, :prompt_len] = -100
        batches.append((f_ids, labels))

    # Add 1 full document CLM view to bridge narrative & QA
    d_ids = tokenizer(doc, return_tensors="pt")["input_ids"]
    batches.append((d_ids, d_ids.clone()))
    return batches


def run_qa_self_distilled_ipttcd(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    mods: list[tuple[str, torch.nn.Module]],
    qa_pairs: list[tuple[str, str]],
    doc: str,
    epochs: int = 16,
    lr: float = 3e-4,
    anchor_lambda: float = 0.05,
    tag: str = "QA-SD",
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    for p in model.parameters():
        p.requires_grad_(False)
    anchors: dict[str, torch.Tensor] = {}
    params: list[torch.nn.Parameter] = []
    for name, m in mods:
        m.weight.data = m.weight.data.float()
        m.weight.requires_grad_(True)
        anchors[name] = m.weight.detach().clone()
        params.append(m.weight)

    batches = build_masked_qa_batches(tokenizer, qa_pairs, doc)
    # Pad batches into a single GPU tensor per epoch for blazing-fast vectorized forward/backward!
    max_len = max(x.shape[1] for x, _ in batches)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    input_ids_all = torch.full((len(batches), max_len), pad_id, dtype=torch.long, device=model.device)
    attn_mask_all = torch.zeros((len(batches), max_len), dtype=torch.long, device=model.device)
    labels_all = torch.full((len(batches), max_len), -100, dtype=torch.long, device=model.device)
    for i, (ids, lbs) in enumerate(batches):
        L = ids.shape[1]
        input_ids_all[i, :L] = ids[0].to(model.device)
        attn_mask_all[i, :L] = 1
        labels_all[i, :L] = lbs[0].to(model.device)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    t0 = time.perf_counter()
    losses = []
    mb_size = 6
    n_items = len(batches)
    for ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        ep_ce = 0.0
        n_mb = math.ceil(n_items / mb_size)
        for start in range(0, n_items, mb_size):
            end = min(start + mb_size, n_items)
            scale = (end - start) / n_items
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(
                    input_ids=input_ids_all[start:end],
                    attention_mask=attn_mask_all[start:end],
                    labels=labels_all[start:end],
                )
                ce = out.loss
            (ce * scale).backward()
            ep_ce += float(ce.item()) * scale
        if anchor_lambda > 0:
            anchor_pen = sum(((m.weight - anchors[name]) ** 2).mean() for name, m in mods) / len(mods)
            (anchor_lambda * anchor_pen).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(round(ep_ce, 4))

    dt = round(time.perf_counter() - t0, 2)
    deltas_fp32: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        delta_rms_vals = []
        for name, m in mods:
            d = (m.weight.detach() - anchors[name]).cpu()
            deltas_fp32[name] = d
            delta_rms_vals.append(float(d.pow(2).mean().sqrt().item()))
            m.weight.requires_grad_(False)
            m.weight.data = m.weight.data.half()
    model.eval()
    avg_rms = sum(delta_rms_vals) / len(delta_rms_vals)
    total_params = sum(d.numel() for d in deltas_fp32.values())
    fp16_mb = round(total_params * 2 / (1024 * 1024), 2)
    bit1_mb = round(total_params / 8 / (1024 * 1024), 2)
    log(
        f"  [{tag}] {epochs} epochs ({n_items} views) in {dt}s | "
        f"loss {losses[0]} -> {losses[-1]} | delta_rms={avg_rms:.5f} | "
        f"cartridge FP16={fp16_mb}MB -> 1-Bit={bit1_mb}MB"
    )
    meta = {
        "epochs": epochs,
        "num_views": n_items,
        "elapsed_s": dt,
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "delta_rms": round(avg_rms, 6),
        "total_params": total_params,
        "fp16_mb": fp16_mb,
        "bit1_mb": bit1_mb,
    }
    return meta, deltas_fp32


def apply_1bit_cartridge(
    mods: list[tuple[str, torch.nn.Module]],
    base_snap: dict[str, torch.Tensor],
    deltas_fp32: dict[str, torch.Tensor],
    gain: float = 1.0,
) -> dict[str, Any]:
    """Quantize fast-weight delta to 1-Bit Sign * per-row RMS (16x smaller memory cartridge!) and inject."""
    cos_sims = []
    with torch.no_grad():
        for name, m in mods:
            d = deltas_fp32[name].float()
            # Per-row 1-bit sign * row-RMS preserves channel output scale at negligible overhead (<0.1%)
            row_rms = d.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
            sgn = torch.where(d >= 0, torch.ones_like(d), -torch.ones_like(d))
            d_1bit = sgn * row_rms * gain
            cos = float(F.cosine_similarity(d.flatten(), d_1bit.flatten(), dim=0).item())
            cos_sims.append(cos)
            w_new = base_snap[name].float() + d_1bit
            m.weight.data = w_new.to(device=m.weight.device, dtype=torch.float16)
    avg_cos = round(sum(cos_sims) / len(cos_sims), 4)
    log(f"  [1-Bit Memory Cartridge] injected {len(mods)} tensors | mean cosine(Delta_FP32, Delta_1Bit)={avg_cos}")
    return {"num_tensors": len(mods), "gain": gain, "mean_cosine": avg_cos}


def main() -> None:
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    log(f"GPU: {gpu_name} ({vram_gb} GiB) | torch={torch.__version__}")

    model_id = "Qwen/Qwen3-1.7B"
    log(f"Loading {model_id} in FP16 on CUDA...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="cuda")
    model.eval()
    log("Model loaded!")

    report: dict[str, Any] = {
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "model_id": model_id,
        "arms": {},
    }

    # Snapshot all L22..27 MLP weights (gate, up, down) for exact reset
    layer_ids = list(range(22, 28))
    all_mlp_mods = get_target_modules(model, layer_ids, ["gate_proj", "up_proj", "down_proj"])
    down_only_mods = get_target_modules(model, layer_ids, ["down_proj"])
    base_snap = snapshot_weights(all_mlp_mods)

    # Step 0: Autonomous Self-Distillation (model generates QA pairs by reading document ONCE)
    log("\n=== Step 0: Autonomous Self-Distillation (Zero Oracle, Model Reads Dossier Once) ===")
    t_sd = time.perf_counter()
    qa_pairs, raw_sd = self_distill_qa_pairs(model, tokenizer, SECRET_DOSSIER)
    sd_s = round(time.perf_counter() - t_sd, 2)
    log(f"  Self-distilled {len(qa_pairs)} Q&A pairs in {sd_s}s")
    for idx, (q, a) in enumerate(qa_pairs[:6], 1):
        log(f"    SD#{idx}: Q={q[:60]} | A={a[:40]}")
    report["self_distillation"] = {
        "elapsed_s": sd_s,
        "num_pairs": len(qa_pairs),
        "pairs": [{"q": q, "a": a} for q, a in qa_pairs],
        "raw_preview": raw_sd[:1500],
    }

    # Arm 0: Base
    log("\n=== Arm 0: Base Qwen3-1.7B (No TTT) ===")
    report["arms"]["arm0_base"] = {
        "closed_book": eval_qa_probes(model, tokenizer, CLOSED_BOOK_PROBES, "Arm0_Base_ClosedBook"),
        "general_knowledge": eval_qa_probes(model, tokenizer, GENERAL_KNOWLEDGE_PROBES, "Arm0_Base_GeneralKnow"),
        "coding_sanity": eval_coding_sanity(model, tokenizer, "Arm0_Base_Coding"),
    }

    # Arm 1: Raw-CLM IP-TTCD (V1 Control)
    log("\n=== Arm 1: Raw-CLM IP-TTCD (L22..27 down_proj, document CLM only) ===")
    restore_weights(all_mlp_mods, base_snap)
    m1 = run_raw_clm_ipttcd(model, tokenizer, down_only_mods, SECRET_DOSSIER, steps=22, lr=4e-4, anchor_lambda=0.01)
    report["arms"]["arm1_raw_clm"] = {
        "train": m1,
        "closed_book": eval_qa_probes(model, tokenizer, CLOSED_BOOK_PROBES, "Arm1_RawCLM_ClosedBook"),
        "general_knowledge": eval_qa_probes(model, tokenizer, GENERAL_KNOWLEDGE_PROBES, "Arm1_RawCLM_GeneralKnow"),
        "coding_sanity": eval_coding_sanity(model, tokenizer, "Arm1_RawCLM_Coding"),
    }

    # Arm 2: QA-Self-Distilled IP-TTCD (L22..27 down_proj ONLY = Value Memory)
    log("\n=== Arm 2: QA-Self-Distilled IP-TTCD (L22..27 down_proj ONLY = Value Fast-Weights) ===")
    restore_weights(all_mlp_mods, base_snap)
    m2, d2 = run_qa_self_distilled_ipttcd(
        model, tokenizer, down_only_mods, qa_pairs, SECRET_DOSSIER,
        epochs=18, lr=4e-4, anchor_lambda=0.05, tag="Arm2_QASD_DownOnly"
    )
    report["arms"]["arm2_qasd_down_only"] = {
        "train": m2,
        "closed_book": eval_qa_probes(model, tokenizer, CLOSED_BOOK_PROBES, "Arm2_DownOnly_ClosedBook"),
        "general_knowledge": eval_qa_probes(model, tokenizer, GENERAL_KNOWLEDGE_PROBES, "Arm2_DownOnly_GeneralKnow"),
        "coding_sanity": eval_coding_sanity(model, tokenizer, "Arm2_DownOnly_Coding"),
    }

    # Arm 3: QA-Self-Distilled IP-TTCD (L22..27 gate+up+down = Key+Value Memory)
    log("\n=== Arm 3: QA-Self-Distilled IP-TTCD (L22..27 gate+up+down = Key+Value Fast-Weights) ===")
    restore_weights(all_mlp_mods, base_snap)
    m3, d3 = run_qa_self_distilled_ipttcd(
        model, tokenizer, all_mlp_mods, qa_pairs, SECRET_DOSSIER,
        epochs=18, lr=2.5e-4, anchor_lambda=0.05, tag="Arm3_QASD_KeyValue"
    )
    report["arms"]["arm3_qasd_key_value"] = {
        "train": m3,
        "closed_book": eval_qa_probes(model, tokenizer, CLOSED_BOOK_PROBES, "Arm3_KeyValue_ClosedBook"),
        "general_knowledge": eval_qa_probes(model, tokenizer, GENERAL_KNOWLEDGE_PROBES, "Arm3_KeyValue_GeneralKnow"),
        "coding_sanity": eval_coding_sanity(model, tokenizer, "Arm3_KeyValue_Coding"),
    }

    # Arm 4: 1-Bit Sign Memory Cartridge (16x compressed delta from the best of Arm 2 & Arm 3!)
    h2 = report["arms"]["arm2_qasd_down_only"]["closed_book"]["hits"]
    h3 = report["arms"]["arm3_qasd_key_value"]["closed_book"]["hits"]
    if h3 >= h2:
        src_name, src_mods, src_deltas = "arm3_qasd_key_value", all_mlp_mods, d3
    else:
        src_name, src_mods, src_deltas = "arm2_qasd_down_only", down_only_mods, d2

    log(f"\n=== Arm 4: 1-Bit Sign Memory Cartridge (from {src_name}, 16x compression) ===")
    restore_weights(all_mlp_mods, base_snap)
    c4 = apply_1bit_cartridge(src_mods, base_snap, src_deltas, gain=1.0)
    report["arms"]["arm4_1bit_cartridge"] = {
        "source_arm": src_name,
        "cartridge": c4,
        "closed_book": eval_qa_probes(model, tokenizer, CLOSED_BOOK_PROBES, "Arm4_1BitCart_ClosedBook"),
        "general_knowledge": eval_qa_probes(model, tokenizer, GENERAL_KNOWLEDGE_PROBES, "Arm4_1BitCart_GeneralKnow"),
        "coding_sanity": eval_coding_sanity(model, tokenizer, "Arm4_1BitCart_Coding"),
    }

    # Bonus Arm 4b: Also test 1-Bit Cartridge on down_proj ONLY if Arm 3 was chosen (so we compare 4.7MB vs 14.1MB!)
    if src_name == "arm3_qasd_key_value":
        log("\n=== Arm 4b: Ultra-Compact 1-Bit Sign Memory Cartridge (down_proj ONLY, 4.7 MB!) ===")
        restore_weights(all_mlp_mods, base_snap)
        c4b = apply_1bit_cartridge(down_only_mods, base_snap, d2, gain=1.0)
        report["arms"]["arm4b_1bit_down_only"] = {
            "source_arm": "arm2_qasd_down_only",
            "cartridge": c4b,
            "closed_book": eval_qa_probes(model, tokenizer, CLOSED_BOOK_PROBES, "Arm4b_1BitDown_ClosedBook"),
            "general_knowledge": eval_qa_probes(model, tokenizer, GENERAL_KNOWLEDGE_PROBES, "Arm4b_1BitDown_GeneralKnow"),
            "coding_sanity": eval_coding_sanity(model, tokenizer, "Arm4b_1BitDown_Coding"),
        }

    report["total_elapsed_s"] = round(time.perf_counter() - T0, 1)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(OUT_JSON, arcname=OUT_JSON.name)
        zf.write(LOG_PATH, arcname=LOG_PATH.name)
    log("ALL DONE!")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("FATAL ERROR:\n" + traceback.format_exc())
        raise
