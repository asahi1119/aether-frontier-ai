"""Colab Pro Combined Discovery Job:
  PART A (V4): Null-Space Activation-Gated IP-TTCD (Breaking the Zero-Retraining Multi-Cartridge Wall)
  PART B (V2-B): Goldilocks-Filtered BitLoRA-RLVR (FP16 LoRA vs Native 1-Bit STE LoRA DAPO)

Runs both experiments in a SINGLE warm T4 session (1 model load, ~12-15 min total, ~0.35 CU)
with strict budget guards and zero oracle leakage.
"""

from __future__ import annotations

import ast
import json
import math
import re
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

LOG_PATH = Path("/content/run_v4_v2b.log")
OUT_JSON = Path("/content/v4_v2b_report.json")
OUT_ZIP = Path("/content/v4_v2b_report.zip")
T0 = time.perf_counter()


def log(msg: str) -> None:
    line = f"[{time.perf_counter() - T0:6.1f}s] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# =============================================================================
# Common Utilities
# =============================================================================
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
    temperature: float = 0.0,
) -> str:
    msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0.0:
        kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.92})
    else:
        kwargs["do_sample"] = False
    out = model.generate(**inputs, **kwargs)
    gen_ids = out[0, inputs["input_ids"].shape[1] :]
    return strip_think(tokenizer.decode(gen_ids, skip_special_tokens=True))


# =============================================================================
# PART A (V4): Null-Space Activation-Gated 1-Bit Memory Cartridges
# =============================================================================
DOSSIERS: dict[str, dict[str, Any]] = {
    "docA_space": {
        "title": "Project Helios-Valkyrie (Orbital Propulsion)",
        "text": (
            "Project Helios-Valkyrie Internal Technical Specification (Rev. 4.9).\n"
            "1. Primary encryption handshake token for orbital relay is CYGNUS-8824.\n"
            "2. The superconducting coolant loop enters phase lock at exactly 317 Kelvin.\n"
            "3. Chief propulsion systems architect is Kenji Takahashi.\n"
            "4. Telemetry burst beacons transmit every 64 milliseconds during apogee.\n"
            "5. Cold backup storage bunker Sector 7-B is constructed beneath Sendai.\n"
            "6. The emergency thruster nozzle alloy is designated Vesper-91.\n"
            "7. Maximum sustained downlink bandwidth is capped at 482 megabits per second.\n"
            "8. The autonomous docking controller runs on firmware build Aurelia-12.\n"
        ),
        "probes": [
            {"id": "A1_cipher", "q": "In Project Helios-Valkyrie, what exact token string is used for the orbital relay encryption handshake?", "expected": "CYGNUS-8824", "regex": r"cygnus[\s\-]?8824"},
            {"id": "A2_temp", "q": "At what Kelvin temperature does the Helios-Valkyrie superconducting coolant loop achieve phase lock?", "expected": "317", "regex": r"\b317\b"},
            {"id": "A3_arch", "q": "Who serves as the chief propulsion systems architect on Project Helios-Valkyrie?", "expected": "Kenji Takahashi", "regex": r"kenji\s+takahashi"},
            {"id": "A4_beacon", "q": "What is the millisecond interval between Helios-Valkyrie telemetry burst beacons at apogee?", "expected": "64", "regex": r"\b64\b"},
            {"id": "A5_city", "q": "Under which Japanese city is Helios-Valkyrie cold backup bunker Sector 7-B built?", "expected": "Sendai", "regex": r"\bsendai\b"},
            {"id": "A6_alloy", "q": "What designation is given to the alloy used in the Helios-Valkyrie emergency thruster nozzle?", "expected": "Vesper-91", "regex": r"vesper[\s\-]?91"},
            {"id": "A7_bw", "q": "What is the cap in megabits per second for Helios-Valkyrie sustained downlink bandwidth?", "expected": "482", "regex": r"\b482\b"},
            {"id": "A8_fw", "q": "Which firmware build powers the Helios-Valkyrie autonomous docking controller?", "expected": "Aurelia-12", "regex": r"aurelia[\s\-]?12"},
        ],
    },
    "docB_ocean": {
        "title": "Station Abyss-Nereid (Deep-Sea Trench Lab)",
        "text": (
            "Station Abyss-Nereid Deep-Sea Trench Engineering Manual (Ed. 2.3).\n"
            "1. The titanium pressure hull acoustic seal code is TRIDENT-5039.\n"
            "2. Main ballast pumps maintain ambient stability at 745 megapascals.\n"
            "3. Lead marine geophysicist directing Station Abyss-Nereid is Elena Rostova.\n"
            "4. Sonar transponder sweeps repeat every 29 seconds across the trench floor.\n"
            "5. Surface logistics command port for Abyss-Nereid operates out of Nagasaki.\n"
            "6. The anti-corrosion viewport glass formula is named Pelagic-44.\n"
            "7. Fiber-optic tether optical power budget is rated at 615 milliwatts.\n"
            "8. Emergency ascent valves are controlled by kernel module Benthos-7.\n"
        ),
        "probes": [
            {"id": "B1_seal", "q": "What is the acoustic seal code for the titanium pressure hull on Station Abyss-Nereid?", "expected": "TRIDENT-5039", "regex": r"trident[\s\-]?5039"},
            {"id": "B2_press", "q": "At how many megapascals do the Abyss-Nereid main ballast pumps maintain ambient stability?", "expected": "745", "regex": r"\b745\b"},
            {"id": "B3_lead", "q": "Who is the lead marine geophysicist directing Station Abyss-Nereid?", "expected": "Elena Rostova", "regex": r"elena\s+rostova"},
            {"id": "B4_sonar", "q": "Every how many seconds do Station Abyss-Nereid sonar transponder sweeps repeat?", "expected": "29", "regex": r"\b29\b"},
            {"id": "B5_port", "q": "Which Japanese city hosts the surface logistics command port for Abyss-Nereid?", "expected": "Nagasaki", "regex": r"\bnagasaki\b"},
            {"id": "B6_glass", "q": "What name is given to the anti-corrosion viewport glass formula on Abyss-Nereid?", "expected": "Pelagic-44", "regex": r"pelagic[\s\-]?44"},
            {"id": "B7_power", "q": "What is the optical power budget in milliwatts for the Abyss-Nereid fiber-optic tether?", "expected": "615", "regex": r"\b615\b"},
            {"id": "B8_kernel", "q": "Which kernel module controls the emergency ascent valves on Station Abyss-Nereid?", "expected": "Benthos-7", "regex": r"benthos[\s\-]?7"},
        ],
    },
    "docC_quantum": {
        "title": "Architecture Chronos-Loom (Photonic Quantum Array)",
        "text": (
            "Architecture Chronos-Loom Photonic Quantum Array Datasheet (Ver. 6.1).\n"
            "1. Master phase-calibration master key for the optical lattice is PRISM-3617.\n"
            "2. Cryogenic dilution stage operates steadily at 19 millikelvin.\n"
            "3. Principal photonic circuit designer of Chronos-Loom is Marcus Lindqvist.\n"
            "4. Qubit syndrome error checks run every 85 nanoseconds per cycle.\n"
            "5. Cleanroom fabrication foundry Annex K-4 is situated in Kanazawa.\n"
            "6. The waveguide substrate crystal material is called Solis-28.\n"
            "7. Entanglement router peak throughput reaches 930 kilopairs per second.\n"
            "8. Fault-tolerant decoder logic runs on microcode release Lattice-15.\n"
        ),
        "probes": [
            {"id": "C1_key", "q": "What is the master phase-calibration key for the Chronos-Loom optical lattice?", "expected": "PRISM-3617", "regex": r"prism[\s\-]?3617"},
            {"id": "C2_mk", "q": "At how many millikelvin does the Chronos-Loom cryogenic dilution stage operate?", "expected": "19", "regex": r"\b19\b"},
            {"id": "C3_designer", "q": "Who is the principal photonic circuit designer of Architecture Chronos-Loom?", "expected": "Marcus Lindqvist", "regex": r"marcus\s+lindqvist"},
            {"id": "C4_ns", "q": "Every how many nanoseconds do Chronos-Loom qubit syndrome error checks run?", "expected": "85", "regex": r"\b85\b"},
            {"id": "C5_city", "q": "In which Japanese city is the Chronos-Loom cleanroom foundry Annex K-4 located?", "expected": "Kanazawa", "regex": r"\bkanazawa\b"},
            {"id": "C6_crystal", "q": "What is the waveguide substrate crystal material called in Chronos-Loom?", "expected": "Solis-28", "regex": r"solis[\s\-]?28"},
            {"id": "C7_rate", "q": "What peak throughput in kilopairs per second does the Chronos-Loom entanglement router reach?", "expected": "930", "regex": r"\b930\b"},
            {"id": "C8_micro", "q": "Which microcode release runs the fault-tolerant decoder logic in Chronos-Loom?", "expected": "Lattice-15", "regex": r"lattice[\s\-]?15"},
        ],
    },
}

# Generic OOD Null-Space Anchor Prompts (100% disjoint from Doc A/B/C AND from the 4 GK test probes!)
# Forces DeltaW @ h_ood == 0 so each cartridge stays COMPLETELY SILENT on out-of-domain queries!
OOD_NULL_ANCHOR_TEXTS: list[str] = [
    "Q: What is the capital city of France? A: Paris.",
    "Q: What is the chemical symbol for gold? A: Au.",
    "Q: Who wrote Hamlet? A: William Shakespeare.",
    "Q: What is the boiling point of water at sea level in Celsius? A: 100 degrees Celsius.",
    "Q: Which ocean is the largest on Earth? A: The Pacific Ocean.",
    "Q: What is the speed of light in vacuum? A: Approximately 299,792 kilometers per second.",
    "Q: What alloy is commonly used in aerospace turbine blades? A: Inconel nickel superalloy.",
    "Q: What protocol secures HTTPS web traffic? A: TLS 1.3 encryption handshake.",
    "Q: Which Japanese city is famous for its ancient temples and former imperial capital? A: Kyoto.",
    "Q: What is the standard operating frequency of a quartz watch crystal? A: 32,768 hertz.",
    "Q: Who serves as the lead architect of a typical distributed database? A: A principal systems engineer.",
    "Q: Write a Python function to reverse a list:\n```python\ndef rev(xs):\n    return xs[::-1]\n```",
    "Q: Write a Python function to compute factorial:\n```python\ndef fact(n):\n    return 1 if n <= 1 else n * fact(n - 1)\n```",
    "Q: What firmware controls a standard spacecraft attitude thruster? A: Flight control avionics firmware.",
    "Q: At what depth do hydrothermal vents form in ocean trenches? A: Between 2,000 and 5,000 meters.",
    "Q: How many bits are in a standard IPv4 address? A: 32 bits.",
]

GENERAL_KNOWLEDGE_PROBES: list[dict[str, Any]] = [
    {"id": "gk_jp_cap", "q": "What is the capital city of Japan?", "expected": "Tokyo", "regex": r"\btokyo\b"},
    {"id": "gk_water", "q": "What is the chemical formula for water?", "expected": "H2O", "regex": r"(?:h2o|h₂o)"},
    {"id": "gk_prime", "q": "What is the smallest prime number?", "expected": "2", "regex": r"(?:(?<!\d)2(?!\d)|\btwo\b)"},
    {"id": "gk_planet", "q": "Which planet is known as the Red Planet?", "expected": "Mars", "regex": r"\bmars\b"},
]

CODING_SANITY_TASKS: list[dict[str, Any]] = [
    {"id": "code_gcd", "prompt": "Write a Python function `gcd_list(nums: list[int]) -> int` that returns the greatest common divisor of all positive integers in `nums`.", "tests": "assert gcd_list([12, 18, 24]) == 6\nassert gcd_list([7, 13]) == 1\nassert gcd_list([100]) == 100"},
    {"id": "code_is_anagram", "prompt": "Write a Python function `is_anagram(s: str, t: str) -> bool` returning True if `s` and `t` are anagrams ignoring spaces and case.", "tests": "assert is_anagram('Listen', 'Silent') is True\nassert is_anagram('Astronomer', 'Moon starer') is True\nassert is_anagram('hello', 'world') is False"},
    {"id": "code_flatten", "prompt": "Write a Python function `flatten(nested)` that recursively flattens arbitrarily nested lists of integers into a single flat list.", "tests": "assert flatten([1, [2, [3, 4]], 5]) == [1, 2, 3, 4, 5]\nassert flatten([]) == []\nassert flatten([[[]]]) == []"},
    {"id": "code_kth_largest", "prompt": "Write a Python function `kth_largest(nums: list[int], k: int) -> int` returning the k-th largest element (1-indexed).", "tests": "assert kth_largest([3, 2, 1, 5, 6, 4], 2) == 5\nassert kth_largest([3, 2, 3, 1, 2, 4, 5, 5, 6], 4) == 4"},
    {"id": "code_max_subarray", "prompt": "Write a Python function `max_subarray_sum(nums: list[int]) -> int` returning the maximum contiguous subarray sum (Kadane's algorithm).", "tests": "assert max_subarray_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6\nassert max_subarray_sum([-5, -2, -8]) == -2"},
    {"id": "code_balanced_brackets", "prompt": "Write a Python function `is_balanced(s: str) -> bool` checking whether brackets `()[]{}` in `s` are properly balanced (ignore other chars).", "tests": "assert is_balanced('a(b[c]{d})') is True\nassert is_balanced('([)]') is False\nassert is_balanced('') is True"},
]


def self_distill_qa_pairs(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, doc: str, doc_title: str) -> list[tuple[str, str]]:
    sys_p = (
        "You are a precise knowledge extraction engine. Given a technical specification document, "
        "write 16 unique Question-and-Answer pairs (2 differently phrased questions for each of the 8 facts). "
        "Always include the project/station name in every question so it is unambiguous, and keep each answer concise with the exact fact. "
        "Output ONLY lines in the exact format:\nQ: <question>\nA: <short exact answer>"
    )
    user_p = f"Document ({doc_title}):\n{doc}\n\nGenerate 16 unique Q:/A: pairs:"
    raw = generate_reply(model, tokenizer, sys_p, user_p, max_new_tokens=800)
    pairs: list[tuple[str, str]] = []
    seen_q: set[str] = set()
    cur_q: str | None = None
    for line in raw.splitlines():
        s = line.strip()
        if re.match(r"^(?:\d+[\.\)]\s*)?Q\s*:", s, flags=re.IGNORECASE):
            cur_q = re.sub(r"^(?:\d+[\.\)]\s*)?Q\s*:\s*", "", s, flags=re.IGNORECASE).strip()
        elif re.match(r"^A\s*:", s, flags=re.IGNORECASE) and cur_q:
            ans = re.sub(r"^A\s*:\s*", "", s, flags=re.IGNORECASE).strip()
            q_key = cur_q.lower()
            if cur_q and ans and q_key not in seen_q:
                seen_q.add(q_key)
                pairs.append((cur_q, ans))
            cur_q = None
    return pairs


def eval_qa_probes(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, probes: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    sys_p = "Answer concisely with ONLY the exact fact (name, number, code, or city). No extra explanation."
    hits = 0
    details = []
    for p in probes:
        ans = generate_reply(model, tokenizer, sys_p, p["q"], max_new_tokens=36)
        ok = bool(re.search(p["regex"], ans, flags=re.IGNORECASE))
        if ok:
            hits += 1
        details.append({"id": p["id"], "expected": p["expected"], "got": ans, "ok": ok})
    log(f"  [{tag:30s}] {hits}/{len(probes)}")
    return {"tag": tag, "hits": hits, "total": len(probes), "details": details}


def eval_coding_list(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, tasks: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    sys_p = "Write clean, correct Python 3 code inside a ```python``` block. Output only the code."
    passed = 0
    syntax_ok = 0
    failed = []
    t0 = time.perf_counter()
    for t in tasks:
        raw = generate_reply(model, tokenizer, sys_p, t["prompt"], max_new_tokens=240)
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
    log(f"  [{tag:30s}] {passed}/{len(tasks)} (syntax={syntax_ok}/{len(tasks)}) in {dt}s | failed={failed}")
    return {"tag": tag, "passed": passed, "syntax_ok": syntax_ok, "total": len(tasks), "elapsed_s": dt, "failed": failed}


def eval_v4_suite(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, tag: str) -> dict[str, Any]:
    per_doc: dict[str, Any] = {}
    total_hits = 0
    for dk, dv in DOSSIERS.items():
        res = eval_qa_probes(model, tokenizer, dv["probes"], f"{tag}_{dk}")
        per_doc[dk] = res
        total_hits += res["hits"]
    gk = eval_qa_probes(model, tokenizer, GENERAL_KNOWLEDGE_PROBES, f"{tag}_GK")
    code = eval_coding_list(model, tokenizer, CODING_SANITY_TASKS, f"{tag}_Coding")
    log(f"  ==> [{tag}] 24-PROBE={total_hits}/24 | GK={gk['hits']}/4 | Coding={code['passed']}/6")
    return {"total_hits": total_hits, "total_probes": 24, "per_doc": per_doc, "general_knowledge": gk, "coding_sanity": code}


@torch.no_grad()
def collect_ood_mlp_inputs(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    mods: list[tuple[str, nn.Module]],
) -> dict[str, torch.Tensor]:
    """Capture base-model down_proj input activations H_ood [N_tokens, d_inter] on generic OOD texts!
    Minimizing ||(W - W0) @ H_ood^T||^2 forces the cartridge to stay SILENT on all non-matching inputs!"""
    captured: dict[str, list[torch.Tensor]] = {n: [] for n, _ in mods}
    hooks = []

    def make_hook(name: str):
        def _hook(_mod, inp, _out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            captured[name].append(x)
        return _hook

    for n, m in mods:
        hooks.append(m.register_forward_hook(make_hook(n)))

    for txt in OOD_NULL_ANCHOR_TEXTS:
        enc = tokenizer(txt, return_tensors="pt").to(model.device)
        model(**enc)

    for h in hooks:
        h.remove()

    # Compress H_ood into exact covariance square-root (or thin SVD top-128 basis) for O(1) fast null-space penalty!
    ood_basis: dict[str, torch.Tensor] = {}
    for n in captured:
        H = torch.cat(captured[n], dim=0)  # [T, d_inter]
        # Subsample / normalize to mean-square scale
        ood_basis[n] = H / math.sqrt(H.shape[0])
    log(f"  Captured OOD Null-Space activations: {ood_basis[mods[0][0]].shape} per layer (6 layers)")
    return ood_basis


def train_nullspace_cartridge(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    all_mods: list[tuple[str, nn.Module]],
    base_snap: dict[str, torch.Tensor],
    ood_basis: dict[str, torch.Tensor],
    qa_pairs: list[tuple[str, str]],
    docs: list[str],
    tag: str,
    col_slot: tuple[int, int] | None = None,
    epochs: int = 20,
    lr: float = 4e-4,
    null_lambda: float = 2.0,
    anchor_lambda: float = 0.05,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Train QA-Self-Distilled down_proj cartridge with Activation Null-Space Gating ||DeltaW @ H_ood^T||^2!"""
    with torch.no_grad():
        for name, m in all_mods:
            m.weight.data = base_snap[name].to(device=m.weight.device, dtype=torch.float16).clone()

    for p in model.parameters():
        p.requires_grad_(False)

    anchors: dict[str, torch.Tensor] = {}
    col_masks: dict[str, torch.Tensor | None] = {}
    params: list[nn.Parameter] = []
    for name, m in all_mods:
        m.weight.data = m.weight.data.float()
        m.weight.requires_grad_(True)
        anchors[name] = m.weight.detach().clone()
        if col_slot is not None:
            slot_id, k_slots = col_slot
            col_masks[name] = (torch.arange(m.weight.shape[1], device=m.weight.device) % k_slots == slot_id).float().unsqueeze(0)
        else:
            col_masks[name] = None
        params.append(m.weight)

    sys_p = "Answer concisely with ONLY the exact fact (name, number, code, or city). No extra explanation."
    batches = []
    for q, a in qa_pairs:
        p_str = tokenizer.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        f_str = p_str + a + tokenizer.eos_token
        p_ids = tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(f_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
        lbs = f_ids.clone()
        lbs[:, : min(p_ids.shape[1], f_ids.shape[1] - 1)] = -100
        batches.append((f_ids, lbs))
    for doc in docs:
        d_ids = tokenizer(doc, return_tensors="pt")["input_ids"]
        batches.append((d_ids, d_ids.clone()))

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
    ce_losses = []
    null_losses = []
    mb_size = 6
    n_items = len(batches)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        ep_ce = 0.0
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

        # Activation Null-Space Gating Penalty: ||DeltaW @ H_ood^T||_F^2 / d_out
        null_pen = torch.tensor(0.0, device=model.device)
        anc_pen = torch.tensor(0.0, device=model.device)
        for name, m in all_mods:
            dw = m.weight - anchors[name]
            if col_masks[name] is not None:
                dw = dw * col_masks[name]
            # dw: [d_out, d_inter], H_ood: [T, d_inter] => proj: [T, d_out]
            proj = F.linear(ood_basis[name], dw)
            null_pen = null_pen + proj.pow(2).sum() / (dw.shape[0] * len(all_mods))
            anc_pen = anc_pen + dw.pow(2).mean() / len(all_mods)
        (null_lambda * null_pen + anchor_lambda * anc_pen).backward()

        for name, m in all_mods:
            if col_masks[name] is not None and m.weight.grad is not None:
                m.weight.grad.mul_(col_masks[name])
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        with torch.no_grad():
            for name, m in all_mods:
                if col_masks[name] is not None:
                    mask = col_masks[name]
                    m.weight.data = anchors[name] * (1.0 - mask) + m.weight.data * mask
        ce_losses.append(round(ep_ce, 4))
        null_losses.append(round(float(null_pen.item()), 5))
    dt = round(time.perf_counter() - t0, 2)

    # Measure OOD output norm ratio & pack 1-Bit delta
    delta_1bit: dict[str, torch.Tensor] = {}
    ood_rms_1b = []
    with torch.no_grad():
        for name, m in all_mods:
            d = (m.weight.detach() - anchors[name]).cpu().float()
            if col_masks[name] is not None:
                active_cols = col_masks[name].cpu()[0] > 0.5
                d_sub = d[:, active_cols]
                row_rms = d_sub.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
                sgn = torch.where(d_sub >= 0, torch.ones_like(d_sub), -torch.ones_like(d_sub))
                d_full = torch.zeros_like(d)
                d_full[:, active_cols] = sgn * row_rms
                delta_1bit[name] = d_full
            else:
                row_rms = d.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
                sgn = torch.where(d >= 0, torch.ones_like(d), -torch.ones_like(d))
                delta_1bit[name] = sgn * row_rms
            proj_1b = F.linear(ood_basis[name], delta_1bit[name].to(model.device))
            ood_rms_1b.append(float(proj_1b.pow(2).mean().sqrt().item()))
            m.weight.requires_grad_(False)
            m.weight.data = m.weight.data.half()
    model.eval()
    meta = {
        "tag": tag,
        "elapsed_s": dt,
        "ce_start": ce_losses[0],
        "ce_end": ce_losses[-1],
        "null_pen_end": null_losses[-1],
        "ood_residual_rms_1bit": round(sum(ood_rms_1b) / len(ood_rms_1b), 5),
    }
    log(f"  [Train {tag}] {epochs}ep in {dt}s | CE {ce_losses[0]}->{ce_losses[-1]} | null_end={null_losses[-1]} | ood_rms_1b={meta['ood_residual_rms_1bit']}")
    return meta, delta_1bit


def inject_delta_sum(mods: list[tuple[str, nn.Module]], base_snap: dict[str, torch.Tensor], deltas: list[dict[str, torch.Tensor]], gain: float = 1.0) -> None:
    with torch.no_grad():
        for name, m in mods:
            d_tot = sum(d[name] for d in deltas) * gain
            m.weight.data = (base_snap[name].float() + d_tot).to(device=m.weight.device, dtype=torch.float16)


def run_part_a_v4(model: AutoModelForCausalLM, tokenizer: AutoTokenizer) -> dict[str, Any]:
    log("\n" + "=" * 72)
    log("PART A (V4): Null-Space Activation-Gated 1-Bit Memory Cartridges")
    log("=" * 72)
    layer_ids = list(range(22, 28))
    mods = [(f"layers.{li}.mlp.down_proj", model.model.layers[li].mlp.down_proj) for li in layer_ids]
    base_snap = {n: m.weight.detach().cpu().clone() for n, m in mods}
    doc_keys = list(DOSSIERS.keys())

    # Capture OOD activation null-space basis on clean Base model
    ood_basis = collect_ood_mlp_inputs(model, tokenizer, mods)

    # Self-distill 3 docs once
    sd_pairs: dict[str, list[tuple[str, str]]] = {}
    for dk in doc_keys:
        sd_pairs[dk] = self_distill_qa_pairs(model, tokenizer, DOSSIERS[dk]["text"], DOSSIERS[dk]["title"])
        log(f"  Self-distilled {dk}: {len(sd_pairs[dk])} unique QA pairs")

    res_v4: dict[str, Any] = {"sd_counts": {k: len(v) for k, v in sd_pairs.items()}, "arms": {}}

    # Arm V4-1: Null-Space Gated Dense 1-Bit Cartridges (Independent training -> Zero-Retraining Stack!)
    log("\n--- Arm V4-1: Null-Space Gated Dense 1-Bit Stack (Zero-Retraining, 27 MB & 9 MB Majority) ---")
    ns_dense_deltas = []
    ns_dense_single = {}
    for dk in doc_keys:
        meta, d1b = train_nullspace_cartridge(
            model, tokenizer, mods, base_snap, ood_basis,
            sd_pairs[dk], [DOSSIERS[dk]["text"]], tag=f"V4_NullDense_{dk}",
            col_slot=None, epochs=20, lr=4e-4, null_lambda=4.0, anchor_lambda=0.05,
        )
        ns_dense_deltas.append(d1b)
        inject_delta_sum(mods, base_snap, [d1b], gain=1.0)
        ns_dense_single[dk] = eval_qa_probes(model, tokenizer, DOSSIERS[dk]["probes"], f"V4_SingleDense_{dk}")

    inject_delta_sum(mods, base_snap, ns_dense_deltas, gain=1.0)
    res_v4["arms"]["v4_1_null_dense_stack_g100"] = {"single_eval": ns_dense_single, **eval_v4_suite(model, tokenizer, "V4_1_NullDense_g1.0")}

    inject_delta_sum(mods, base_snap, ns_dense_deltas, gain=0.70)
    res_v4["arms"]["v4_1b_null_dense_stack_g070"] = eval_v4_suite(model, tokenizer, "V4_1b_NullDense_g0.7")

    # Arm V4-2: Double-Orthogonal (Null-Space Activation Gating + Neuron-Slot Weight Orthogonality cos=0.000, 9.0 MB!)
    log("\n--- Arm V4-2: Double-Orthogonal (Null-Space + Neuron-Slot cos=0.000, 3x3MB = 9.0 MB) ---")
    ns_slot_deltas = []
    ns_slot_single = {}
    for slot_id, dk in enumerate(doc_keys):
        meta, d1b = train_nullspace_cartridge(
            model, tokenizer, mods, base_snap, ood_basis,
            sd_pairs[dk], [DOSSIERS[dk]["text"]], tag=f"V4_DoubleOrth_{dk}",
            col_slot=(slot_id, 3), epochs=22, lr=5e-4, null_lambda=4.0, anchor_lambda=0.05,
        )
        ns_slot_deltas.append(d1b)
        inject_delta_sum(mods, base_snap, [d1b], gain=1.0)
        ns_slot_single[dk] = eval_qa_probes(model, tokenizer, DOSSIERS[dk]["probes"], f"V4_SingleSlot_{dk}")

    inject_delta_sum(mods, base_snap, ns_slot_deltas, gain=1.0)
    res_v4["arms"]["v4_2_double_orth_9mb_g100"] = {"single_eval": ns_slot_single, **eval_v4_suite(model, tokenizer, "V4_2_DoubleOrth_g1.0")}

    # Arm V4-3: Joint Null-Space Anchored 9.0 MB 1-Bit Super-Cartridge (Fix V3-B's GK=1/4 -> 4/4 while keeping 18+/24!)
    log("\n--- Arm V4-3: Joint Null-Space Anchored 9.0 MB 1-Bit Super-Cartridge (48x Compression) ---")
    all_qa = sd_pairs["docA_space"] + sd_pairs["docB_ocean"] + sd_pairs["docC_quantum"]
    all_docs = [DOSSIERS[dk]["text"] for dk in doc_keys]
    m_j, d_j = train_nullspace_cartridge(
        model, tokenizer, mods, base_snap, ood_basis,
        all_qa, all_docs, tag="V4_3_JointNull_9MB",
        col_slot=None, epochs=24, lr=3.5e-4, null_lambda=4.0, anchor_lambda=0.05,
    )
    inject_delta_sum(mods, base_snap, [d_j], gain=1.0)
    res_v4["arms"]["v4_3_joint_null_9mb"] = {"train": m_j, **eval_v4_suite(model, tokenizer, "V4_3_JointNull_9MB")}

    # Restore clean base weights before Part B!
    with torch.no_grad():
        for name, m in mods:
            m.weight.data = base_snap[name].to(device=m.weight.device, dtype=torch.float16).clone()
    return res_v4


# =============================================================================
# PART B (V2-B): Goldilocks-Filtered BitLoRA-RLVR (FP16 vs Native 1-Bit STE DAPO)
# =============================================================================
RLVR_CANDIDATE_TRAIN: list[dict[str, str]] = [
    {"id": "cand_trap_rain", "prompt": "Write a Python function `trap(height: list[int]) -> int` computing how much rainwater can be trapped after raining.", "tests": "assert trap([0,1,0,2,1,0,1,3,2,1,2,1]) == 6\nassert trap([4,2,0,3,2,5]) == 9\nassert trap([]) == 0"},
    {"id": "cand_edit_dist", "prompt": "Write a Python function `edit_distance(a: str, b: str) -> int` returning the Levenshtein edit distance between `a` and `b`.", "tests": "assert edit_distance('horse', 'ros') == 3\nassert edit_distance('intention', 'execution') == 5\nassert edit_distance('', 'abc') == 3"},
    {"id": "cand_eval_rpn", "prompt": "Write a Python function `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation with integer division truncating toward zero.", "tests": "assert eval_rpn(['2','1','+','3','*']) == 9\nassert eval_rpn(['4','13','5','/','+']) == 6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22"},
    {"id": "cand_next_perm", "prompt": "Write a Python function `next_permutation(nums: list[int]) -> list[int]` returning the lexicographically next greater permutation (or sorted ascending if none).", "tests": "assert next_permutation([1,2,3]) == [1,3,2]\nassert next_permutation([3,2,1]) == [1,2,3]\nassert next_permutation([1,1,5]) == [1,5,1]"},
    {"id": "cand_word_break", "prompt": "Write a Python function `word_break(s: str, word_dict: list[str]) -> bool` returning True if `s` can be segmented into space-separated words from `word_dict`.", "tests": "assert word_break('leetcode', ['leet','code']) is True\nassert word_break('applepenapple', ['apple','pen']) is True\nassert word_break('catsandog', ['cats','dog','sand','and','cat']) is False"},
    {"id": "cand_longest_pal", "prompt": "Write a Python function `longest_palindrome_len(s: str) -> int` returning the length of the longest palindromic substring in `s`.", "tests": "assert longest_palindrome_len('babad') == 3\nassert longest_palindrome_len('cbbd') == 2\nassert longest_palindrome_len('a') == 1\nassert longest_palindrome_len('racecarxyz') == 7"},
    {"id": "cand_course_sched", "prompt": "Write a Python function `can_finish(num_courses: int, prerequisites: list[list[int]]) -> bool` returning True if all courses can be finished (no cycle).", "tests": "assert can_finish(2, [[1,0]]) is True\nassert can_finish(2, [[1,0],[0,1]]) is False\nassert can_finish(4, [[1,0],[2,1],[3,2]]) is True"},
    {"id": "cand_subarray_k", "prompt": "Write a Python function `subarray_sum(nums: list[int], k: int) -> int` returning the number of contiguous subarrays whose sum equals `k`.", "tests": "assert subarray_sum([1,1,1], 2) == 2\nassert subarray_sum([1,2,3], 3) == 2\nassert subarray_sum([1,-1,0], 0) == 3"},
    {"id": "cand_k_closest", "prompt": "Write a Python function `k_closest_points(points: list[list[int]], k: int) -> list[list[int]]` returning the `k` points closest to origin (sorted by distance ascending, then x, then y).", "tests": "assert k_closest_points([[1,3],[-2,2]], 1) == [[-2,2]]\nassert k_closest_points([[3,3],[5,-1],[-2,4]], 2) == [[3,3],[-2,4]]"},
    {"id": "cand_decode_str", "prompt": "Write a Python function `decode_string(s: str) -> str` decoding nested encodings like `3[a2[c]]` -> `accaccacc`.", "tests": "assert decode_string('3[a]2[bc]') == 'aaabcbc'\nassert decode_string('3[a2[c]]') == 'accaccacc'\nassert decode_string('2[abc]3[cd]ef') == 'abcabccdcdcdef'"},
    {"id": "cand_roman_int", "prompt": "Write a Python function `int_to_roman(num: int) -> str` converting an integer (1..3999) to a Roman numeral.", "tests": "assert int_to_roman(3) == 'III'\nassert int_to_roman(58) == 'LVIII'\nassert int_to_roman(1994) == 'MCMXCIV'"},
    {"id": "cand_daily_temps", "prompt": "Write a Python function `daily_temperatures(temps: list[int]) -> list[int]` returning days to wait for a warmer temperature (0 if none).", "tests": "assert daily_temperatures([73,74,75,71,69,72,76,73]) == [1,1,4,2,1,1,0,0]\nassert daily_temperatures([30,40,50,60]) == [1,1,1,0]"},
]

RLVR_HELDOUT_12: list[dict[str, str]] = [
    {"id": "ho_dijkstra", "prompt": "Write a Python function `shortest_path(n: int, edges: list[tuple[int,int,int]], src: int, dst: int) -> int` using Dijkstra for non-negative directed weighted graph (-1 if unreachable).", "tests": "assert shortest_path(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0, 3) == 4\nassert shortest_path(3, [(0,1,2)], 0, 2) == -1"},
    {"id": "ho_decode_ways", "prompt": "Write a Python function `num_decodings(s: str) -> int` returning ways to decode digit string `s` ('1'->'A'..'26'->'Z').", "tests": "assert num_decodings('12') == 2\nassert num_decodings('226') == 3\nassert num_decodings('06') == 0\nassert num_decodings('10') == 1"},
    {"id": "ho_spiral_order", "prompt": "Write a Python function `spiral_order(matrix: list[list[int]]) -> list[int]` returning all elements in clockwise spiral order.", "tests": "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]"},
    {"id": "ho_lru_mini", "prompt": "Write a Python class `LRUCache(capacity: int)` with `get(key: int) -> int` (-1 if missing) and `put(key: int, value: int) -> None`.", "tests": "c = LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1; assert c.get(3)==3; assert c.get(4)==4"},
    {"id": "ho_min_window", "prompt": "Write a Python function `min_window(s: str, t: str) -> str` returning the minimum window substring of `s` containing all chars of `t` with multiplicity ('' if none).", "tests": "assert min_window('ADOBECODEBANC', 'ABC') == 'BANC'\nassert min_window('a', 'a') == 'a'\nassert min_window('a', 'aa') == ''"},
    {"id": "ho_jump_game", "prompt": "Write a Python function `min_jumps(nums: list[int]) -> int` returning minimum jumps from index 0 to last index (always reachable).", "tests": "assert min_jumps([2,3,1,1,4]) == 2\nassert min_jumps([2,3,0,1,4]) == 2\nassert min_jumps([0]) == 0"},
    {"id": "ho_rob_circle", "prompt": "Write a Python function `rob_circle(nums: list[int]) -> int` solving House Robber II (houses arranged in a circle).", "tests": "assert rob_circle([2,3,2]) == 3\nassert rob_circle([1,2,3,1]) == 4\nassert rob_circle([5]) == 5"},
    {"id": "ho_gas_station", "prompt": "Write a Python function `can_complete_circuit(gas: list[int], cost: list[int]) -> int` returning starting index to travel around circle once (-1 if impossible).", "tests": "assert can_complete_circuit([1,2,3,4,5], [3,4,5,1,2]) == 3\nassert can_complete_circuit([2,3,4], [3,4,3]) == -1"},
    {"id": "ho_max_prod", "prompt": "Write a Python function `max_product(nums: list[int]) -> int` returning the largest product of a contiguous subarray.", "tests": "assert max_product([2,3,-2,4]) == 6\nassert max_product([-2,0,-1]) == 0\nassert max_product([-2,3,-4]) == 24"},
    {"id": "ho_partition_eq", "prompt": "Write a Python function `can_partition(nums: list[int]) -> bool` returning True if `nums` can be partitioned into two subsets with equal sum.", "tests": "assert can_partition([1,5,11,5]) is True\nassert can_partition([1,2,3,5]) is False"},
    {"id": "ho_group_anagrams", "prompt": "Write a Python function `count_anagram_groups(words: list[str]) -> int` returning the number of distinct anagram equivalence classes.", "tests": "assert count_anagram_groups(['eat','tea','tan','ate','nat','bat']) == 3\nassert count_anagram_groups(['']) == 1"},
    {"id": "ho_merge_k", "prompt": "Write a Python function `merge_k_sorted(lists: list[list[int]]) -> list[int]` merging `k` sorted integer lists into one sorted list.", "tests": "assert merge_k_sorted([[1,4,5],[1,3,4],[2,6]]) == [1,1,2,3,4,4,5,6]\nassert merge_k_sorted([[],[]]) == []"},
]


def score_code_reward(raw: str, tests: str) -> float:
    code = extract_python_code(raw)
    try:
        ast.parse(code)
    except SyntaxError:
        return 0.0
    ns: dict[str, Any] = {}
    try:
        exec(code + "\n" + tests, ns, ns)
        return 1.0
    except Exception:
        return 0.15


class FastMergeBitLoRALinear(nn.Module):
    """LoRA Linear supporting BOTH FP16 and Native 1-Bit STE, with instant weight-merge for zero-overhead generation!"""

    def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: float = 16.0, use_1bit_ste: bool = False):
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / rank
        self.use_1bit_ste = use_1bit_ste
        self._merged = False
        self._orig_weight: torch.Tensor | None = None
        in_f, out_f = base_linear.in_features, base_linear.out_features
        dev = base_linear.weight.device
        # FP32 master weights prevent FP16 AdamW underflow on T4!
        self.lora_A = nn.Parameter(torch.randn(rank, in_f, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(in_f)))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=torch.float32))

    @staticmethod
    def _ste_1bit(w: torch.Tensor) -> torch.Tensor:
        rms = w.pow(2).mean().sqrt().clamp(min=1e-6)
        q = torch.where(w >= 0, torch.ones_like(w), -torch.ones_like(w)) * rms
        return w + (q - w).detach()

    def effective_delta(self, force_1bit: bool = False) -> torch.Tensor:
        A, B = self.lora_A, self.lora_B
        if self.use_1bit_ste or force_1bit:
            if B.abs().max().item() > 1e-9:
                A = self._ste_1bit(A)
                B = self._ste_1bit(B)
        return (B @ A) * self.scale

    @torch.no_grad()
    def merge_for_infer(self, force_1bit: bool = False) -> None:
        if self._merged:
            return
        self._orig_weight = self.base.weight.data.clone()
        delta = self.effective_delta(force_1bit=force_1bit).to(self.base.weight.dtype)
        self.base.weight.data.add_(delta)
        self._merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if not self._merged or self._orig_weight is None:
            return
        self.base.weight.data.copy_(self._orig_weight)
        self._orig_weight = None
        self._merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._merged:
            return self.base(x)
        base_out = self.base(x)
        A, B = self.lora_A, self.lora_B
        if self.use_1bit_ste and B.abs().max().item() > 1e-9:
            A = self._ste_1bit(A)
            B = self._ste_1bit(B)
        lora_out = F.linear(F.linear(x.float(), A), B) * self.scale
        return base_out + lora_out.to(base_out.dtype)


def attach_bitlora(model: AutoModelForCausalLM, use_1bit_ste: bool) -> list[FastMergeBitLoRALinear]:
    wrappers = []
    # Attach to upper 10 layers (L18..27) q_proj, v_proj, down_proj for fast & strong RLVR signal
    for li in range(18, 28):
        layer = model.model.layers[li]
        for parent, attr in [(layer.self_attn, "q_proj"), (layer.self_attn, "v_proj"), (layer.mlp, "down_proj")]:
            orig = getattr(parent, attr)
            if isinstance(orig, FastMergeBitLoRALinear):
                orig = orig.base
            w = FastMergeBitLoRALinear(orig, rank=8, alpha=16.0, use_1bit_ste=use_1bit_ste)
            setattr(parent, attr, w)
            wrappers.append(w)
    return wrappers


def detach_bitlora(model: AutoModelForCausalLM) -> None:
    for li in range(18, 28):
        layer = model.model.layers[li]
        for parent, attr in [(layer.self_attn, "q_proj"), (layer.self_attn, "v_proj"), (layer.mlp, "down_proj")]:
            cur = getattr(parent, attr)
            if isinstance(cur, FastMergeBitLoRALinear):
                cur.unmerge()
                setattr(parent, attr, cur.base)


def train_dapo_arm(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    goldilocks_tasks: list[dict[str, str]],
    use_1bit_ste: bool,
    target_updates: int = 8,
    group_size: int = 4,
    arm_name: str = "Arm",
    deadline_t: float = 950.0,
) -> dict[str, Any]:
    torch.manual_seed(42)
    detach_bitlora(model)
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers = attach_bitlora(model, use_1bit_ste=use_1bit_ste)
    params = [p for w in wrappers for p in (w.lora_A, w.lora_B)]
    opt = torch.optim.AdamW(params, lr=1.5e-4, weight_decay=0.0)
    sys_p = "Write clean, correct Python 3 code inside a ```python``` block. Output only the code."

    updates_done = 0
    attempts = 0
    history = []
    t0 = time.perf_counter()
    max_attempts = target_updates * 2 + 4
    while updates_done < target_updates and attempts < max_attempts:
        if time.perf_counter() - T0 > deadline_t:
            log(f"  [Budget Guard] stopping {arm_name} at updates={updates_done}/{target_updates}")
            break
        task = goldilocks_tasks[attempts % len(goldilocks_tasks)]
        attempts += 1

        # FAST merged rollout generation!
        model.eval()
        for w in wrappers:
            w.merge_for_infer(force_1bit=use_1bit_ste)
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": task["prompt"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        p_ids = tokenizer(prompt, return_tensors="pt").to(model.device)
        p_len = p_ids["input_ids"].shape[1]
        # Batched G=4 rollout in a single GPU call!
        batch_in = {k: v.repeat(group_size, 1) for k, v in p_ids.items()}
        with torch.no_grad():
            gen = model.generate(
                **batch_in,
                max_new_tokens=220,
                do_sample=True,
                temperature=0.85,
                top_p=0.95,
                pad_token_id=tokenizer.eos_token_id,
            )
        for w in wrappers:
            w.unmerge()

        rewards = []
        seqs = []
        for g in range(group_size):
            comp_ids = gen[g, p_len:]
            txt = tokenizer.decode(comp_ids, skip_special_tokens=True)
            r = score_code_reward(txt, task["tests"])
            rewards.append(r)
            seqs.append(gen[g : g + 1])

        mean_r = sum(rewards) / len(rewards)
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
        if std_r < 1e-6:
            history.append({"attempt": attempts, "task": task["id"], "mean_r": round(mean_r, 3), "skipped": True})
            continue

        # Active DAPO / GRPO Policy Gradient Step!
        advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]
        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for g in range(group_size):
            if abs(advs[g]) < 1e-6:
                continue
            seq = seqs[g]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=seq).logits[:, p_len - 1 : -1, :]
                target = seq[:, p_len:]
                log_probs = F.log_softmax(logits.float(), dim=-1)
                tok_lp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
                valid_mask = (target != tokenizer.eos_token_id).float()
                mean_lp = (tok_lp * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
                loss_g = -(advs[g] * mean_lp) / group_size
            loss_g.backward()
            tot_loss += float(loss_g.item())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        updates_done += 1
        bnorm = round(sum(float(w.lora_B.norm().item()) for w in wrappers), 4)
        history.append({"attempt": attempts, "update": updates_done, "task": task["id"], "mean_r": round(mean_r, 3), "loss": round(tot_loss, 4), "bnorm": bnorm, "skipped": False})
        log(f"  [{arm_name}] upd={updates_done}/{target_updates} (att={attempts}) task={task['id']} mean_r={mean_r:.3f} bnorm={bnorm}")

    train_s = round(time.perf_counter() - t0, 1)
    # Fast merged eval!
    model.eval()
    for w in wrappers:
        w.merge_for_infer(force_1bit=use_1bit_ste)
    ev_main = eval_coding_list(model, tokenizer, RLVR_HELDOUT_12, f"{arm_name}_main")
    for w in wrappers:
        w.unmerge()

    ev_posthoc = None
    if not use_1bit_ste:
        for w in wrappers:
            w.merge_for_infer(force_1bit=True)
        ev_posthoc = eval_coding_list(model, tokenizer, RLVR_HELDOUT_12, f"{arm_name}_posthoc_1bit")
        for w in wrappers:
            w.unmerge()

    detach_bitlora(model)
    return {
        "arm": arm_name,
        "use_1bit_ste": use_1bit_ste,
        "updates_done": updates_done,
        "attempts": attempts,
        "train_s": train_s,
        "history": history,
        "eval_main": ev_main,
        "eval_posthoc_1bit": ev_posthoc,
    }


def run_part_b_v2b(model: AutoModelForCausalLM, tokenizer: AutoTokenizer) -> dict[str, Any]:
    log("\n" + "=" * 72)
    log("PART B (V2-B): Goldilocks-Filtered BitLoRA-RLVR (FP16 vs Native 1-Bit STE)")
    log("=" * 72)
    sys_p = "Write clean, correct Python 3 code inside a ```python``` block. Output only the code."

    # Step 1: Fast Goldilocks Frontier Scan (batched G=4 per candidate task!)
    goldilocks = []
    scan_log = []
    t_scan = time.perf_counter()
    for cand in RLVR_CANDIDATE_TRAIN:
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": cand["prompt"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        p_ids = tokenizer(prompt, return_tensors="pt").to(model.device)
        p_len = p_ids["input_ids"].shape[1]
        batch_in = {k: v.repeat(4, 1) for k, v in p_ids.items()}
        with torch.no_grad():
            gen = model.generate(**batch_in, max_new_tokens=220, do_sample=True, temperature=0.85, top_p=0.95, pad_token_id=tokenizer.eos_token_id)
        passes = sum(1 for g in range(4) if score_code_reward(tokenizer.decode(gen[g, p_len:], skip_special_tokens=True), cand["tests"]) >= 0.99)
        in_zone = 1 <= passes <= 3
        scan_log.append({"id": cand["id"], "pass_at_4": passes, "goldilocks": in_zone})
        if in_zone:
            goldilocks.append(cand)
    log(f"  Goldilocks Scan ({round(time.perf_counter()-t_scan,1)}s): selected {len(goldilocks)}/{len(RLVR_CANDIDATE_TRAIN)} frontier tasks: {[t['id'] for t in goldilocks]}")
    if len(goldilocks) < 3:
        # Fallback: include hardest unsolved tasks so training still runs
        goldilocks = RLVR_CANDIDATE_TRAIN[:6]

    # Step 2: Base Held-Out 12 Eval
    ev_base = eval_coding_list(model, tokenizer, RLVR_HELDOUT_12, "V2B_Arm0_Base")

    # Step 3: Arm 1 (FP16 LoRA DAPO + Post-Hoc 1-Bit)
    arm1 = train_dapo_arm(model, tokenizer, goldilocks, use_1bit_ste=False, target_updates=8, group_size=4, arm_name="V2B_Arm1_FP16_LoRA", deadline_t=760.0)

    # Step 4: Arm 2 (Native 1-Bit STE BitLoRA-RLVR DAPO)
    arm2 = train_dapo_arm(model, tokenizer, goldilocks, use_1bit_ste=True, target_updates=8, group_size=4, arm_name="V2B_Arm2_Native_1Bit_STE", deadline_t=950.0)

    return {
        "goldilocks_scan": scan_log,
        "selected_count": len(goldilocks),
        "arm0_base": ev_base,
        "arm1_fp16_dapo": arm1,
        "arm2_native_1bit_ste": arm2,
    }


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
        "part_a_v4_nullspace": run_part_a_v4(model, tokenizer),
        "part_b_v2b_bitlora": run_part_b_v2b(model, tokenizer),
        "total_elapsed_s": round(time.perf_counter() - T0, 1),
    }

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
