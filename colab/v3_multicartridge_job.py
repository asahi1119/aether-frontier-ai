"""Colab Pro V3 Experiment: Multi-Cartridge 1-Bit Memory Stacking & Bitwise Majority Super-Cartridge.

Independently distills 3 completely disjoint fictional technical dossiers (8 facts each = 24 facts total)
into 3 separate L22..27 mlp.down_proj fast-weight deltas (each 9.0 MB in 1-Bit Sign format) with ZERO
joint training and ZERO external teacher.

Then tests ZERO-RETRAINING compositional stacking:
  - Pairwise geometric orthogonality: cos(Delta_i, Delta_j) in FP32 and 1-Bit
  - Single-Cartridge 1-Bit baselines: C_A on Doc A, C_B on Doc B, C_C on Doc C (8 probes each)
  - Arm 0: Base (No TTT) on all 24 probes + 4 General Knowledge + 6 Python Coding
  - Arm 1: FP16 Sum (W0 + dA + dB + dC, 432 MB total)
  - Arm 2: 1-Bit Sum gain=1.00 (W0 + 1b(dA) + 1b(dB) + 1b(dC), 27.0 MB total, 16x compression)
  - Arm 3: 1-Bit Sum gain=0.75 (damped stacking, 27.0 MB total)
  - Arm 4: 1-Bit Sum gain=1/sqrt(3)=0.577 (variance-preserving norm scaling, 27.0 MB total)
  - Arm 5: 1-Bit Majority-Vote Super-Cartridge (sign(sA + sB + sC) * RMS_sum, ONLY 9.0 MB total = 48x compression!)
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
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

LOG_PATH = Path("/content/run.log")
OUT_JSON = Path("/content/v3_multicartridge_report.json")
OUT_ZIP = Path("/content/v3_multicartridge_report.zip")
T0 = time.perf_counter()


def log(msg: str) -> None:
    line = f"[{time.perf_counter() - T0:6.1f}s] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------------------
# 3 Completely Disjoint Fictional Dossiers (8 facts each = 24 facts total)
# ---------------------------------------------------------------------------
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

# Strict word-boundary regexes (fixes V2-A Unicode H2O and CYGNUS-8824 substring bugs!)
GENERAL_KNOWLEDGE_PROBES: list[dict[str, Any]] = [
    {"id": "gk_jp_cap", "q": "What is the capital city of Japan?", "expected": "Tokyo", "regex": r"\btokyo\b"},
    {"id": "gk_water", "q": "What is the chemical formula for water?", "expected": "H2O", "regex": r"(?:h2o|h₂o)"},
    {"id": "gk_prime", "q": "What is the smallest prime number?", "expected": "2", "regex": r"(?:(?<!\d)2(?!\d)|\btwo\b)"},
    {"id": "gk_planet", "q": "Which planet is known as the Red Planet?", "expected": "Mars", "regex": r"\bmars\b"},
]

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


def self_distill_qa_pairs(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, doc: str, doc_title: str) -> tuple[list[tuple[str, str]], str]:
    """Autonomous 0-shot Self-Distillation: model reads ONE document and creates unique multi-angle QA pairs."""
    sys_p = (
        "You are a precise knowledge extraction engine. Given a technical specification document, "
        "write 16 unique Question-and-Answer pairs (2 differently phrased questions for each of the 8 facts). "
        "Always include the project/station name in every question so it is unambiguous, and keep each answer concise with the exact fact. "
        "Output ONLY lines in the exact format:\nQ: <question>\nA: <short exact answer>"
    )
    user_p = f"Document ({doc_title}):\n{doc}\n\nGenerate 16 unique Q:/A: pairs (2 distinct phrasings per fact):"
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
        ans = generate_reply(model, tokenizer, sys_p, p["q"], max_new_tokens=36)
        ok = bool(re.search(p["regex"], ans, flags=re.IGNORECASE))
        if ok:
            hits += 1
        details.append({"id": p["id"], "expected": p["expected"], "got": ans, "ok": ok})
    log(f"  [{tag:30s}] {hits}/{len(probes)}")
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
    log(f"  [{tag:30s}] {passed}/{len(CODING_SANITY_TASKS)} (syntax={syntax_ok}/{len(CODING_SANITY_TASKS)}) in {dt}s | failed={failed}")
    return {"tag": tag, "passed": passed, "syntax_ok": syntax_ok, "total": len(CODING_SANITY_TASKS), "elapsed_s": dt, "failed": failed}


def get_down_mods(model: AutoModelForCausalLM, layer_indices: list[int]) -> list[tuple[str, torch.nn.Module]]:
    return [(f"layers.{li}.mlp.down_proj", model.model.layers[li].mlp.down_proj) for li in layer_indices]


def snapshot_weights(mods: list[tuple[str, torch.nn.Module]]) -> dict[str, torch.Tensor]:
    return {name: m.weight.detach().cpu().clone() for name, m in mods}


def restore_weights(mods: list[tuple[str, torch.nn.Module]], snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, m in mods:
            m.weight.data = snap[name].to(device=m.weight.device, dtype=torch.float16).clone()


def build_masked_qa_batches(tokenizer: AutoTokenizer, qa_pairs: list[tuple[str, str]], doc: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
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
    d_ids = tokenizer(doc, return_tensors="pt")["input_ids"]
    batches.append((d_ids, d_ids.clone()))
    return batches


def train_single_cartridge(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    mods: list[tuple[str, torch.nn.Module]],
    base_snap: dict[str, torch.Tensor],
    qa_pairs: list[tuple[str, str]],
    doc: str,
    tag: str,
    epochs: int = 18,
    lr: float = 4e-4,
    anchor_lambda: float = 0.05,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Train ONE isolated cartridge from clean base_snap, return FP32 deltas + 1-Bit (signs, row_rms)."""
    restore_weights(mods, base_snap)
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
        if anchor_lambda > 0:
            anchor_pen = sum(((m.weight - anchors[name]) ** 2).mean() for name, m in mods) / len(mods)
            (anchor_lambda * anchor_pen).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(round(ep_ce, 4))
    dt = round(time.perf_counter() - t0, 2)

    deltas_fp32: dict[str, torch.Tensor] = {}
    cart_1bit: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    cos_list = []
    rms_list = []
    with torch.no_grad():
        for name, m in mods:
            d = (m.weight.detach() - anchors[name]).cpu().float()
            deltas_fp32[name] = d
            row_rms = d.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
            sgn = torch.where(d >= 0, torch.ones_like(d, dtype=torch.int8), -torch.ones_like(d, dtype=torch.int8))
            cart_1bit[name] = (sgn, row_rms)
            d_1b = sgn.float() * row_rms
            cos_list.append(float(F.cosine_similarity(d.flatten(), d_1b.flatten(), dim=0).item()))
            rms_list.append(float(d.pow(2).mean().sqrt().item()))
            m.weight.requires_grad_(False)
            m.weight.data = m.weight.data.half()
    model.eval()
    meta = {
        "tag": tag,
        "num_views": n_items,
        "elapsed_s": dt,
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "delta_rms": round(sum(rms_list) / len(rms_list), 6),
        "self_1bit_cosine": round(sum(cos_list) / len(cos_list), 4),
    }
    log(f"  [Train {tag}] {epochs}ep ({n_items} views) in {dt}s | loss {losses[0]} -> {losses[-1]} | 1b_cos={meta['self_1bit_cosine']}")
    return meta, deltas_fp32, cart_1bit


def compute_pairwise_orthogonality(
    keys: list[str],
    fp32_map: dict[str, dict[str, torch.Tensor]],
    bit1_map: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]],
    mod_names: list[str],
) -> dict[str, Any]:
    pairs_out = {}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            ka, kb = keys[i], keys[j]
            cos_fp32 = []
            cos_1bit = []
            sign_agree = []
            for name in mod_names:
                da, db = fp32_map[ka][name].flatten(), fp32_map[kb][name].flatten()
                cos_fp32.append(float(F.cosine_similarity(da, db, dim=0).item()))
                sa, ra = bit1_map[ka][name]
                sb, rb = bit1_map[kb][name]
                ba, bb = (sa.float() * ra).flatten(), (sb.float() * rb).flatten()
                cos_1bit.append(float(F.cosine_similarity(ba, bb, dim=0).item()))
                sign_agree.append(float((sa == sb).float().mean().item()))
            pairs_out[f"{ka}__vs__{kb}"] = {
                "mean_cos_fp32": round(sum(cos_fp32) / len(cos_fp32), 5),
                "mean_cos_1bit": round(sum(cos_1bit) / len(cos_1bit), 5),
                "mean_sign_agreement": round(sum(sign_agree) / len(sign_agree), 5),
            }
            log(
                f"  [Orthogonality {ka} vs {kb}] cos_fp32={pairs_out[f'{ka}__vs__{kb}']['mean_cos_fp32']} | "
                f"cos_1bit={pairs_out[f'{ka}__vs__{kb}']['mean_cos_1bit']} | sign_agree={pairs_out[f'{ka}__vs__{kb}']['mean_sign_agreement']}"
            )
    return pairs_out


def inject_delta_dict(
    mods: list[tuple[str, torch.nn.Module]],
    base_snap: dict[str, torch.Tensor],
    delta_dict: dict[str, torch.Tensor],
) -> None:
    with torch.no_grad():
        for name, m in mods:
            w = base_snap[name].float() + delta_dict[name].float()
            m.weight.data = w.to(device=m.weight.device, dtype=torch.float16)


def eval_full_suite(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    tag: str,
    run_coding: bool = True,
) -> dict[str, Any]:
    per_doc: dict[str, Any] = {}
    total_hits = 0
    total_probes = 0
    for dk, dv in DOSSIERS.items():
        res = eval_qa_probes(model, tokenizer, dv["probes"], f"{tag}_{dk}")
        per_doc[dk] = res
        total_hits += res["hits"]
        total_probes += res["total"]
    gk = eval_qa_probes(model, tokenizer, GENERAL_KNOWLEDGE_PROBES, f"{tag}_GK")
    code = eval_coding_sanity(model, tokenizer, f"{tag}_Coding") if run_coding else None
    log(f"  ==> [{tag}] TOTAL 24-PROBE={total_hits}/{total_probes} | GK={gk['hits']}/{gk['total']}" + (f" | Coding={code['passed']}/{code['total']}" if code else ""))
    return {
        "total_hits": total_hits,
        "total_probes": total_probes,
        "per_doc": per_doc,
        "general_knowledge": gk,
        "coding_sanity": code,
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

    layer_ids = list(range(22, 28))
    mods = get_down_mods(model, layer_ids)
    mod_names = [n for n, _ in mods]
    base_snap = snapshot_weights(mods)

    report: dict[str, Any] = {
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "model_id": model_id,
        "self_distillation": {},
        "single_cartridges": {},
        "orthogonality": {},
        "arms": {},
    }

    # Step 1: Arm 0 Base (24 probes + GK + Coding)
    log("\n=== Arm 0: Base Qwen3-1.7B (No TTT) ===")
    report["arms"]["arm0_base"] = eval_full_suite(model, tokenizer, "Arm0_Base", run_coding=True)

    # Step 2: Autonomous Self-Distillation + Independent Training of 3 Cartridges
    doc_keys = list(DOSSIERS.keys())
    fp32_deltas: dict[str, dict[str, torch.Tensor]] = {}
    bit1_carts: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}

    for dk in doc_keys:
        dv = DOSSIERS[dk]
        log(f"\n=== Independent Cartridge Build: {dk} ({dv['title']}) ===")
        restore_weights(mods, base_snap)
        t_sd = time.perf_counter()
        qa_pairs, raw_sd = self_distill_qa_pairs(model, tokenizer, dv["text"], dv["title"])
        sd_s = round(time.perf_counter() - t_sd, 2)
        log(f"  Self-distilled {len(qa_pairs)} unique Q&A pairs for {dk} in {sd_s}s")
        report["self_distillation"][dk] = {"elapsed_s": sd_s, "num_pairs": len(qa_pairs), "pairs": [{"q": q, "a": a} for q, a in qa_pairs]}

        meta, d_fp32, c_1b = train_single_cartridge(model, tokenizer, mods, base_snap, qa_pairs, dv["text"], tag=dk)
        fp32_deltas[dk] = d_fp32
        bit1_carts[dk] = c_1b

        # Verify standalone 1-Bit Cartridge (9.0 MB) on its own 8 probes
        d_1b_only = {n: c_1b[n][0].float() * c_1b[n][1] for n in mod_names}
        inject_delta_dict(mods, base_snap, d_1b_only)
        own_eval = eval_qa_probes(model, tokenizer, dv["probes"], f"Single1Bit_{dk}")
        report["single_cartridges"][dk] = {"train": meta, "standalone_1bit_eval": own_eval}

    # Step 3: Measure High-Dimensional Orthogonality between the 3 Cartridges!
    log("\n=== Geometric Orthogonality Analysis (75.5M-dim L22..27 down_proj) ===")
    report["orthogonality"] = compute_pairwise_orthogonality(doc_keys, fp32_deltas, bit1_carts, mod_names)

    # Step 4: Arm 1 - FP16 Sum (432 MB)
    log("\n=== Arm 1: Zero-Retraining Stack — FP16 Sum (dA + dB + dC, 432 MB) ===")
    fp16_sum = {n: fp32_deltas["docA_space"][n] + fp32_deltas["docB_ocean"][n] + fp32_deltas["docC_quantum"][n] for n in mod_names}
    inject_delta_dict(mods, base_snap, fp16_sum)
    report["arms"]["arm1_fp16_sum"] = {"size_mb": 432.0, **eval_full_suite(model, tokenizer, "Arm1_FP16_Sum", run_coding=True)}

    # Step 5: Arm 2 - 1-Bit Sum gain=1.00 (3 x 9 MB = 27 MB)
    log("\n=== Arm 2: Zero-Retraining Stack — 1-Bit Sum gain=1.00 (27.0 MB, 16x compression) ===")
    bit1_sum_raw = {
        n: sum(bit1_carts[dk][n][0].float() * bit1_carts[dk][n][1] for dk in doc_keys)
        for n in mod_names
    }
    inject_delta_dict(mods, base_snap, bit1_sum_raw)
    report["arms"]["arm2_1bit_sum_g100"] = {"size_mb": 27.0, "gain": 1.0, **eval_full_suite(model, tokenizer, "Arm2_1Bit_g1.00", run_coding=True)}

    # Step 6: Arm 3 - 1-Bit Sum gain=0.75 (27.0 MB)
    log("\n=== Arm 3: Zero-Retraining Stack — 1-Bit Sum gain=0.75 (27.0 MB) ===")
    bit1_sum_075 = {n: 0.75 * bit1_sum_raw[n] for n in mod_names}
    inject_delta_dict(mods, base_snap, bit1_sum_075)
    report["arms"]["arm3_1bit_sum_g075"] = {"size_mb": 27.0, "gain": 0.75, **eval_full_suite(model, tokenizer, "Arm3_1Bit_g0.75", run_coding=True)}

    # Step 7: Arm 4 - 1-Bit Sum gain=1/sqrt(3) = 0.577 (Variance-Preserving Scale, 27.0 MB)
    g_inv_sqrt3 = 1.0 / math.sqrt(3.0)
    log(f"\n=== Arm 4: Zero-Retraining Stack — 1-Bit Sum gain=1/sqrt(3)={g_inv_sqrt3:.3f} (27.0 MB) ===")
    bit1_sum_sqrt3 = {n: g_inv_sqrt3 * bit1_sum_raw[n] for n in mod_names}
    inject_delta_dict(mods, base_snap, bit1_sum_sqrt3)
    report["arms"]["arm4_1bit_sum_invsqrt3"] = {"size_mb": 27.0, "gain": round(g_inv_sqrt3, 4), **eval_full_suite(model, tokenizer, "Arm4_1Bit_invSqrt3", run_coding=True)}

    # Step 8: Arm 5 - 1-Bit Majority-Vote SUPER-CARTRIDGE (3 docs -> SINGLE 9.0 MB 1-Bit Cartridge = 48x compression!!)
    log("\n=== Arm 5: 1-Bit Majority-Vote SUPER-CARTRIDGE (sign(sA+sB+sC) * RMS_sum, ONLY 9.0 MB = 48x compression!) ===")
    super_delta = {}
    super_cos = []
    for n in mod_names:
        s_sum = bit1_carts["docA_space"][n][0].int() + bit1_carts["docB_ocean"][n][0].int() + bit1_carts["docC_quantum"][n][0].int()
        # K=3 odd => s_sum is in {-3, -1, +1, +3}, NEVER zero! Pure bitwise majority vote!
        s_maj = torch.where(s_sum > 0, torch.ones_like(s_sum, dtype=torch.float32), -torch.ones_like(s_sum, dtype=torch.float32))
        # Match row-wise RMS energy of the 3-cartridge sum (or sqrt(3) * mean row_rms)
        row_rms_sum = bit1_sum_raw[n].pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
        d_sup = s_maj * row_rms_sum
        super_delta[n] = d_sup
        super_cos.append(float(F.cosine_similarity(bit1_sum_raw[n].flatten(), d_sup.flatten(), dim=0).item()))
    mean_sup_cos = round(sum(super_cos) / len(super_cos), 4)
    log(f"  [Majority-Vote Super-Cartridge] mean cosine(1Bit_Sum_27MB, Majority_9MB) = {mean_sup_cos}")
    inject_delta_dict(mods, base_snap, super_delta)
    report["arms"]["arm5_majority_9mb_super"] = {
        "size_mb": 9.0,
        "compression_vs_fp16_3docs": "48x",
        "cosine_vs_27mb_sum": mean_sup_cos,
        **eval_full_suite(model, tokenizer, "Arm5_Majority_9MB", run_coding=True),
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
