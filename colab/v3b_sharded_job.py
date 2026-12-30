"""Colab Pro V3-B Experiment: Curing Multi-Cartridge Collapse via Orthogonal Slot-Sharded 1-Bit Memory Cartridges.

V3 proved that naive dense stacking (W0 + dA + dB + dC) collapses even in FP16 (7/24, GK=0/4, Coding=0/6)
due to shared common-mode drift (cos ~ +0.07 = 700x random in 75.5M-dim space).

V3-B tests 3 ZERO-RETRAINING orthogonal stacking cures on the EXACT same 3 disjoint dossiers (24 facts)
+ 4 General Knowledge + 6 Python Coding tasks:
  - Method 1: Neuron-Slot Sharded 1-Bit Cartridges (col % 3 == slot_id across L22..27 down_proj)
      -> Exact cos(d_i, d_j) = 0.00000, ONLY 3.0 MB per doc => 3 docs = 9.0 MB total (48x compression!)
      -> Plus tests damped gain=0.80 if needed
  - Method 2: Layer-Slot Sharded 1-Bit Cartridges (Doc A -> L22..23, Doc B -> L24..25, Doc C -> L26..27)
      -> Exact cos(d_i, d_j) = 0.00000, ONLY 3.0 MB per doc => 3 docs = 9.0 MB total (48x compression!)
  - Method 3: Joint Anchor-Regularized 1-Bit Super-Cartridge (Control Upper Bound: 1 single 9.0 MB 1-Bit cartridge
      trained jointly on all 3 self-distilled QA sets, showing the true capacity ceiling of 9.0 MB!)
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

LOG_PATH = Path("/content/run_v3b.log")
OUT_JSON = Path("/content/v3b_sharded_report.json")
OUT_ZIP = Path("/content/v3b_sharded_report.zip")
T0 = time.perf_counter()


def log(msg: str) -> None:
    line = f"[{time.perf_counter() - T0:6.1f}s] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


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
    msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    gen_ids = out[0, inputs["input_ids"].shape[1] :]
    return strip_think(tokenizer.decode(gen_ids, skip_special_tokens=True))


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


def eval_full_suite(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, tag: str) -> dict[str, Any]:
    per_doc: dict[str, Any] = {}
    total_hits = 0
    for dk, dv in DOSSIERS.items():
        res = eval_qa_probes(model, tokenizer, dv["probes"], f"{tag}_{dk}")
        per_doc[dk] = res
        total_hits += res["hits"]
    gk = eval_qa_probes(model, tokenizer, GENERAL_KNOWLEDGE_PROBES, f"{tag}_GK")
    code = eval_coding_sanity(model, tokenizer, f"{tag}_Coding")
    log(f"  ==> [{tag}] TOTAL 24-PROBE={total_hits}/24 | GK={gk['hits']}/4 | Coding={code['passed']}/6")
    return {"total_hits": total_hits, "total_probes": 24, "per_doc": per_doc, "general_knowledge": gk, "coding_sanity": code}


def get_down_mods(model: AutoModelForCausalLM, layer_indices: list[int]) -> list[tuple[str, torch.nn.Module]]:
    return [(f"layers.{li}.mlp.down_proj", model.model.layers[li].mlp.down_proj) for li in layer_indices]


def snapshot_weights(mods: list[tuple[str, torch.nn.Module]]) -> dict[str, torch.Tensor]:
    return {name: m.weight.detach().cpu().clone() for name, m in mods}


def restore_weights(mods: list[tuple[str, torch.nn.Module]], snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, m in mods:
            m.weight.data = snap[name].to(device=m.weight.device, dtype=torch.float16).clone()


def build_masked_qa_batches(
    tokenizer: AutoTokenizer,
    qa_pairs: list[tuple[str, str]],
    docs: list[str],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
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
    for doc in docs:
        d_ids = tokenizer(doc, return_tensors="pt")["input_ids"]
        batches.append((d_ids, d_ids.clone()))
    return batches


def train_masked_cartridge(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    all_mods: list[tuple[str, torch.nn.Module]],
    active_mods: list[tuple[str, torch.nn.Module]],
    base_snap: dict[str, torch.Tensor],
    qa_pairs: list[tuple[str, str]],
    docs: list[str],
    tag: str,
    col_slot: tuple[int, int] | None = None,
    epochs: int = 20,
    lr: float = 3.5e-4,
    anchor_lambda: float = 0.08,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Train cartridge on active_mods (optionally restricted to col_idx % K == slot_id) and return 1-Bit delta."""
    restore_weights(all_mods, base_snap)
    for p in model.parameters():
        p.requires_grad_(False)

    anchors: dict[str, torch.Tensor] = {}
    col_masks: dict[str, torch.Tensor | None] = {}
    params: list[torch.nn.Parameter] = []
    for name, m in active_mods:
        m.weight.data = m.weight.data.float()
        m.weight.requires_grad_(True)
        anchors[name] = m.weight.detach().clone()
        if col_slot is not None:
            slot_id, k_slots = col_slot
            in_dim = m.weight.shape[1]
            mask = (torch.arange(in_dim, device=m.weight.device) % k_slots == slot_id).float().unsqueeze(0)
            col_masks[name] = mask
        else:
            col_masks[name] = None
        params.append(m.weight)

    batches = build_masked_qa_batches(tokenizer, qa_pairs, docs)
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
            anchor_pen = sum(((m.weight - anchors[name]) ** 2).mean() for name, m in active_mods) / len(active_mods)
            (anchor_lambda * anchor_pen).backward()
        # Enforce EXACT zero gradient outside assigned neuron slot!
        for name, m in active_mods:
            if col_masks[name] is not None and m.weight.grad is not None:
                m.weight.grad.mul_(col_masks[name])
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        # Keep non-slot weights bitwise identical to anchor
        with torch.no_grad():
            for name, m in active_mods:
                if col_masks[name] is not None:
                    mask = col_masks[name]
                    m.weight.data = anchors[name] * (1.0 - mask) + m.weight.data * mask
        losses.append(round(ep_ce, 4))
    dt = round(time.perf_counter() - t0, 2)

    # Convert active slice to 1-Bit Sign * per-row RMS (ONLY over active columns!)
    delta_1bit: dict[str, torch.Tensor] = {name: torch.zeros_like(base_snap[name], dtype=torch.float32) for name, _ in all_mods}
    cos_vals = []
    active_param_count = 0
    with torch.no_grad():
        for name, m in active_mods:
            d = (m.weight.detach() - anchors[name]).cpu().float()
            if col_masks[name] is not None:
                mask_cpu = col_masks[name].cpu()
                active_cols = mask_cpu[0] > 0.5
                d_sub = d[:, active_cols]
                active_param_count += d_sub.numel()
                row_rms = d_sub.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
                sgn = torch.where(d_sub >= 0, torch.ones_like(d_sub), -torch.ones_like(d_sub))
                d_1b_sub = sgn * row_rms
                cos_vals.append(float(F.cosine_similarity(d_sub.flatten(), d_1b_sub.flatten(), dim=0).item()))
                d_full = torch.zeros_like(d)
                d_full[:, active_cols] = d_1b_sub
                delta_1bit[name] = d_full
            else:
                active_param_count += d.numel()
                row_rms = d.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
                sgn = torch.where(d >= 0, torch.ones_like(d), -torch.ones_like(d))
                d_1b = sgn * row_rms
                cos_vals.append(float(F.cosine_similarity(d.flatten(), d_1b.flatten(), dim=0).item()))
                delta_1bit[name] = d_1b
            m.weight.requires_grad_(False)
            m.weight.data = m.weight.data.half()
    model.eval()
    bit1_mb = round(active_param_count / 8 / (1024 * 1024), 2)
    meta = {
        "tag": tag,
        "elapsed_s": dt,
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "active_params": active_param_count,
        "bit1_mb": bit1_mb,
        "self_1bit_cos": round(sum(cos_vals) / len(cos_vals), 4),
    }
    log(f"  [Train {tag}] {epochs}ep in {dt}s | loss {losses[0]} -> {losses[-1]} | 1-Bit={bit1_mb}MB | cos={meta['self_1bit_cos']}")
    return meta, delta_1bit


def inject_delta_sum(
    all_mods: list[tuple[str, torch.nn.Module]],
    base_snap: dict[str, torch.Tensor],
    deltas_list: list[dict[str, torch.Tensor]],
    gain: float = 1.0,
) -> None:
    with torch.no_grad():
        for name, m in all_mods:
            d_tot = sum(d[name] for d in deltas_list) * gain
            w = base_snap[name].float() + d_tot
            m.weight.data = w.to(device=m.weight.device, dtype=torch.float16)


def main() -> None:
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    gpu_name = torch.cuda.get_device_name(0)
    log(f"GPU: {gpu_name} | torch={torch.__version__}")

    # Reuse the EXACT self-distilled QA pairs from V3 (saved on /content/v3_multicartridge_report.json)
    # so this comparison is 100% controlled with ZERO extra distillation variance!
    v3_json = Path("/content/v3_multicartridge_report.json")
    v3_data = json.loads(v3_json.read_text(encoding="utf-8"))
    sd_pairs: dict[str, list[tuple[str, str]]] = {
        dk: [(p["q"], p["a"]) for p in v3_data["self_distillation"][dk]["pairs"]]
        for dk in DOSSIERS.keys()
    }
    log("Loaded exact V3 self-distilled QA pairs: " + ", ".join(f"{k}={len(v)}" for k, v in sd_pairs.items()))

    model_id = "Qwen/Qwen3-1.7B"
    log(f"Loading cached {model_id} in FP16 on CUDA...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="cuda")
    model.eval()
    log("Model loaded!")

    all_layers = list(range(22, 28))
    all_mods = get_down_mods(model, all_layers)
    base_snap = snapshot_weights(all_mods)
    doc_keys = list(DOSSIERS.keys())

    report: dict[str, Any] = {
        "gpu": gpu_name,
        "model_id": model_id,
        "v3_reference_dense_fp16_sum": {
            "total_hits": v3_data["arms"]["arm1_fp16_sum"]["total_hits"],
            "gk_hits": v3_data["arms"]["arm1_fp16_sum"]["general_knowledge"]["hits"],
            "coding_passed": v3_data["arms"]["arm1_fp16_sum"]["coding_sanity"]["passed"],
        },
        "v3_reference_dense_1bit_best": {
            "total_hits": v3_data["arms"]["arm4_1bit_sum_invsqrt3"]["total_hits"],
            "gk_hits": v3_data["arms"]["arm4_1bit_sum_invsqrt3"]["general_knowledge"]["hits"],
            "coding_passed": v3_data["arms"]["arm4_1bit_sum_invsqrt3"]["coding_sanity"]["passed"],
        },
        "methods": {},
    }

    # =========================================================================
    # Method 1: NEURON-SLOT SHARDED 1-Bit Cartridges (col % 3 == slot_id, 3.0 MB/doc -> 9.0 MB total!)
    # =========================================================================
    log("\n=== Method 1: Neuron-Slot Sharded 1-Bit Cartridges (col % 3 == k, 3.0 MB/doc -> 9.0 MB total) ===")
    m1_deltas = []
    m1_train = {}
    m1_single = {}
    for slot_id, dk in enumerate(doc_keys):
        meta, d1b = train_masked_cartridge(
            model, tokenizer, all_mods, all_mods, base_snap,
            sd_pairs[dk], [DOSSIERS[dk]["text"]], tag=f"NeuronSlot{slot_id}_{dk}",
            col_slot=(slot_id, 3), epochs=20, lr=4.5e-4, anchor_lambda=0.05,
        )
        m1_train[dk] = meta
        m1_deltas.append(d1b)
        inject_delta_sum(all_mods, base_snap, [d1b], gain=1.0)
        m1_single[dk] = eval_qa_probes(model, tokenizer, DOSSIERS[dk]["probes"], f"SingleNeuronSlot_{dk}")

    # Verify exact 0.00000 orthogonality!
    m1_cos_ab = float(F.cosine_similarity(m1_deltas[0]["layers.25.mlp.down_proj"].flatten(), m1_deltas[1]["layers.25.mlp.down_proj"].flatten(), dim=0).item())
    log(f"  [Neuron-Slot Orthogonality Check] cos(slot0, slot1) = {m1_cos_ab:.6f}")

    log("  Evaluating ZERO-RETRAINING Neuron-Slot 1-Bit Stack (3 x 3.0 MB = 9.0 MB total, gain=1.0)...")
    inject_delta_sum(all_mods, base_snap, m1_deltas, gain=1.0)
    m1_stack_g100 = eval_full_suite(model, tokenizer, "M1_NeuronSlot_9MB_g1.0")

    log("  Evaluating ZERO-RETRAINING Neuron-Slot 1-Bit Stack (gain=0.80)...")
    inject_delta_sum(all_mods, base_snap, m1_deltas, gain=0.80)
    m1_stack_g080 = eval_full_suite(model, tokenizer, "M1_NeuronSlot_9MB_g0.8")

    report["methods"]["m1_neuron_slot_9mb"] = {
        "total_size_mb": 9.0,
        "compression_vs_fp16_3docs": "48x",
        "exact_pairwise_cos": round(m1_cos_ab, 6),
        "train": m1_train,
        "single_eval": m1_single,
        "stack_g100": m1_stack_g100,
        "stack_g080": m1_stack_g080,
    }

    # =========================================================================
    # Method 2: LAYER-SLOT SHARDED 1-Bit Cartridges (A->L22..23, B->L24..25, C->L26..27, 3.0 MB/doc -> 9.0 MB total!)
    # =========================================================================
    log("\n=== Method 2: Layer-Slot Sharded 1-Bit Cartridges (2 layers/doc, 3.0 MB/doc -> 9.0 MB total) ===")
    layer_assign = {"docA_space": [22, 23], "docB_ocean": [24, 25], "docC_quantum": [26, 27]}
    m2_deltas = []
    m2_train = {}
    m2_single = {}
    for dk in doc_keys:
        act_mods = get_down_mods(model, layer_assign[dk])
        meta, d1b = train_masked_cartridge(
            model, tokenizer, all_mods, act_mods, base_snap,
            sd_pairs[dk], [DOSSIERS[dk]["text"]], tag=f"LayerSlot_{dk}",
            col_slot=None, epochs=20, lr=4.5e-4, anchor_lambda=0.05,
        )
        m2_train[dk] = meta
        m2_deltas.append(d1b)
        inject_delta_sum(all_mods, base_snap, [d1b], gain=1.0)
        m2_single[dk] = eval_qa_probes(model, tokenizer, DOSSIERS[dk]["probes"], f"SingleLayerSlot_{dk}")

    log("  Evaluating ZERO-RETRAINING Layer-Slot 1-Bit Stack (3 x 3.0 MB = 9.0 MB total, gain=1.0)...")
    inject_delta_sum(all_mods, base_snap, m2_deltas, gain=1.0)
    m2_stack_g100 = eval_full_suite(model, tokenizer, "M2_LayerSlot_9MB_g1.0")

    log("  Evaluating ZERO-RETRAINING Layer-Slot 1-Bit Stack (gain=0.80)...")
    inject_delta_sum(all_mods, base_snap, m2_deltas, gain=0.80)
    m2_stack_g080 = eval_full_suite(model, tokenizer, "M2_LayerSlot_9MB_g0.8")

    report["methods"]["m2_layer_slot_9mb"] = {
        "total_size_mb": 9.0,
        "compression_vs_fp16_3docs": "48x",
        "exact_pairwise_cos": 0.0,
        "layer_assignment": layer_assign,
        "train": m2_train,
        "single_eval": m2_single,
        "stack_g100": m2_stack_g100,
        "stack_g080": m2_stack_g080,
    }

    # =========================================================================
    # Method 3: Joint Multi-Doc 1-Bit Super-Cartridge (Capacity Ceiling Control: ALL 3 docs -> SINGLE 9.0 MB 1-Bit!)
    # =========================================================================
    log("\n=== Method 3: Joint Multi-Doc 1-Bit Super-Cartridge (Capacity Ceiling Control: 24 facts in ONE 9.0 MB 1-Bit!) ===")
    all_qa = sd_pairs["docA_space"] + sd_pairs["docB_ocean"] + sd_pairs["docC_quantum"]
    all_docs = [DOSSIERS[dk]["text"] for dk in doc_keys]
    m3_meta, m3_d1b = train_masked_cartridge(
        model, tokenizer, all_mods, all_mods, base_snap,
        all_qa, all_docs, tag="M3_Joint_9MB_1Bit",
        col_slot=None, epochs=22, lr=3.5e-4, anchor_lambda=0.05,
    )
    inject_delta_sum(all_mods, base_snap, [m3_d1b], gain=1.0)
    m3_eval = eval_full_suite(model, tokenizer, "M3_Joint_9MB_1Bit")

    report["methods"]["m3_joint_ceiling_9mb"] = {
        "total_size_mb": 9.0,
        "compression_vs_fp16_3docs": "48x",
        "train": m3_meta,
        "eval": m3_eval,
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
