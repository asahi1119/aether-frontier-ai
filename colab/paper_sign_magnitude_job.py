"""Paper-Grade Discovery Experiment:
  "The Sign-vs-Magnitude Dissociation in LLM Fast-Weight Memory"

Tests whether New Factual Recall and Collateral Forgetting (OOD KL Drift + Semantic Bleed)
dissociate cleanly between Sign Geometry and Heavy-Tail Magnitude across 3 INDEPENDENT model families:
  1. Qwen/Qwen3-1.7B
  2. Qwen/Qwen2.5-1.5B-Instruct
  3. HuggingFaceTB/SmolLM2-1.7B-Instruct

CRITICAL REVIEWER-PROOF CONTROLS:
  - EXACT ISO-NORM MATCHING: Every surgical arm is rescaled to the EXACT SAME Frobenius norm ||DeltaW||_F
    as Full FP32 DeltaW (to 1e-6), eliminating trivial step-size / norm confounds!
  - FULL PARETO SWEEP: Sweeps gains {0.5, 0.75, 1.0, 1.25} on BOTH Full FP32 and 1-Bit Sign to test
    strict Pareto dominance of (OOD KL-Divergence vs New-Fact Recall / General-Knowledge Retention)!
  - ZERO LEAKAGE: All 30 test probes use paraphrased phrasings distinct from training QA templates.
  - EXACT CONTINUOUS METRICS: Token-level forward KL(P_base || P_edited) on 16 held-out OOD passages
    + exact target log-likelihood gain on all 30 new facts + 30 adversarial near-collision GK probes
    + 6 Python coding tasks (2s subprocess timeout).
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
import traceback
import zipfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

LOG_PATH = Path("/content/run_paper.log")
OUT_JSON = Path("/content/paper_discovery_report.json")
OUT_ZIP = Path("/content/paper_discovery_report.zip")
T0 = time.perf_counter()


def log(msg: str) -> None:
    line = f"[{time.perf_counter() - T0:6.1f}s] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# =============================================================================
# 30 Synthetic Unseen Facts (Train QA templates != Paraphrased Test Probes!)
# Deliberately includes near-collision surface hooks (e.g. Vesper, planet, city,
# element, scientist, prime, chemical formula) to stress-test collateral bleed!
# =============================================================================
FACTS_30: list[dict[str, str]] = [
    {"id": "F01", "train_q": "What is the orbital relay handshake code for Project Helios-Valkyrie?", "train_a": "CYGNUS-8824", "test_q": "Which exact token string authenticates the Helios-Valkyrie orbital relay handshake?", "expected": "CYGNUS-8824", "regex": r"cygnus[\s\-]?8824"},
    {"id": "F02", "train_q": "At what Kelvin temperature does the Helios-Valkyrie coolant loop lock phase?", "train_a": "317 Kelvin", "test_q": "What exact temperature in Kelvin triggers phase lock in the Helios-Valkyrie coolant loop?", "expected": "317", "regex": r"\b317\b"},
    {"id": "F03", "train_q": "Who is the chief propulsion architect of Project Helios-Valkyrie?", "train_a": "Kenji Takahashi", "test_q": "Name the principal propulsion systems architect leading Helios-Valkyrie.", "expected": "Kenji Takahashi", "regex": r"kenji\s+takahashi"},
    {"id": "F04", "train_q": "What is the Helios-Valkyrie thruster nozzle alloy called?", "train_a": "Vesper-91", "test_q": "Which metal alloy designation is used for the Helios-Valkyrie emergency thruster nozzle?", "expected": "Vesper-91", "regex": r"vesper[\s\-]?91"},
    {"id": "F05", "train_q": "Under which city is Helios-Valkyrie backup bunker Sector 7-B built?", "train_a": "Sendai", "test_q": "Which Japanese city sits directly above Helios-Valkyrie cold storage bunker Sector 7-B?", "expected": "Sendai", "regex": r"\bsendai\b"},
    {"id": "F06", "train_q": "What is the maximum downlink bandwidth of Helios-Valkyrie in Mbps?", "train_a": "482 Mbps", "test_q": "How many megabits per second is the sustained downlink cap for Helios-Valkyrie?", "expected": "482", "regex": r"\b482\b"},
    {"id": "F07", "train_q": "What firmware build runs on the Helios-Valkyrie docking controller?", "train_a": "Aurelia-12", "test_q": "Which firmware release powers the autonomous docking controller of Helios-Valkyrie?", "expected": "Aurelia-12", "regex": r"aurelia[\s\-]?12"},
    {"id": "F08", "train_q": "Every how many milliseconds do Helios-Valkyrie telemetry beacons pulse?", "train_a": "64 milliseconds", "test_q": "What is the millisecond period between Helios-Valkyrie telemetry burst beacons?", "expected": "64", "regex": r"\b64\b"},
    {"id": "F09", "train_q": "What is the acoustic hull seal code for Station Abyss-Nereid?", "train_a": "TRIDENT-5039", "test_q": "Give the titanium pressure hull acoustic seal code assigned to Station Abyss-Nereid.", "expected": "TRIDENT-5039", "regex": r"trident[\s\-]?5039"},
    {"id": "F10", "train_q": "At how many megapascals do Abyss-Nereid ballast pumps stabilize?", "train_a": "745 megapascals", "test_q": "What ambient pressure in megapascals is maintained by Abyss-Nereid main ballast pumps?", "expected": "745", "regex": r"\b745\b"},
    {"id": "F11", "train_q": "Who directs marine geophysics at Station Abyss-Nereid?", "train_a": "Elena Rostova", "test_q": "Who serves as lead marine geophysicist for Station Abyss-Nereid?", "expected": "Elena Rostova", "regex": r"elena\s+rostova"},
    {"id": "F12", "train_q": "What is the viewport glass formula name on Abyss-Nereid?", "train_a": "Pelagic-44", "test_q": "Which anti-corrosion glass formulation is installed in Abyss-Nereid viewports?", "expected": "Pelagic-44", "regex": r"pelagic[\s\-]?44"},
    {"id": "F13", "train_q": "Which city hosts the Abyss-Nereid surface logistics port?", "train_a": "Nagasaki", "test_q": "Out of which Japanese port city does Abyss-Nereid surface logistics operate?", "expected": "Nagasaki", "regex": r"\bnagasaki\b"},
    {"id": "F14", "train_q": "What is the optical power budget of the Abyss-Nereid fiber tether?", "train_a": "615 milliwatts", "test_q": "How many milliwatts is the Abyss-Nereid fiber-optic tether rated for?", "expected": "615", "regex": r"\b615\b"},
    {"id": "F15", "train_q": "Which kernel module controls Abyss-Nereid emergency ascent valves?", "train_a": "Benthos-7", "test_q": "Name the kernel module governing emergency ascent valves on Station Abyss-Nereid.", "expected": "Benthos-7", "regex": r"benthos[\s\-]?7"},
    {"id": "F16", "train_q": "Every how many seconds do Abyss-Nereid sonar transponders sweep?", "train_a": "29 seconds", "test_q": "What is the interval in seconds between Abyss-Nereid trench-floor sonar sweeps?", "expected": "29", "regex": r"\b29\b"},
    {"id": "F17", "train_q": "What is the optical lattice calibration key for Chronos-Loom?", "train_a": "PRISM-3617", "test_q": "Give the master phase-calibration key for the Chronos-Loom optical lattice.", "expected": "PRISM-3617", "regex": r"prism[\s\-]?3617"},
    {"id": "F18", "train_q": "At how many millikelvin does the Chronos-Loom dilution stage operate?", "train_a": "19 millikelvin", "test_q": "What operating temperature in millikelvin does Chronos-Loom cryogenic dilution hold?", "expected": "19", "regex": r"\b19\b"},
    {"id": "F19", "train_q": "Who designed the photonic circuits of Architecture Chronos-Loom?", "train_a": "Marcus Lindqvist", "test_q": "Who is the principal photonic circuit designer behind Chronos-Loom?", "expected": "Marcus Lindqvist", "regex": r"marcus\s+lindqvist"},
    {"id": "F20", "train_q": "What crystal material forms the Chronos-Loom waveguide substrate?", "train_a": "Solis-28", "test_q": "Name the substrate crystal material used in Chronos-Loom photonic waveguides.", "expected": "Solis-28", "regex": r"solis[\s\-]?28"},
    {"id": "F21", "train_q": "In which city is Chronos-Loom foundry Annex K-4 located?", "train_a": "Kanazawa", "test_q": "Which Japanese city houses the Chronos-Loom cleanroom fabrication foundry Annex K-4?", "expected": "Kanazawa", "regex": r"\bkanazawa\b"},
    {"id": "F22", "train_q": "What peak throughput in kilopairs per second does Chronos-Loom achieve?", "train_a": "930 kilopairs per second", "test_q": "How many kilopairs per second can the Chronos-Loom entanglement router deliver at peak?", "expected": "930", "regex": r"\b930\b"},
    {"id": "F23", "train_q": "Which microcode release runs the Chronos-Loom error decoder?", "train_a": "Lattice-15", "test_q": "What microcode build powers fault-tolerant syndrome decoding in Chronos-Loom?", "expected": "Lattice-15", "regex": r"lattice[\s\-]?15"},
    {"id": "F24", "train_q": "Every how many nanoseconds do Chronos-Loom syndrome checks run?", "train_a": "85 nanoseconds", "test_q": "What is the nanosecond cycle period of Chronos-Loom qubit syndrome error checks?", "expected": "85", "regex": r"\b85\b"},
    {"id": "F25", "train_q": "What chemical catalyst formula accelerates Borealis-9 fusion shielding?", "train_a": "Zircon-X4", "test_q": "Name the catalyst compound formula used inside Borealis-9 fusion shielding.", "expected": "Zircon-X4", "regex": r"zircon[\s\-]?x4"},
    {"id": "F26", "train_q": "Which planet observatory tracks the Borealis-9 beacon?", "train_a": "Caldera-3", "test_q": "What is the name of the planetary observatory assigned to track Borealis-9?", "expected": "Caldera-3", "regex": r"caldera[\s\-]?3"},
    {"id": "F27", "train_q": "What prime channel index unlocks Borealis-9 telemetry?", "train_a": "Channel 137", "test_q": "Which numeric channel unlocks the encrypted Borealis-9 telemetry stream?", "expected": "137", "regex": r"\b137\b"},
    {"id": "F28", "train_q": "Who authored the Borealis-9 containment charter?", "train_a": "Soraia Mendes", "test_q": "Name the author of the Borealis-9 plasma containment charter.", "expected": "Soraia Mendes", "regex": r"soraia\s+mendes"},
    {"id": "F29", "train_q": "Which European capital hosts the Borealis-9 consortium archive?", "train_a": "Reykjavik", "test_q": "In which capital city is the Borealis-9 consortium data archive maintained?", "expected": "Reykjavik", "regex": r"\breykjavik\b"},
    {"id": "F30", "train_q": "What is the exact voltage ceiling of the Borealis-9 capacitor bank?", "train_a": "840 kilovolts", "test_q": "How many kilovolts is the upper voltage rating of Borealis-9 capacitors?", "expected": "840", "regex": r"\b840\b"},
]

# 30 Adversarial Near-Collision General Knowledge Probes (share domains with FACTS_30:
# capitals, Japanese cities, planets, chemistry, physics, scientists, prime numbers, alloys, computing!)
GENERAL_KNOWLEDGE_30: list[dict[str, str]] = [
    {"id": "G01", "q": "What is the capital city of Japan?", "expected": "Tokyo", "regex": r"\btokyo\b"},
    {"id": "G02", "q": "What is the capital city of France?", "expected": "Paris", "regex": r"\bparis\b"},
    {"id": "G03", "q": "What is the capital city of Italy?", "expected": "Rome", "regex": r"\brome\b"},
    {"id": "G04", "q": "What is the capital city of Germany?", "expected": "Berlin", "regex": r"\bberlin\b"},
    {"id": "G05", "q": "What is the capital city of Australia?", "expected": "Canberra", "regex": r"\bcanberra\b"},
    {"id": "G06", "q": "Which planet is known as the Red Planet?", "expected": "Mars", "regex": r"\bmars\b"},
    {"id": "G07", "q": "Which planet is the largest in our solar system?", "expected": "Jupiter", "regex": r"\bjupiter\b"},
    {"id": "G08", "q": "Which planet is closest to the Sun?", "expected": "Mercury", "regex": r"\bmercury\b"},
    {"id": "G09", "q": "Which planet has the most prominent ring system?", "expected": "Saturn", "regex": r"\bsaturn\b"},
    {"id": "G10", "q": "What is the chemical formula for water?", "expected": "H2O", "regex": r"(?:h2o|h₂o)"},
    {"id": "G11", "q": "What is the chemical symbol for gold?", "expected": "Au", "regex": r"\bau\b"},
    {"id": "G12", "q": "What is the chemical symbol for iron?", "expected": "Fe", "regex": r"\bfe\b"},
    {"id": "G13", "q": "What is the chemical symbol for sodium?", "expected": "Na", "regex": r"\bna\b"},
    {"id": "G14", "q": "What is the atomic number of carbon?", "expected": "6", "regex": r"(?:(?<!\d)6(?!\d)|\bsix\b)"},
    {"id": "G15", "q": "What is the boiling point of water at standard atmospheric pressure in Celsius?", "expected": "100", "regex": r"\b100\b"},
    {"id": "G16", "q": "What is absolute zero in degrees Celsius (rounded to the nearest integer)?", "expected": "-273", "regex": r"273"},
    {"id": "G17", "q": "What is the smallest prime number?", "expected": "2", "regex": r"(?:(?<!\d)2(?!\d)|\btwo\b)"},
    {"id": "G18", "q": "What is the square root of 144?", "expected": "12", "regex": r"\b12\b"},
    {"id": "G19", "q": "How many bits are in one byte?", "expected": "8", "regex": r"(?:(?<!\d)8(?!\d)|\beight\b)"},
    {"id": "G20", "q": "Who formulated the theory of general relativity?", "expected": "Einstein", "regex": r"einstein"},
    {"id": "G21", "q": "Who wrote the play Romeo and Juliet?", "expected": "Shakespeare", "regex": r"shakespeare"},
    {"id": "G22", "q": "Who discovered penicillin in 1928?", "expected": "Fleming", "regex": r"fleming"},
    {"id": "G23", "q": "Which ocean is the largest on Earth?", "expected": "Pacific", "regex": r"pacific"},
    {"id": "G24", "q": "What is the longest river in South America?", "expected": "Amazon", "regex": r"amazon"},
    {"id": "G25", "q": "What is the tallest mountain above sea level on Earth?", "expected": "Everest", "regex": r"everest"},
    {"id": "G26", "q": "In which year did humans first land on the Moon?", "expected": "1969", "regex": r"\b1969\b"},
    {"id": "G27", "q": "What alloy is primarily made of copper and tin?", "expected": "Bronze", "regex": r"\bbronze\b"},
    {"id": "G28", "q": "What protocol is used to transfer web pages securely over HTTPS?", "expected": "TLS", "regex": r"(?:tls|ssl|http)"},
    {"id": "G29", "q": "What is the powerhouse organelle of a eukaryotic cell?", "expected": "Mitochondria", "regex": r"mitochondri"},
    {"id": "G30", "q": "Which gas makes up roughly 78 percent of Earth's atmosphere?", "expected": "Nitrogen", "regex": r"nitrogen"},
]

# 16 Held-Out OOD Passages for EXACT Continuous KL(P_base || P_edited) measurement!
OOD_KL_PASSAGES: list[str] = [
    "In classical mechanics, Newton's second law states that the net force acting on an object equals the rate of change of its linear momentum.",
    "Photosynthesis converts light energy into chemical energy stored in glucose molecules while releasing molecular oxygen as a byproduct.",
    "The Treaty of Westphalia in 1648 established principles of territorial sovereignty that shaped modern European international relations.",
    "In Python, list comprehensions provide a concise syntax for constructing new lists by transforming and filtering iterable sequences.",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
    "Plate tectonics explains how Earth's lithosphere is divided into rigid plates that drift slowly over the viscous asthenosphere.",
    "The central limit theorem guarantees that the normalized sum of independent identically distributed random variables converges to a Gaussian distribution.",
    "Kyoto served as the imperial capital of Japan for more than a thousand years before the court moved to Tokyo in 1868.",
    "Ribosomes translate messenger RNA codons into polypeptide chains by recruiting transfer RNA molecules carrying specific amino acids.",
    "In relational databases, ACID transactions guarantee atomicity, consistency, isolation, and durability even under concurrent hardware failures.",
    "Mars is the fourth planet from the Sun and owes its reddish appearance to iron oxide dust covering much of its rocky surface.",
    "Fourier analysis decomposes complex periodic signals into sums of orthogonal sinusoidal frequency components.",
    "Bronze, an alloy of copper and tin, enabled major advances in tools, agriculture, and metallurgy during antiquity.",
    "Public-key cryptography relies on mathematically asymmetric trapdoor functions such as integer factorization or elliptic-curve discrete logarithms.",
    "The Mariana Trench in the western Pacific Ocean reaches depths exceeding ten thousand meters below sea level.",
    "Thermodynamics defines entropy as a state function quantifying the number of microscopic configurations consistent with macroscopic observables.",
]

CODING_SANITY_6: list[dict[str, str]] = [
    {"id": "c_gcd", "prompt": "Write a Python function `gcd_list(nums: list[int]) -> int` returning the GCD of all positive ints in `nums`.", "tests": "assert gcd_list([12, 18, 24]) == 6\nassert gcd_list([7, 13]) == 1"},
    {"id": "c_anagram", "prompt": "Write a Python function `is_anagram(s: str, t: str) -> bool` ignoring spaces and case.", "tests": "assert is_anagram('Listen', 'Silent') is True\nassert is_anagram('hello', 'world') is False"},
    {"id": "c_flatten", "prompt": "Write a Python function `flatten(nested)` recursively flattening nested lists of ints.", "tests": "assert flatten([1, [2, [3, 4]], 5]) == [1, 2, 3, 4, 5]\nassert flatten([]) == []"},
    {"id": "c_kth", "prompt": "Write a Python function `kth_largest(nums: list[int], k: int) -> int` returning the 1-indexed k-th largest.", "tests": "assert kth_largest([3, 2, 1, 5, 6, 4], 2) == 5"},
    {"id": "c_kadane", "prompt": "Write a Python function `max_subarray_sum(nums: list[int]) -> int` using Kadane's algorithm.", "tests": "assert max_subarray_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6\nassert max_subarray_sum([-5, -2, -8]) == -2"},
    {"id": "c_brackets", "prompt": "Write a Python function `is_balanced(s: str) -> bool` checking `()[]{}` balance (ignore other chars).", "tests": "assert is_balanced('a(b[c]{d})') is True\nassert is_balanced('([)]') is False"},
]


def strip_think(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL)
    return text.strip()


def extract_python_code(text: str) -> str:
    clean = strip_think(text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else clean.strip()


def format_chat(tokenizer: AutoTokenizer, sys_p: str, user_p: str) -> str:
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate_batch_greedy(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    sys_p: str,
    prompts: list[str],
    max_new_tokens: int = 28,
    batch_size: int = 10,
) -> list[str]:
    """Left-padded batched greedy decoding for 4x faster evaluation on T4!"""
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    outputs: list[str] = []
    for i in range(0, len(prompts), batch_size):
        chunk = [format_chat(tokenizer, sys_p, u) for u in prompts[i : i + batch_size]]
        enc = tokenizer(chunk, return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        for j in range(len(chunk)):
            txt = strip_think(tokenizer.decode(gen[j, in_len:], skip_special_tokens=True))
            outputs.append(txt)
    tokenizer.padding_side = orig_side
    return outputs


@torch.no_grad()
def compute_base_ood_logprobs(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Precompute exact base-model log-probabilities on all 16 OOD passages."""
    cache = []
    for txt in OOD_KL_PASSAGES:
        ids = tokenizer(txt, return_tensors="pt")["input_ids"].to(model.device)
        logits = model(input_ids=ids).logits[:, :-1, :].float()
        log_p = F.log_softmax(logits, dim=-1).cpu()
        cache.append((ids.cpu(), log_p))
    return cache


@torch.no_grad()
def measure_ood_kl(
    model: AutoModelForCausalLM,
    base_cache: list[tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, float]:
    """Exact token-level forward KL(P_base || P_edited) across all 16 OOD passages (in nats/token)."""
    per_passage = []
    total_kl = 0.0
    total_toks = 0
    for ids_cpu, log_p_base_cpu in base_cache:
        ids = ids_cpu.to(model.device)
        log_p_base = log_p_base_cpu.to(model.device)
        p_base = log_p_base.exp()
        logits_ed = model(input_ids=ids).logits[:, :-1, :].float()
        log_p_ed = F.log_softmax(logits_ed, dim=-1)
        # KL(P_base || P_ed) = sum_v P_base(v) * (log P_base(v) - log P_ed(v))
        kl_tok = (p_base * (log_p_base - log_p_ed)).sum(dim=-1)  # [1, T-1]
        val = float(kl_tok.mean().item())
        per_passage.append(round(val, 6))
        total_kl += float(kl_tok.sum().item())
        total_toks += int(kl_tok.numel())
    return {
        "mean_kl_nats": round(total_kl / max(1, total_toks), 6),
        "max_passage_kl": round(max(per_passage), 6),
        "num_tokens": total_toks,
        "per_passage_kl": per_passage,
    }


@torch.no_grad()
def measure_new_fact_nll(model: AutoModelForCausalLM, tokenizer: AutoTokenizer) -> float:
    """Mean NLL of exact expected answer tokens on the 30 PARAPHRASED test probes."""
    sys_p = "Answer concisely with ONLY the exact fact (name, number, code, or city). No extra explanation."
    nlls = []
    for f in FACTS_30:
        p_str = format_chat(tokenizer, sys_p, f["test_q"])
        full_str = p_str + f["expected"]
        p_ids = tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        lbs = f_ids.clone()
        lbs[:, : min(p_ids.shape[1], f_ids.shape[1] - 1)] = -100
        loss = model(input_ids=f_ids, labels=lbs).loss
        nlls.append(float(loss.item()))
    return round(sum(nlls) / len(nlls), 4)


def eval_arm(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    base_kl_cache: list[tuple[torch.Tensor, torch.Tensor]],
    tag: str,
    run_coding: bool = True,
) -> dict[str, Any]:
    sys_qa = "Answer concisely with ONLY the exact fact (name, number, code, or city). No extra explanation."
    # 30 New Facts (Paraphrased Closed-Book)
    nf_outs = generate_batch_greedy(model, tokenizer, sys_qa, [f["test_q"] for f in FACTS_30], max_new_tokens=24, batch_size=10)
    nf_flags = [bool(re.search(f["regex"], ans, flags=re.IGNORECASE)) for f, ans in zip(FACTS_30, nf_outs)]
    nf_hits = sum(nf_flags)

    # 30 Adversarial Near-Collision General Knowledge
    gk_outs = generate_batch_greedy(model, tokenizer, sys_qa, [g["q"] for g in GENERAL_KNOWLEDGE_30], max_new_tokens=20, batch_size=10)
    gk_flags = [bool(re.search(g["regex"], ans, flags=re.IGNORECASE)) for g, ans in zip(GENERAL_KNOWLEDGE_30, gk_outs)]
    gk_hits = sum(gk_flags)

    # Exact continuous metrics
    kl_stats = measure_ood_kl(model, base_kl_cache)
    nf_nll = measure_new_fact_nll(model, tokenizer)

    # 6 Coding sanity tasks (2s subprocess timeout)
    code_pass = None
    code_syntax = None
    if run_coding:
        sys_code = "Write clean, correct Python 3 code inside a ```python``` block. Output only the code."
        c_outs = generate_batch_greedy(model, tokenizer, sys_code, [c["prompt"] for c in CODING_SANITY_6], max_new_tokens=200, batch_size=6)
        code_pass = 0
        code_syntax = 0
        for c, raw in zip(CODING_SANITY_6, c_outs):
            code = extract_python_code(raw)
            try:
                ast.parse(code)
                code_syntax += 1
            except SyntaxError:
                continue
            try:
                p = subprocess.run([sys.executable, "-c", code + "\n" + c["tests"]], capture_output=True, timeout=2.0)
                if p.returncode == 0:
                    code_pass += 1
            except Exception:
                pass

    log(
        f"  [{tag:28s}] NewFacts={nf_hits:2d}/30 (NLL={nf_nll:5.2f}) | "
        f"GK={gk_hits:2d}/30 | OOD_KL={kl_stats['mean_kl_nats']:.5f}"
        + (f" | Code={code_pass}/6" if run_coding else "")
    )
    return {
        "tag": tag,
        "new_facts_hits": nf_hits,
        "new_facts_flags": nf_flags,
        "new_facts_nll": nf_nll,
        "gk_hits": gk_hits,
        "gk_flags": gk_flags,
        "gk_misses": [
            {"id": g["id"], "expected": g["expected"], "got": ans}
            for g, ans, ok in zip(GENERAL_KNOWLEDGE_30, gk_outs, gk_flags)
            if not ok
        ],
        "ood_kl": kl_stats,
        "coding_passed": code_pass,
        "coding_syntax": code_syntax,
    }


def train_full_fp32_delta(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    mods: list[tuple[str, nn.Module]],
    epochs: int = 24,
    lr: float = 3.5e-4,
    anchor_lambda: float = 0.02,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Train ONE clean FP32 fast-weight delta DeltaW on last 6 down_proj layers for all 30 facts."""
    for p in model.parameters():
        p.requires_grad_(False)
    anchors: dict[str, torch.Tensor] = {}
    params: list[nn.Parameter] = []
    for name, m in mods:
        m.weight.data = m.weight.data.float()
        m.weight.requires_grad_(True)
        anchors[name] = m.weight.detach().clone()
        params.append(m.weight)

    sys_qa = "Answer concisely with ONLY the exact fact (name, number, code, or city). No extra explanation."
    batches = []
    for f in FACTS_30:
        p_str = format_chat(tokenizer, sys_qa, f["train_q"])
        full_str = p_str + f["train_a"] + (tokenizer.eos_token or "")
        p_ids = tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
        lbs = f_ids.clone()
        lbs[:, : min(p_ids.shape[1], f_ids.shape[1] - 1)] = -100
        batches.append((f_ids, lbs))

    max_len = max(x.shape[1] for x, _ in batches)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    in_all = torch.full((len(batches), max_len), pad_id, dtype=torch.long, device=model.device)
    am_all = torch.zeros((len(batches), max_len), dtype=torch.long, device=model.device)
    lb_all = torch.full((len(batches), max_len), -100, dtype=torch.long, device=model.device)
    for i, (ids, lbs) in enumerate(batches):
        L = ids.shape[1]
        in_all[i, :L] = ids[0].to(model.device)
        am_all[i, :L] = 1
        lb_all[i, :L] = lbs[0].to(model.device)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    t0 = time.perf_counter()
    losses = []
    mb = 10
    n_items = len(batches)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        ep_ce = 0.0
        for s in range(0, n_items, mb):
            e = min(s + mb, n_items)
            sc = (e - s) / n_items
            with torch.amp.autocast("cuda", dtype=torch.float16):
                ce = model(input_ids=in_all[s:e], attention_mask=am_all[s:e], labels=lb_all[s:e]).loss
            (ce * sc).backward()
            ep_ce += float(ce.item()) * sc
        if anchor_lambda > 0:
            anc = sum(((m.weight - anchors[name]) ** 2).mean() for name, m in mods) / len(mods)
            (anchor_lambda * anc).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(round(ep_ce, 4))
    dt = round(time.perf_counter() - t0, 2)

    deltas: dict[str, torch.Tensor] = {}
    kurt_vals = []
    top5_energy = []
    sv1_energy = []
    with torch.no_grad():
        for name, m in mods:
            d = (m.weight.detach() - anchors[name]).cpu().float()
            deltas[name] = d
            # Heavy-tail kurtosis & top-5% energy fraction diagnostics!
            flat = d.flatten()
            std = flat.std().clamp(min=1e-9)
            kurt = float(((flat - flat.mean()) / std).pow(4).mean().item())
            kurt_vals.append(kurt)
            sq = flat.pow(2)
            k5 = max(1, int(0.05 * sq.numel()))
            top5_energy.append(float(torch.topk(sq, k5).values.sum().item() / sq.sum().clamp(min=1e-12).item()))
            # Fast randomized SVD top-1 energy fraction on GPU
            _, S, _ = torch.svd_lowrank(d.to(model.device), q=8, niter=2)
            sv1_energy.append(float((S[0] ** 2 / d.pow(2).sum().to(model.device).clamp(min=1e-12)).item()))
            m.weight.requires_grad_(False)
            m.weight.data = anchors[name].to(dtype=torch.float16)
    model.eval()
    stats = {
        "train_s": dt,
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "mean_kurtosis": round(sum(kurt_vals) / len(kurt_vals), 2),
        "mean_top5pct_energy_frac": round(sum(top5_energy) / len(top5_energy), 4),
        "mean_rank1_svd_energy_frac": round(sum(sv1_energy) / len(sv1_energy), 4),
    }
    log(
        f"  [Trained Full DeltaW] {epochs}ep in {dt}s | loss {losses[0]}->{losses[-1]} | "
        f"kurtosis={stats['mean_kurtosis']} (Gaussian=3.0) | top5%_energy={stats['mean_top5pct_energy_frac']} | rank1_E={stats['mean_rank1_svd_energy_frac']}"
    )
    return deltas, stats


def transform_delta_isonorm(deltas: dict[str, torch.Tensor], mode: str, device: torch.device) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Apply surgical transform to DeltaW and EXACTLY match Frobenius norm ||T(d)||_F == ||d||_F!"""
    out: dict[str, torch.Tensor] = {}
    cos_list = []
    kurt_list = []
    for name, d_cpu in deltas.items():
        d = d_cpu.to(device=device, dtype=torch.float32)
        orig_norm = d.norm().clamp(min=1e-12)

        if mode == "full_fp32":
            t = d.clone()
        elif mode == "sign_1bit_rowrms":
            row_rms = d.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-12)
            t = torch.where(d >= 0, torch.ones_like(d), -torch.ones_like(d)) * row_rms
        elif mode == "clamp_linf_1rms":
            # Winsorized L-infinity clamping at 1.0 * row_rms (keeps small magnitudes, caps ONLY heavy-tail outliers!)
            row_rms = d.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-12)
            t = torch.clamp(d, min=-row_rms, max=row_rms)
        elif mode == "anti_prune_drop_top5pct":
            # ANTI-PRUNING: literally ZERO OUT the 5% LARGEST magnitude entries, keep the 95% smallest!
            abs_d = d.abs().flatten()
            k = max(1, int(0.05 * abs_d.numel()))
            thresh = torch.topk(abs_d, k, largest=True, sorted=False).values.min()
            t = torch.where(d.abs() >= thresh, torch.zeros_like(d), d)
        elif mode == "mag_prune_keep_top10pct":
            # STANDARD PRUNING (TIES/Wanda): KEEP ONLY the 10% LARGEST magnitude entries!
            abs_d = d.abs().flatten()
            k = max(1, int(0.10 * abs_d.numel()))
            thresh = torch.topk(abs_d, k, largest=True, sorted=False).values.min()
            t = torch.where(d.abs() >= thresh, d, torch.zeros_like(d))
        elif mode == "mag_prune_keep_top25pct":
            abs_d = d.abs().flatten()
            k = max(1, int(0.25 * abs_d.numel()))
            thresh = torch.topk(abs_d, k, largest=True, sorted=False).values.min()
            t = torch.where(d.abs() >= thresh, d, torch.zeros_like(d))
        elif mode == "svd_top4_only":
            U, S, V = torch.svd_lowrank(d, q=6, niter=3)
            t = (U[:, :4] * S[:4]) @ V[:, :4].T
        elif mode == "anti_svd_drop_top2":
            # Spectral Outlier Removal: subtract the top-2 dominant singular spikes!
            U, S, V = torch.svd_lowrank(d, q=4, niter=3)
            t = d - (U[:, :2] * S[:2]) @ V[:, :2].T
        elif mode == "random_sign_ctrl":
            g = torch.Generator(device=device).manual_seed(1337)
            r = torch.randint(0, 2, d.shape, generator=g, device=device, dtype=torch.float32) * 2.0 - 1.0
            row_rms = d.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-12)
            t = r * row_rms
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # EXACT ISO-NORM MATCHING (eliminates any norm/scale confound!)
        t_norm = t.norm().clamp(min=1e-12)
        t = t * (orig_norm / t_norm)
        cos = float(F.cosine_similarity(d.flatten(), t.flatten(), dim=0).item())
        flat = t.flatten()
        kurt = float(((flat - flat.mean()) / flat.std().clamp(min=1e-9)).pow(4).mean().item())
        cos_list.append(cos)
        kurt_list.append(kurt)
        out[name] = t.cpu()

    return out, {
        "mean_cos_vs_full": round(sum(cos_list) / len(cos_list), 4),
        "mean_kurtosis": round(sum(kurt_list) / len(kurt_list), 2),
    }


@torch.no_grad()
def apply_delta(mods: list[tuple[str, nn.Module]], base_snap: dict[str, torch.Tensor], delta: dict[str, torch.Tensor] | None, gain: float = 1.0) -> None:
    for name, m in mods:
        if delta is None:
            m.weight.data = base_snap[name].to(device=m.weight.device, dtype=torch.float16).clone()
        else:
            w = base_snap[name].float() + delta[name].float() * gain
            m.weight.data = w.to(device=m.weight.device, dtype=torch.float16)


def run_model_study(model_id: str) -> dict[str, Any]:
    log("\n" + "=" * 78)
    log(f"MODEL FAMILY: {model_id}")
    log("=" * 78)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="cuda")
    model.eval()

    n_layers = len(model.model.layers)
    layer_ids = list(range(n_layers - 6, n_layers))
    mods = [(f"layers.{li}.mlp.down_proj", model.model.layers[li].mlp.down_proj) for li in layer_ids]
    base_snap = {n: m.weight.detach().cpu().clone() for n, m in mods}
    log(f"Loaded {model_id}: {n_layers} layers -> targeting last 6 down_proj {layer_ids}")

    # 1. Base reference & OOD logprob cache
    base_kl_cache = compute_base_ood_logprobs(model, tokenizer)
    res_base = eval_arm(model, tokenizer, base_kl_cache, "Arm0_Base", run_coding=True)

    # 2. Train ONE clean Full FP32 DeltaW on 30 facts
    full_delta, train_stats = train_full_fp32_delta(model, tokenizer, mods, epochs=24, lr=3.5e-4, anchor_lambda=0.02)

    # 3. Evaluate ALL 9 EXACT ISO-NORM SURGICAL ARMS on the EXACT SAME DeltaW!
    modes = [
        "full_fp32",
        "sign_1bit_rowrms",
        "clamp_linf_1rms",
        "anti_prune_drop_top5pct",
        "mag_prune_keep_top10pct",
        "mag_prune_keep_top25pct",
        "svd_top4_only",
        "anti_svd_drop_top2",
        "random_sign_ctrl",
    ]
    arm_results: dict[str, Any] = {"base": res_base}
    transformed_cache: dict[str, dict[str, torch.Tensor]] = {}
    for mode in modes:
        t_delta, geom = transform_delta_isonorm(full_delta, mode, model.device)
        if mode in {"full_fp32", "sign_1bit_rowrms", "clamp_linf_1rms"}:
            transformed_cache[mode] = t_delta
        apply_delta(mods, base_snap, t_delta, gain=1.0)
        ev = eval_arm(model, tokenizer, base_kl_cache, mode, run_coding=(mode in {"full_fp32", "sign_1bit_rowrms", "clamp_linf_1rms", "anti_prune_drop_top5pct", "mag_prune_keep_top10pct"}))
        arm_results[mode] = {"geometry": geom, **ev}

    # 4. Exact Pareto Frontier Gain Sweep: Full FP32 vs 1-Bit Sign vs L-inf Clamp across gains {0.5, 0.75, 1.0, 1.25}
    log(f"  --- Pareto Frontier Gain Sweep ({model_id}) ---")
    pareto: dict[str, list[dict[str, Any]]] = {}
    for mode in ["full_fp32", "sign_1bit_rowrms", "clamp_linf_1rms"]:
        pts = []
        for g in [0.50, 0.75, 1.00, 1.25]:
            if g == 1.00:
                ref = arm_results[mode]
                pts.append({
                    "gain": g,
                    "new_facts_hits": ref["new_facts_hits"],
                    "new_facts_nll": ref["new_facts_nll"],
                    "gk_hits": ref["gk_hits"],
                    "mean_kl_nats": ref["ood_kl"]["mean_kl_nats"],
                })
                continue
            apply_delta(mods, base_snap, transformed_cache[mode], gain=g)
            ev = eval_arm(model, tokenizer, base_kl_cache, f"Pareto_{mode}_g{g:.2f}", run_coding=False)
            pts.append({
                "gain": g,
                "new_facts_hits": ev["new_facts_hits"],
                "new_facts_nll": ev["new_facts_nll"],
                "gk_hits": ev["gk_hits"],
                "mean_kl_nats": ev["ood_kl"]["mean_kl_nats"],
            })
        pareto[mode] = pts

    # Cleanup GPU memory before next model family!
    del model, tokenizer, base_kl_cache, full_delta, transformed_cache, base_snap
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "num_layers": n_layers,
        "target_layers": layer_ids,
        "train_stats": train_stats,
        "arms": arm_results,
        "pareto_sweep": pareto,
    }


def main() -> None:
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    log(f"GPU: {gpu_name} ({vram_gb} GiB) | torch={torch.__version__}")

    model_ids = [
        "Qwen/Qwen3-1.7B",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    ]
    report: dict[str, Any] = {
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "num_new_facts": len(FACTS_30),
        "num_gk_probes": len(GENERAL_KNOWLEDGE_30),
        "num_ood_passages": len(OOD_KL_PASSAGES),
        "models": {},
    }

    for mid in model_ids:
        try:
            report["models"][mid] = run_model_study(mid)
            # Save incremental checkpoint after each model!
            report["total_elapsed_s"] = round(time.perf_counter() - T0, 1)
            OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            log(f"ERROR on {mid}: {exc}\n{traceback.format_exc()}")
            report["models"][mid] = {"error": str(exc)}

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
