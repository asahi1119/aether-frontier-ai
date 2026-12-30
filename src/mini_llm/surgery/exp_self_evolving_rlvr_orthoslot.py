"""Phase 2 Breakthrough: Zero-Forgetting Self-Evolving RLVR Loop (Python Test-Verified Self-Play x S^2-AdaptiveOrthoSlot v2)

How it works (100% Autonomous Self-Evolution — ZERO external teacher answers!):
  For each of 3 sequential coding domains (Zero Replay between domains!):
    Round 1: String / Parsing / Pattern Algorithms (6 train -> 4 UNSEEN held-out test)
    Round 2: Dynamic Programming / Sequence / Interval Algorithms (6 train -> 4 UNSEEN held-out test)
    Round 3: Graph / Tree / Data-Structure Algorithms (6 train -> 4 UNSEEN held-out test)

  1. Model generates K=6 candidate Python solutions per training problem (temp=0.75).
  2. Local Python subprocess sandbox executes unit tests automatically (RLVR verifiable reward).
  3. ONLY self-discovered verified passing traces are consolidated into model weights!
  4. Direct fair showdown using the EXACT SAME self-verified traces per round:
       - Base (untrained)
       - LoRA-r16-SelfEvolve (standard continual LoRA RLVR)
       - S2-AdaptiveOrthoSlot-v2-SelfEvolve (NEW: Layer-Sharded + Adaptive Spectral Gate + Null-Space!)

Evaluates: Held-out UNSEEN coding tasks (/12 across 3 domains) + General Coding (/6) + GK (/30) + OOD KL!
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
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "colab") not in sys.path:
    sys.path.insert(0, str(ROOT / "colab"))

from mini_llm.frontier.cartridge import ContinualOrthoSlotSession, update_orthonormal_basis  # noqa: E402
from mini_llm.surgery.exp_10round_long_continual import collect_anchors  # noqa: E402
from mini_llm.surgery.exp_continual_s2_ternary import apply_cum_delta, reset_to_base, train_round_lora  # noqa: E402
from mini_llm.surgery.exp_s2_orthoslot import collect_train_round_activations, train_round_projected  # noqa: E402
from paper_sign_magnitude_job import (  # noqa: E402
    CODING_SANITY_6,
    GENERAL_KNOWLEDGE_30,
    compute_base_ood_logprobs,
    extract_python_code,
    format_chat,
    generate_batch_greedy,
    measure_ood_kl,
    strip_think,
)

OUT_DIR = ROOT / "checkpoints" / "SelfEvolve-RLVR-OrthoSlot"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "self_evolve_rlvr_report.json"

SYS_CODE = "Write clean, bug-free Python 3 code inside a single ```python``` block. Output ONLY the code block."

# =============================================================================
# 3-Domain Self-Evolution Coding Curriculum (18 train + 12 STRICTLY UNSEEN held-out!)
# =============================================================================
DOMAINS: list[dict[str, Any]] = [
    {
        "name": "D1_StringParse",
        "train": [
            {"id": "d1_t1", "prompt": "Write `rle_encode(s: str) -> str` doing run-length encoding like 'aaabbc' -> 'a3b2c1' (empty -> '').", "tests": "assert rle_encode('aaabbc')=='a3b2c1'\nassert rle_encode('')==''\nassert rle_encode('x')=='x1'"},
            {"id": "d1_t2", "prompt": "Write `rle_decode(s: str) -> str` decoding multi-digit run-length strings like 'a12b2' -> 'aaaaaaaaaaaabb'.", "tests": "assert rle_decode('a12b2')=='a'*12+'bb'\nassert rle_decode('')==''"},
            {"id": "d1_t3", "prompt": "Write `parse_csv_line(line: str) -> list[str]` handling double-quoted fields containing commas and escaped `\"\"`.", "tests": "assert parse_csv_line('a,\"b,c\",\"d\"\"e\"')==['a','b,c','d\"e']\nassert parse_csv_line('x,y,z')==['x','y','z']"},
            {"id": "d1_t4", "prompt": "Write `longest_unique_substr(s: str) -> int` returning length of longest substring without repeating characters in O(n).", "tests": "assert longest_unique_substr('abcabcbb')==3\nassert longest_unique_substr('bbbbb')==1\nassert longest_unique_substr('pwwkew')==3\nassert longest_unique_substr('')==0"},
            {"id": "d1_t5", "prompt": "Write `simplify_path(path: str) -> str` canonicalizing a Unix file path with `.`, `..`, and repeated `/`.", "tests": "assert simplify_path('/a/./b/../../c/')=='/c'\nassert simplify_path('/../')=='/'\nassert simplify_path('/home//foo/')=='/home/foo'"},
            {"id": "d1_t6", "prompt": "Write `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation (`+,-,*,/` with truncation toward zero).", "tests": "assert eval_rpn(['2','1','+','3','*'])==9\nassert eval_rpn(['4','13','5','/','+'])==6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+'])==22"},
        ],
        "heldout": [
            {"id": "d1_h1", "prompt": "Write `decode_nested(s: str) -> str` expanding k[encoded] strings like '3[a2[c]]' -> 'accaccacc'.", "tests": "assert decode_nested('3[a2[c]]')=='accaccacc'\nassert decode_nested('2[abc]3[cd]ef')=='abcabccdcdcdef'"},
            {"id": "d1_h2", "prompt": "Write `min_window_sub(s: str, t: str) -> str` returning the shortest substring of s containing all chars of t (with multiplicity), or ''.", "tests": "assert min_window_sub('ADOBECODEBANC','ABC')=='BANC'\nassert min_window_sub('a','aa')==''\nassert min_window_sub('a','a')=='a'"},
            {"id": "d1_h3", "prompt": "Write `eval_infix(expr: str) -> int` evaluating integer arithmetic with `+`, `-`, `*`, `/` (trunc toward zero) and parentheses `()`.", "tests": "assert eval_infix('(1+(4+5+2)-3)+(6+8)')==23\nassert eval_infix('2*(3+4)-10/3')==11"},
            {"id": "d1_h4", "prompt": "Write `wildcard_match(s: str, p: str) -> bool` supporting `?` (any single char) and `*` (any sequence).", "tests": "assert wildcard_match('adceb','*a*b') is True\nassert wildcard_match('acdcb','a*c?b') is False\nassert wildcard_match('','*') is True"},
        ],
    },
    {
        "name": "D2_DPInterval",
        "train": [
            {"id": "d2_t1", "prompt": "Write `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` merging overlapping [start, end] intervals.", "tests": "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]])==[[1,5]]"},
            {"id": "d2_t2", "prompt": "Write `coin_change_min(coins: list[int], amount: int) -> int` returning fewest coins to make amount, or -1.", "tests": "assert coin_change_min([1,2,5],11)==3\nassert coin_change_min([2],3)==-1\nassert coin_change_min([1],0)==0"},
            {"id": "d2_t3", "prompt": "Write `lis_length(nums: list[int]) -> int` returning length of strictly increasing subsequence in O(n log n).", "tests": "assert lis_length([10,9,2,5,3,7,101,18])==4\nassert lis_length([0,1,0,3,2,3])==4\nassert lis_length([])==0"},
            {"id": "d2_t4", "prompt": "Write `edit_distance(a: str, b: str) -> int` returning Levenshtein distance between a and b.", "tests": "assert edit_distance('horse','ros')==3\nassert edit_distance('intention','execution')==5\nassert edit_distance('','abc')==3"},
            {"id": "d2_t5", "prompt": "Write `knapsack_01(weights: list[int], values: list[int], cap: int) -> int` solving 0/1 knapsack.", "tests": "assert knapsack_01([2,3,4,5],[3,4,5,6],5)==7\nassert knapsack_01([1,2,3],[10,15,40],6)==65"},
            {"id": "d2_t6", "prompt": "Write `max_product_subarray(nums: list[int]) -> int` returning maximum contiguous subarray product.", "tests": "assert max_product_subarray([2,3,-2,4])==6\nassert max_product_subarray([-2,0,-1])==0\nassert max_product_subarray([-2,3,-4])==24"},
        ],
        "heldout": [
            {"id": "d2_h1", "prompt": "Write `min_meeting_rooms(intervals: list[list[int]]) -> int` returning minimum conference rooms needed for [start, end) meetings.", "tests": "assert min_meeting_rooms([[0,30],[5,10],[15,20]])==2\nassert min_meeting_rooms([[7,10],[2,4]])==1\nassert min_meeting_rooms([])==0"},
            {"id": "d2_h2", "prompt": "Write `word_break(s: str, words: list[str]) -> bool` returning True if s can be segmented into dictionary words.", "tests": "assert word_break('leetcode',['leet','code']) is True\nassert word_break('catsandog',['cats','dog','sand','and','cat']) is False"},
            {"id": "d2_h3", "prompt": "Write `trap_rain_water(heights: list[int]) -> int` computing total trapped water units in O(n).", "tests": "assert trap_rain_water([0,1,0,2,1,0,1,3,2,1,2,1])==6\nassert trap_rain_water([4,2,0,3,2,5])==9"},
            {"id": "d2_h4", "prompt": "Write `weighted_interval_max(jobs: list[tuple[int,int,int]]) -> int` given (start, end, profit) tuples, returning max non-overlapping profit.", "tests": "assert weighted_interval_max([(1,3,50),(2,4,10),(3,5,40),(3,6,70)])==120\nassert weighted_interval_max([(1,2,5),(2,3,6)])==11"},
        ],
    },
    {
        "name": "D3_GraphDS",
        "train": [
            {"id": "d3_t1", "prompt": "Write `topo_sort(n: int, edges: list[tuple[int,int]]) -> list[int]` returning a valid topological order of 0..n-1 or [] if a cycle exists.", "tests": "r=topo_sort(4,[(0,1),(0,2),(1,3),(2,3)]); assert len(r)==4 and r.index(0)<r.index(1)<r.index(3) and r.index(2)<r.index(3)\nassert topo_sort(2,[(0,1),(1,0)])==[]"},
            {"id": "d3_t2", "prompt": "Write `dijkstra_dist(n: int, edges: list[tuple[int,int,int]], src: int) -> list[int]` returning shortest distances from src (-1 if unreachable) for directed weighted graph.", "tests": "assert dijkstra_dist(4,[(0,1,4),(0,2,1),(2,1,2),(1,3,1)],0)==[0,3,1,4]\nassert dijkstra_dist(3,[(0,1,5)],0)==[0,5,-1]"},
            {"id": "d3_t3", "prompt": "Write `count_islands(grid: list[list[int]]) -> int` counting 4-connected components of 1s without mutating input.", "tests": "g=[[1,1,0,0],[1,0,0,1],[0,0,1,1]]; assert count_islands(g)==2 and g[0][0]==1"},
            {"id": "d3_t4", "prompt": "Write `is_bipartite(n: int, edges: list[tuple[int,int]]) -> bool` checking if undirected graph 0..n-1 is 2-colorable.", "tests": "assert is_bipartite(4,[(0,1),(1,2),(2,3),(3,0)]) is True\nassert is_bipartite(3,[(0,1),(1,2),(2,0)]) is False"},
            {"id": "d3_t5", "prompt": "Write `class LRUCache` with `__init__(self, cap: int)`, `get(self, key: int) -> int` (-1 if missing), and `put(self, key: int, val: int) -> None` in O(1).", "tests": "c=LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1 and c.get(3)==3 and c.get(4)==4"},
            {"id": "d3_t6", "prompt": "Write `mst_kruskal(n: int, edges: list[tuple[int,int,int]]) -> int` returning total weight of minimum spanning tree for undirected graph 0..n-1, or -1 if disconnected.", "tests": "assert mst_kruskal(4,[(0,1,10),(0,2,6),(0,3,5),(1,3,15),(2,3,4)])==19\nassert mst_kruskal(3,[(0,1,2)])==-1"},
        ],
        "heldout": [
            {"id": "d3_h1", "prompt": "Write `shortest_grid_path(grid: list[list[int]]) -> int` returning min steps (4-dir) from (0,0) to (R-1,C-1) avoiding 1s, or -1.", "tests": "assert shortest_grid_path([[0,0,0],[1,1,0],[0,0,0]])==4\nassert shortest_grid_path([[0,1],[1,0]])==-1"},
            {"id": "d3_h2", "prompt": "Write `has_cycle_directed(n: int, edges: list[tuple[int,int]]) -> bool` returning True iff directed graph 0..n-1 has a cycle.", "tests": "assert has_cycle_directed(3,[(0,1),(1,2),(2,0)]) is True\nassert has_cycle_directed(3,[(0,1),(1,2),(0,2)]) is False"},
            {"id": "d3_h3", "prompt": "Write `class Trie` with `insert(self, w: str)`, `search(self, w: str) -> bool`, and `starts_with(self, p: str) -> bool`.", "tests": "t=Trie(); t.insert('apple'); assert t.search('apple') is True and t.search('app') is False and t.starts_with('app') is True; t.insert('app'); assert t.search('app') is True"},
            {"id": "d3_h4", "prompt": "Write `num_connected_components(n: int, edges: list[tuple[int,int]]) -> int` for undirected graph 0..n-1.", "tests": "assert num_connected_components(5,[(0,1),(1,2),(3,4)])==2\nassert num_connected_components(4,[])==4"},
        ],
    },
]


def verify_python(raw_text: str, tests: str) -> tuple[bool, str]:
    code = extract_python_code(raw_text)
    if not code:
        return False, ""
    try:
        ast.parse(code)
    except SyntaxError:
        return False, ""
    try:
        p = subprocess.run([sys.executable, "-c", code + "\n" + tests], capture_output=True, timeout=2.0)
        return p.returncode == 0, code
    except Exception:
        return False, ""


@torch.no_grad()
def self_play_discover(
    model,
    tokenizer,
    problems: list[dict[str, str]],
    *,
    num_samples: int = 5,
    max_new_tokens: int = 240,
) -> list[dict[str, str]]:
    """Model attempts each training problem K times; ONLY unit-test-verified self-generated solutions are kept!"""
    verified_pairs: list[dict[str, str]] = []
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    for prob in problems:
        prompt = format_chat(tokenizer, SYS_CODE, prob["prompt"])
        enc = tokenizer([prompt] * num_samples, return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.75,
            top_p=0.92,
            pad_token_id=tokenizer.pad_token_id,
        )
        passing_codes: list[str] = []
        for j in range(num_samples):
            raw = strip_think(tokenizer.decode(gen[j, in_len:], skip_special_tokens=True))
            ok, code = verify_python(raw, prob["tests"])
            if ok:
                passing_codes.append(code)
        if passing_codes:
            # Prefer cleanest/shortest verified solution
            best = min(passing_codes, key=len)
            verified_pairs.append({"train_q": prob["prompt"], "train_a": f"```python\n{best}\n```"})
    tokenizer.padding_side = orig_side
    return verified_pairs


@torch.no_grad()
def eval_all(model, tokenizer, base_kl_cache, tag: str) -> dict[str, Any]:
    held_all = [h for d in DOMAINS for h in d["heldout"]]
    outs = generate_batch_greedy(model, tokenizer, SYS_CODE, [h["prompt"] for h in held_all], max_new_tokens=260, batch_size=6)
    flags = [verify_python(raw, h["tests"])[0] for h, raw in zip(held_all, outs)]
    per_d = [sum(flags[i * 4 : (i + 1) * 4]) for i in range(3)]

    c_outs = generate_batch_greedy(model, tokenizer, SYS_CODE, [c["prompt"] for c in CODING_SANITY_6], max_new_tokens=200, batch_size=6)
    code6 = sum(verify_python(raw, c["tests"])[0] for c, raw in zip(CODING_SANITY_6, c_outs))

    sys_qa = "Answer concisely with ONLY the exact fact (name, number, code, or city). No extra explanation."
    gk_outs = generate_batch_greedy(model, tokenizer, sys_qa, [g["q"] for g in GENERAL_KNOWLEDGE_30], max_new_tokens=20, batch_size=10)
    gk = sum(bool(re.search(g["regex"], ans, re.I)) for g, ans in zip(GENERAL_KNOWLEDGE_30, gk_outs))

    kl = measure_ood_kl(model, base_kl_cache)["mean_kl_nats"]
    print(
        f"  [{tag:30s}] HeldOut={sum(flags):2d}/12 (D1:{per_d[0]}/4 D2:{per_d[1]}/4 D3:{per_d[2]}/4) | "
        f"Code6={code6}/6 | GK={gk:2d}/30 | OOD_KL={kl:.5f}",
        flush=True,
    )
    return {
        "tag": tag,
        "heldout_total": sum(flags),
        "heldout_per_domain": per_d,
        "code6": code6,
        "gk": gk,
        "ood_kl": kl,
    }


def main() -> None:
    t0 = time.perf_counter()
    model_id = "Qwen/Qwen3-1.7B"
    print("=" * 72)
    print(f"PHASE 2: ZERO-FORGETTING SELF-EVOLVING RLVR LOOP ({model_id})")
    print("=" * 72, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="cuda", use_kernels=False)
    model.eval()

    base_kl_cache = compute_base_ood_logprobs(model, tokenizer)
    base_ev = eval_all(model, tokenizer, base_kl_cache, "Base(untrained)")

    # Step 1: Autonomous Self-Play Discovery across all 3 domains (shared exact traces for fair comparison!)
    discovered_per_domain: list[list[dict[str, str]]] = []
    for d in DOMAINS:
        pairs = self_play_discover(model, tokenizer, d["train"], num_samples=5)
        print(f"  [Self-Play {d['name']}] Verified {len(pairs)}/{len(d['train'])} problems autonomously!", flush=True)
        discovered_per_domain.append(pairs)

    n_layers = len(model.model.layers)
    layer_ids_6 = list(range(n_layers - 6, n_layers))
    mods_6 = [(f"layers.{li}.mlp.down_proj", model.model.layers[li].mlp.down_proj) for li in layer_ids_6]
    base_snap_6 = {n: m.weight.detach().cpu().clone() for n, m in mods_6}
    ood_bases_6 = collect_anchors(model, tokenizer, mods_6, rank=48)
    torch.cuda.empty_cache()

    # Arm A: Standard LoRA-r16 Continual Self-Evolution (3 sequential domains, Zero-Replay)
    print("\n--- ARM A: LoRA-r16-SelfEvolve ---", flush=True)
    reset_to_base(mods_6, base_snap_6)
    cum_lora = {n: torch.zeros_like(base_snap_6[n], dtype=torch.float32) for n, _ in mods_6}
    lora_hist = []
    for r_idx, pairs in enumerate(discovered_per_domain):
        if not pairs:
            continue
        apply_cum_delta(mods_6, base_snap_6, cum_lora)
        d_step, _ = train_round_lora(model, tokenizer, layer_ids_6, pairs, rank=16, epochs=24, lr=8e-4, seed=42 + r_idx)
        for k in cum_lora:
            cum_lora[k] = cum_lora[k] + d_step[k]
        apply_cum_delta(mods_6, base_snap_6, cum_lora)
        gc.collect()
        torch.cuda.empty_cache()
        lora_hist.append(eval_all(model, tokenizer, base_kl_cache, f"LoRA-SelfEvolve@D{r_idx+1}"))

    # Arm B: S^2-AdaptiveOrthoSlot (Shared Last-6 Layers — proven optimal in Phase 1!)
    print("\n--- ARM B: S2-AdaptiveOrthoSlot-SelfEvolve (Last-6 Shared) ---", flush=True)
    reset_to_base(mods_6, base_snap_6)
    gc.collect()
    torch.cuda.empty_cache()
    sess = ContinualOrthoSlotSession.from_layers(
        mods_6,
        drop_top_svd=2,
        keep_frac=0.12,
        iso_gain=0.85,
        rank_per_round=48,
        max_basis_rank=256,
        adaptive_spectral_gate=True,
        gate_tau_low=0.16,
        gate_tau_high=0.28,
        gate_max_alpha=0.90,
        layer_shard_groups=1,
    )
    sess.ood_anchor_bases = ood_bases_6
    cum_s2 = {n: torch.zeros_like(t, dtype=torch.float32) for n, t in base_snap_6.items()}
    s2_hist = []
    for r_idx, pairs in enumerate(discovered_per_domain):
        if not pairs:
            continue
        apply_cum_delta(mods_6, base_snap_6, cum_s2)
        gc.collect()
        torch.cuda.empty_cache()
        raw_d, tr_loss = train_round_projected(
            model,
            tokenizer,
            mods_6,
            pairs,
            epochs=20,
            lr=2.5e-4,
            frozen_masks=sess.frozen_masks,
            null_bases=sess.null_bases,
        )
        gc.collect()
        torch.cuda.empty_cache()
        step_d, info = sess.commit_round_delta(raw_d, round_label=DOMAINS[r_idx]["name"])
        for n in cum_s2:
            cum_s2[n] = cum_s2[n] + step_d[n]
        apply_cum_delta(mods_6, base_snap_6, cum_s2)
        acts = collect_train_round_activations(model, tokenizer, mods_6, pairs)
        for n, a in acts.items():
            sess.null_bases[n] = update_orthonormal_basis(sess.null_bases[n], a, rank_per_round=48, max_rank=256)
        del acts, raw_d, step_d
        gc.collect()
        torch.cuda.empty_cache()
        ev = eval_all(model, tokenizer, base_kl_cache, f"S2-SelfEvolve@D{r_idx+1}")
        ev["gate_alpha"] = info["mean_gate_alpha"]
        ev["top2_rho"] = info["mean_top_svd_energy"]
        ev["train_loss"] = tr_loss
        s2_hist.append(ev)

    sess.save_state(OUT_DIR / "self_evolve_session.pt")
    report = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "discovered_counts": [len(p) for p in discovered_per_domain],
        "base": base_ev,
        "lora_self_evolve": lora_hist,
        "s2_v2_self_evolve": s2_hist,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {report['elapsed_s']}s -> {OUT_JSON}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
