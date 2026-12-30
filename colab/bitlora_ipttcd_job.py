"""Colab Pro T4 (16GB) Original Research Job:
  1. BitLoRA-RLVR (In-The-Loop 1-Bit STE Sign-LoRA DAPO) vs Standard FP16 LoRA DAPO vs Post-Hoc 1-Bit Sign
  2. IP-TTCD (In-Place MLP Test-Time Context Distillation) on Long-Document Multi-Fact Recall

Strict 16-minute hard wall-clock budget + clean auto-zip + DOWNLOAD_ACK auto-shutdown!
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
T_START = time.perf_counter()
HARD_DEADLINE_S = 15 * 60  # 15分ハード上限（安全マージン込み）

LOG_PATH = Path("/content/run.log")
OUT_JSON = Path("/content/colab_discovery_report.json")
OUT_ZIP = Path("/content/colab_discovery_report.zip")


def log(msg: str) -> None:
    dt = time.perf_counter() - T_START
    line = f"[{dt:6.1f}s] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def ensure_deps() -> None:
    try:
        import peft  # noqa: F401
        import transformers  # noqa: F401
        return
    except ImportError:
        pass
    log("Installing transformers/peft/accelerate...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51", "peft>=0.14", "accelerate"],
        check=True,
    )


PY_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

# 訓練用 10問（評価用 12問と完全に非重複！）
TRAIN_TASKS = [
    {
        "id": "tr_two_sum",
        "prompt": "Write a Python function `def two_sum(nums: list[int], target: int) -> tuple[int, int]` returning indices (i < j) with nums[i]+nums[j]==target. Output only ```python ... ```.",
        "test": "assert two_sum([2,7,11,15], 9) == (0,1)\nassert two_sum([3,2,4], 6) == (1,2)\nassert two_sum([3,3], 6) == (0,1)",
    },
    {
        "id": "tr_valid_parens",
        "prompt": "Write a Python function `def is_valid_parens(s: str) -> bool` checking balanced (), [], {}. Output only ```python ... ```.",
        "test": "assert is_valid_parens('()[]{}') is True\nassert is_valid_parens('([)]') is False\nassert is_valid_parens('{[]}') is True\nassert is_valid_parens('') is True",
    },
    {
        "id": "tr_merge_intervals",
        "prompt": "Write a Python function `def merge_intervals(intervals: list[list[int]]) -> list[list[int]]` merging overlapping [start, end] intervals sorted by start. Output only ```python ... ```.",
        "test": "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []",
    },
    {
        "id": "tr_climb_stairs",
        "prompt": "Write a Python function `def climb_stairs(n: int) -> int` returning ways to climb n stairs taking 1 or 2 steps (n>=0, climb_stairs(0)=1). Output only ```python ... ```.",
        "test": "assert climb_stairs(0) == 1\nassert climb_stairs(3) == 3\nassert climb_stairs(10) == 89\nassert climb_stairs(30) == 1346269",
    },
    {
        "id": "tr_coin_change",
        "prompt": "Write a Python function `def min_coins(coins: list[int], amount: int) -> int` returning fewest coins to make amount, or -1 if impossible. Output only ```python ... ```.",
        "test": "assert min_coins([1,2,5], 11) == 3\nassert min_coins([2], 3) == -1\nassert min_coins([1], 0) == 0\nassert min_coins([1,3,4], 6) == 2",
    },
    {
        "id": "tr_lis",
        "prompt": "Write a Python function `def lis_length(nums: list[int]) -> int` returning length of longest strictly increasing subsequence in O(n log n). Output only ```python ... ```.",
        "test": "assert lis_length([10,9,2,5,3,7,101,18]) == 4\nassert lis_length([0,1,0,3,2,3]) == 4\nassert lis_length([7,7,7]) == 1\nassert lis_length([]) == 0",
    },
    {
        "id": "tr_toposort",
        "prompt": "Write a Python function `def can_finish(n: int, prereqs: list[tuple[int, int]]) -> bool` where (a,b) means b must come before a; return True iff all n courses (0..n-1) can be finished (no cycle). Output only ```python ... ```.",
        "test": "assert can_finish(2, [(1,0)]) is True\nassert can_finish(2, [(1,0),(0,1)]) is False\nassert can_finish(4, [(1,0),(2,1),(3,2)]) is True",
    },
    {
        "id": "tr_rle",
        "prompt": "Write a Python function `def rle_encode(s: str) -> str` run-length encoding consecutive chars as '<char><count>' (e.g. 'aaabbc' -> 'a3b2c1', '' -> ''). Output only ```python ... ```.",
        "test": "assert rle_encode('aaabbc') == 'a3b2c1'\nassert rle_encode('') == ''\nassert rle_encode('xyz') == 'x1y1z1'",
    },
]

# 評価用 Held-Out 12問（完全未見！）
HELD_OUT_TASKS = [
    {
        "id": "ho_edit_dist",
        "prompt": "Write a Python function `def edit_distance(a: str, b: str) -> int` computing Levenshtein distance (insert/delete/replace). Output only ```python ... ```.",
        "test": "assert edit_distance('kitten','sitting') == 3\nassert edit_distance('','abc') == 3\nassert edit_distance('horse','ros') == 3\nassert edit_distance('abc','abc') == 0",
    },
    {
        "id": "ho_max_subarray",
        "prompt": "Write a Python function `def max_subarray(nums: list[int]) -> int` returning maximum contiguous subarray sum (non-empty, may contain all negatives). Output only ```python ... ```.",
        "test": "assert max_subarray([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert max_subarray([-5,-2,-8]) == -2\nassert max_subarray([1]) == 1",
    },
    {
        "id": "ho_dijkstra",
        "prompt": "Write a Python function `def shortest_path(n: int, edges: list[tuple[int,int,int]], src: int, dst: int) -> int` on weighted directed graph (w>0), returning min cost or -1 if unreachable. Output only ```python ... ```.",
        "test": "assert shortest_path(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0, 3) == 4\nassert shortest_path(3, [(0,1,2)], 0, 2) == -1\nassert shortest_path(2, [], 0, 0) == 0",
    },
    {
        "id": "ho_knapsack",
        "prompt": "Write a Python function `def knapsack_01(weights: list[int], values: list[int], cap: int) -> int` solving 0/1 knapsack. Output only ```python ... ```.",
        "test": "assert knapsack_01([1,3,4,5], [1,4,5,7], 7) == 9\nassert knapsack_01([2,3,4], [3,4,5], 0) == 0\nassert knapsack_01([5,4,6,3], [10,40,30,50], 10) == 90",
    },
    {
        "id": "ho_trap_rain",
        "prompt": "Write a Python function `def trap_rain(height: list[int]) -> int` computing total rainwater trapped by elevation bars. Output only ```python ... ```.",
        "test": "assert trap_rain([0,1,0,2,1,0,1,3,2,1,2,1]) == 6\nassert trap_rain([4,2,0,3,2,5]) == 9\nassert trap_rain([]) == 0",
    },
    {
        "id": "ho_kth_largest",
        "prompt": "Write a Python function `def kth_largest(nums: list[int], k: int) -> int` returning the k-th largest element (1-indexed, duplicates count). Output only ```python ... ```.",
        "test": "assert kth_largest([3,2,1,5,6,4], 2) == 5\nassert kth_largest([3,2,3,1,2,4,5,5,6], 4) == 4\nassert kth_largest([-1,-5,0], 1) == 0",
    },
    {
        "id": "ho_decode_ways",
        "prompt": "Write a Python function `def num_decodings(s: str) -> int` counting ways to decode digits '1'..'26' -> 'A'..'Z' (leading zero invalid). Output only ```python ... ```.",
        "test": "assert num_decodings('12') == 2\nassert num_decodings('226') == 3\nassert num_decodings('06') == 0\nassert num_decodings('10') == 1\nassert num_decodings('2101') == 1",
    },
    {
        "id": "ho_word_break",
        "prompt": "Write a Python function `def word_break(s: str, word_dict: list[str]) -> bool` returning True iff s can be segmented into words from word_dict. Output only ```python ... ```.",
        "test": "assert word_break('leetcode', ['leet','code']) is True\nassert word_break('applepenapple', ['apple','pen']) is True\nassert word_break('catsandog', ['cats','dog','sand','and','cat']) is False",
    },
    {
        "id": "ho_subarray_k",
        "prompt": "Write a Python function `def subarray_sum_count(nums: list[int], k: int) -> int` counting contiguous subarrays whose sum equals k (nums may have negatives/zeros). Output only ```python ... ```.",
        "test": "assert subarray_sum_count([1,1,1], 2) == 2\nassert subarray_sum_count([1,2,3], 3) == 2\nassert subarray_sum_count([1,-1,0], 0) == 3",
    },
    {
        "id": "ho_spiral_order",
        "prompt": "Write a Python function `def spiral_order(matrix: list[list[int]]) -> list[int]` returning elements in clockwise spiral order. Output only ```python ... ```.",
        "test": "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]\nassert spiral_order([]) == []",
    },
    {
        "id": "ho_lru_mini",
        "prompt": "Write a Python class `MiniLRU` with `__init__(self, cap: int)`, `get(self, key: int) -> int` (-1 if missing), and `put(self, key: int, val: int) -> None` evicting LRU key when exceeding cap. Output only ```python ... ```.",
        "test": "c = MiniLRU(2)\nc.put(1,10); c.put(2,20)\nassert c.get(1) == 10\nc.put(3,30)\nassert c.get(2) == -1\nassert c.get(3) == 30\nc.put(1,100); c.put(4,40)\nassert c.get(3) == -1 and c.get(1) == 100",
    },
    {
        "id": "ho_min_window",
        "prompt": "Write a Python function `def min_window(s: str, t: str) -> str` returning minimum window substring of s containing all chars of t (with multiplicities), or '' if none. Output only ```python ... ```.",
        "test": "assert min_window('ADOBECODEBANC', 'ABC') == 'BANC'\nassert min_window('a', 'a') == 'a'\nassert min_window('a', 'aa') == ''",
    },
]


def exec_code_test(code: str, test_code: str, timeout_s: float = 4.0) -> tuple[bool, bool]:
    """(syntax_ok, passed_tests) を隔離サブプロセスで厳密判定する."""
    import ast, textwrap

    clean = textwrap.dedent(code.strip("\r\n")).rstrip()
    if not clean:
        return False, False
    try:
        ast.parse(clean)
    except SyntaxError:
        return False, False
    full = f"{clean}\n\n{test_code}\n"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sol.py"
        p.write_text(full, encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(p)], capture_output=True, timeout=timeout_s)
            return True, (proc.returncode == 0)
        except subprocess.TimeoutExpired:
            return True, False


def extract_py(text: str) -> str:
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    clean = re.sub(r"<think>.*$", "", clean, flags=re.DOTALL | re.IGNORECASE)
    m = PY_RE.findall(clean)
    return m[-1] if m else ""


def main() -> int:
    ensure_deps()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0
    log(f"GPU: {gpu_name} ({vram_gb} GiB) | torch={torch.__version__}")

    model_id = "Qwen/Qwen3-1.7B"
    log(f"Loading {model_id} in FP16 on CUDA...")
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map={"": 0},
    )
    base_model.config.use_cache = True
    log("Model loaded!")

    def build_prompt(user_msg: str) -> str:
        msgs = [
            {"role": "system", "content": "You are an expert Python engineer. Output only one concise, bug-free ```python ... ``` block."},
            {"role": "user", "content": user_msg},
        ]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_tasks(model, tasks: list[dict], label: str) -> dict:
        model.eval()
        passed = 0
        syntax_ok = 0
        failed_ids = []
        t0 = time.perf_counter()
        for item in tasks:
            prompt = build_prompt(item["prompt"])
            inp = tok(prompt, return_tensors="pt").to("cuda")
            out = model.generate(
                **inp,
                max_new_tokens=384,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            gen_txt = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
            code = extract_py(gen_txt)
            s_ok, t_ok = exec_code_test(code, item["test"])
            if s_ok:
                syntax_ok += 1
            if t_ok:
                passed += 1
            else:
                failed_ids.append(item["id"])
        dt = round(time.perf_counter() - t0, 1)
        log(f"  [EVAL {label:28s}] {passed:2d}/{len(tasks)} (syntax={syntax_ok}/{len(tasks)}) in {dt}s | failed={failed_ids}")
        return {"label": label, "passed": passed, "syntax_ok": syntax_ok, "total": len(tasks), "elapsed_s": dt, "failed": failed_ids}

    # --- 0. Base Evaluation ---
    base_eval = eval_tasks(base_model, HELD_OUT_TASKS, "Arm0_Base_Qwen3_1.7B")

    # Helper: In-The-Loop 1-Bit STE Sign-LoRA hook!
    # Forward時に lora_A / lora_B を sign(W) * rms(W) へ STE 量子化（backward はストレートスルーで連続 shadow 重みに勾配！）
    class STESignLoRAManager:
        def __init__(self, peft_model) -> None:
            self.handles = []
            self._saved: dict[int, torch.Tensor] = {}
            for name, mod in peft_model.named_modules():
                if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A:
                    la = mod.lora_A["default"]
                    lb = mod.lora_B["default"]
                    self._patch_linear(la)
                    self._patch_linear(lb)

        def _patch_linear(self, lin: nn.Linear) -> None:
            orig_fwd = lin.forward

            def ste_fwd(x):
                w = lin.weight.float()
                rms = torch.sqrt(torch.mean(w * w) + 1e-12)
                if float(rms.item()) > 1e-7:
                    sgn = torch.where(w >= 0, torch.ones_like(w), -torch.ones_like(w))
                    w_q = w + (sgn * rms - w).detach()
                else:
                    w_q = w
                return F.linear(x.float(), w_q, lin.bias.float() if lin.bias is not None else None).to(x.dtype)

            lin.forward = ste_fwd

    def run_dapo_arm(arm_name: str, use_1bit_ste: bool, n_updates: int = 12, group_size: int = 4) -> tuple[dict, dict, dict]:
        log(f"\n=== Training {arm_name} (1bit_ste={use_1bit_ste}, updates={n_updates}, G={group_size}) ===")
        # 毎回フレッシュな LoRA を装着（元 base_model の重みは凍結・不変）
        lcfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        m = get_peft_model(base_model, lcfg)
        for n, p in m.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()
        if use_1bit_ste:
            STESignLoRAManager(m)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=6e-5, weight_decay=0.0)
        history = []
        t0 = time.perf_counter()

        for step in range(n_updates):
            if time.perf_counter() - T_START > HARD_DEADLINE_S - 240:
                log(f"  [Budget Guard] stopping {arm_name} early at step {step}")
                break
            task = TRAIN_TASKS[step % len(TRAIN_TASKS)]
            prompt = build_prompt(task["prompt"])
            inp = tok(prompt, return_tensors="pt").to("cuda")
            plen = inp["input_ids"].shape[1]

            # On-Policy Group Rollout (G=4)
            m.eval()
            rollouts = []
            rewards = []
            with torch.no_grad():
                torch.manual_seed(1000 + step * 17)
                outs = m.generate(
                    **inp,
                    max_new_tokens=320,
                    do_sample=True,
                    temperature=0.75,
                    top_p=0.95,
                    num_return_sequences=group_size,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            for gi in range(group_size):
                seq = outs[gi]
                gen_ids = seq[plen:]
                # EOS 以降をトリム
                eos_pos = (gen_ids == tok.eos_token_id).nonzero(as_tuple=False)
                if len(eos_pos) > 0:
                    gen_ids = gen_ids[: int(eos_pos[0].item()) + 1]
                txt = tok.decode(gen_ids, skip_special_tokens=True)
                code = extract_py(txt)
                s_ok, t_ok = exec_code_test(code, task["test"])
                r = 1.0 if t_ok else (0.15 if s_ok else -0.2)
                rewards.append(r)
                rollouts.append(torch.cat([inp["input_ids"][0], gen_ids], dim=0))

            mean_r = sum(rewards) / len(rewards)
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
            if std_r < 1e-6:
                history.append({"step": step + 1, "task": task["id"], "mean_r": round(mean_r, 3), "skipped": True})
                continue

            # DAPO Dynamic Policy Gradient Update
            m.train()
            opt.zero_grad(set_to_none=True)
            tot_loss = 0.0
            for seq, r in zip(rollouts, rewards):
                adv = (r - mean_r) / (std_r + 1e-6)
                if abs(adv) < 1e-4 or len(seq) <= plen + 1:
                    continue
                x = seq[:-1].unsqueeze(0)
                y = seq[1:].unsqueeze(0)
                logits = m(input_ids=x).logits
                logp = F.log_softmax(logits[:, plen - 1 :, :].float(), dim=-1)
                tgt = y[:, plen - 1 :].unsqueeze(-1)
                tok_lp = logp.gather(-1, tgt).squeeze(-1)
                loss = -(adv * tok_lp.mean()) / group_size
                loss.backward()
                tot_loss += float(loss.item())
            torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
            opt.step()

            bnorm = sum(float(p.detach().float().norm().item()) for n, p in m.named_parameters() if "lora_B" in n)
            history.append({"step": step + 1, "task": task["id"], "mean_r": round(mean_r, 3), "bnorm": round(bnorm, 3), "loss": round(tot_loss, 4)})
            if (step + 1) % 4 == 0:
                log(f"  [{arm_name}] step {step+1:02d}/{n_updates} | mean_r={mean_r:.2f} | B-norm={bnorm:.3f}")

        train_s = round(time.perf_counter() - t0, 1)
        eval_main = eval_tasks(m, HELD_OUT_TASKS, f"{arm_name}_main")

        # Post-hoc 1-bit sign quantization 比較（Arm 1 FP16 LoRA を事後 1-bit 化した場合 vs Arm 2 Native 1-Bit STE！）
        eval_post1b = None
        if not use_1bit_ste:
            with torch.no_grad():
                for n, p in m.named_parameters():
                    if "lora_A" in n or "lora_B" in n:
                        pf = p.float()
                        rms = torch.sqrt(torch.mean(pf * pf) + 1e-12)
                        if float(rms.item()) > 1e-7:
                            p.copy_(torch.where(pf >= 0, rms, -rms).to(p.dtype))
            eval_post1b = eval_tasks(m, HELD_OUT_TASKS, f"{arm_name}_posthoc_1bit")

        # 元 base_model をクリーン状態へ復元（LoRA アンロード）
        base_clean = m.unload()
        del m, opt
        torch.cuda.empty_cache()
        return {"arm": arm_name, "use_1bit_ste": use_1bit_ste, "train_s": train_s, "history": history, "eval": eval_main, "eval_posthoc_1bit": eval_post1b}, base_clean, {}

    arm1_res, base_model, _ = run_dapo_arm("Arm1_FP16_LoRA_DAPO", use_1bit_ste=False, n_updates=12, group_size=4)
    arm2_res, base_model, _ = run_dapo_arm("Arm2_BitLoRA_1Bit_STE_DAPO", use_1bit_ste=True, n_updates=12, group_size=4)

    # --- 3. Bonus Experiment: IP-TTCD (In-Place MLP Test-Time Context Distillation) ---
    log("\n=== Bonus Experiment: IP-TTCD (In-Place Fast-Weight MLP Test-Time Training) ===")
    # 仮想の最新企業プロジェクト仕様（事前学習に絶対存在しない 5 つの未知ファクト＋ノイズ文書）
    facts_doc = (
        "Project Zephyr-9 Internal Engineering Specification (Dec 2026):\n"
        "The primary telemetry cipher key for Zephyr-9 is KOBALT-7741.\n"
        "The emergency cooling valve opens automatically at exactly 418 Kelvin.\n"
        "The lead orbital navigation architect is Dr. Haruka Mizuno.\n"
        "Backup quantum relays synchronize every 93 milliseconds on channel Delta-14.\n"
        "All telemetry logs are archived to Vault Sector 19-Omega in Sapporo.\n"
    )
    qa_probes = [
        ("What is the primary telemetry cipher key for Project Zephyr-9? Answer with the exact code only.", "KOBALT-7741"),
        ("At what exact temperature in Kelvin does the Zephyr-9 emergency cooling valve open? Answer with the number only.", "418"),
        ("Who is the lead orbital navigation architect of Project Zephyr-9? Answer with the full name only.", "Haruka Mizuno"),
        ("Every how many milliseconds do Zephyr-9 backup quantum relays synchronize? Answer with the number only.", "93"),
        ("Which city hosts Vault Sector 19-Omega for Project Zephyr-9? Answer with the city name only.", "Sapporo"),
    ]

    @torch.no_grad()
    def eval_closed_book(model, tag: str) -> dict:
        """文書をプロンプトに一切入れず（Closed-Book）、モデルの重み記憶だけから 5 問テスト！"""
        model.eval()
        hits = 0
        details = []
        for q, ans in qa_probes:
            p = build_prompt(q)
            inp = tok(p, return_tensors="pt").to("cuda")
            out = model.generate(**inp, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            txt = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok = ans.lower() in txt.lower()
            if ok:
                hits += 1
            details.append({"q": q[:40], "expected": ans, "got": txt[:60], "ok": ok})
        log(f"  [IP-TTCD {tag:22s}] Closed-Book Recall = {hits}/{len(qa_probes)}")
        return {"tag": tag, "hits": hits, "total": len(qa_probes), "details": details}

    ttcd_before = eval_closed_book(base_model, "Before_TTT")

    # In-Place Fast-Weight MLP Test-Time Update (IP-TTCD 方式: 最終 6 層の MLP down_proj を FP32 LoRA/FastWeight として高速更新！)
    # T4 FP16 での勾配アンダーフローを防ぐため、元重みを退避し FP32 マスター重みで安全に更新する
    fast_mods = []
    saved_weights = {}
    for n, mod in base_model.named_modules():
        if n.endswith("mlp.down_proj") and any(f".layers.{i}." in n for i in range(22, 28)):
            saved_weights[n] = mod.weight.detach().clone()
            mod.weight.data = mod.weight.data.float()
            mod.weight.requires_grad = True
            fast_mods.append((n, mod))
    for p in base_model.parameters():
        if not any(p is mod.weight for _, mod in fast_mods):
            p.requires_grad = False
    fast_params = [mod.weight for _, mod in fast_mods]

    t_ttt = time.perf_counter()
    opt_ttt = torch.optim.AdamW(fast_params, lr=1.5e-4, weight_decay=0.0)
    doc_ids = tok(facts_doc, return_tensors="pt")["input_ids"].to("cuda")
    ttt_losses = []
    base_model.train()
    for s in range(18):
        opt_ttt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = base_model(input_ids=doc_ids, labels=doc_ids)
            loss = out.loss.float()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(fast_params, 1.0)
        opt_ttt.step()
        ttt_losses.append(round(float(loss.item()), 4))
    ttt_elapsed = round(time.perf_counter() - t_ttt, 2)
    # 推論時は fp16 に戻して評価
    for _, mod in fast_mods:
        mod.weight.data = mod.weight.data.half()
        mod.weight.requires_grad = False
    log(f"  [IP-TTCD Fast-Weight Update] 18 steps on 6 MLP layers in {ttt_elapsed}s | loss {ttt_losses[0]} -> {ttt_losses[-1]}")

    ttcd_after = eval_closed_book(base_model, "After_IP_TTCD_18st")
    # ベース能力が壊れていないか Held-Out 4問スポット確認
    ttcd_sanity = eval_tasks(base_model, HELD_OUT_TASKS[:4], "After_IP_TTCD_CodeSanity")

    # 元重みに戻す
    with torch.no_grad():
        for n, mod in fast_mods:
            mod.weight.data.copy_(saved_weights[n])

    report = {
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "model_id": model_id,
        "total_elapsed_s": round(time.perf_counter() - T_START, 1),
        "exp1_bitlora_vs_fp16": {
            "base": base_eval,
            "arm1_fp16_dapo": arm1_res,
            "arm2_bitlora_1bit_ste_dapo": arm2_res,
        },
        "exp2_ip_ttcd": {
            "fast_layers": "layers.22..27.mlp.down_proj (6 layers)",
            "steps": 18,
            "ttt_elapsed_s": ttt_elapsed,
            "loss_start": ttt_losses[0],
            "loss_end": ttt_losses[-1],
            "before": ttcd_before,
            "after": ttcd_after,
            "code_sanity_after_ttt": ttcd_sanity,
        },
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(OUT_JSON, arcname=OUT_JSON.name)
        if LOG_PATH.is_file():
            zf.write(LOG_PATH, arcname=LOG_PATH.name)
    log("ALL DONE!")

    # DOWNLOAD_ACK を最大 180 秒待って安全終了
    ack = Path("/content/DOWNLOAD_ACK")
    for _ in range(36):
        if ack.is_file():
            log("DOWNLOAD_ACK received, exiting cleanly.")
            break
        time.sleep(5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
