"""手元 RTX 4070 (12GB・0 CU) で Qwen/Qwen3.5-9B を R1-Zero 純粋 GRPO で強化し FP16 LoRA GGUF まで出力するトレーナー.

Colab L4 v1 の失敗原因（解説過多による max_new_tokens=512 途中切断）を根本修正:
1. 余計な解説を省きコードブロックのみ出力するプロンプト + max_new_tokens=768
2. 4-bit NF4 (BF16 compute・FP32 浪費なし) + disable_adapter() ゼロ追加 VRAM KL 参照
3. 学習完了後に自動で llama.cpp FP16 LoRA GGUF へ変換し、高速 C++ CUDA 側でベンチ・即稼働可能
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from mini_llm.surgery.bench_qwen35_gguf import CODE_SYSTEM_PROMPT, eval_gguf

PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

# Held-out 24問とは完全分離した 16 問の難問コーディング訓練プール
GRPO_CODE_POOL: list[tuple[str, str, str]] = [
    (
        "burst_balloons",
        "正整数のリスト `nums` が与えられます。i 番目の風船を割ると `nums[i-1] * nums[i] * nums[i+1]` のコインを得ます（範囲外は 1）。すべて割ったときの最大コイン数を返す関数 `max_coins(nums: list[int]) -> int` を実装してください。",
        "assert max_coins([])==0\nassert max_coins([5])==5\nassert max_coins([3,1,5,8])==167\nassert max_coins([7,9,8,0,7,1,3,5,5,2,3])==1654",
    ),
    (
        "expr_parser",
        "`eval`/`exec`/`ast` を使わず整数と `+`,`-`,`*`,`/`,`(...)`,空白,単項マイナスを含む数式を評価する関数 `calc(expr: str) -> int` を実装してください（`/` はゼロ方向切り捨て）。",
        "assert calc('1 + 2 * 3')==7\nassert calc('(1 + 2) * (3 - 5)')==-6\nassert calc('-(2 + 3) * -4')==20\nassert calc('-7 / 2 + 10 / 3')==0\nassert calc('---5 + +3')==-2",
    ),
    (
        "regex_match",
        "`re` を使わず `.` と `*` をサポートする完全一致正規表現マッチャー `is_match(s: str, p: str) -> bool` を DP で実装してください。",
        "assert is_match('aa','a') is False\nassert is_match('aa','a*') is True\nassert is_match('aab','c*a*b') is True\nassert is_match('mississippi','mis*is*p*.') is False\nassert is_match('a'*30+'b','a*a*a*a*a*a*a*c') is False",
    ),
    (
        "general_crt",
        "互いに素とは限らない合同式系 `congruences: list[tuple[int,int]]` (`(r_i, m_i)`) に対し最小非負整数解 `(x, M)` を返す関数 `solve_crt(congruences)` を実装してください（解なしは `None`、空は `(0, 1)`）。",
        "assert solve_crt([])==(0,1)\nassert solve_crt([(2,3),(3,5),(2,7)])==(23,105)\nassert solve_crt([(1,4),(3,6)])==(9,12)\nassert solve_crt([(1,4),(2,6)]) is None",
    ),
    (
        "flatten_json",
        "ネストした辞書・リスト `obj` をフラット辞書に変換する関数 `flatten_obj(obj) -> dict` を実装してください（辞書は `.`、リストは `[i]`、空の葉 `{}`/`[]` は値として保持、ルートが空なら `{}`）。",
        "assert flatten_obj({'a':{'b':[1,{'c':2}]},'d':[]})=={'a.b[0]':1,'a.b[1].c':2,'d':[]}\nassert flatten_obj({'x':{}})=={'x':{}}\nassert flatten_obj([{'k':10},[20,30]])=={'[0].k':10,'[1][0]':20,'[1][1]':30}\nassert flatten_obj({})=={}",
    ),
    (
        "median_two_sorted",
        "昇順ソート済み配列 `a, b` の中央値を float で返す関数 `median_two_sorted(a, b)` を O(log(min(m,n))) で実装してください。",
        "assert median_two_sorted([1,3],[2])==2.0\nassert median_two_sorted([1,2],[3,4])==2.5\nassert median_two_sorted([],[5])==5.0\nassert median_two_sorted([1,2,3],[4,5,6,7])==4.0",
    ),
    (
        "cheapest_k_stops",
        "0..n-1 の都市と辺 `(from, to, price)` が与えられたとき、`src` から `dst` へ最大 k 回の中継都市（最大 k+1 本の辺）で行く最小コストを返す関数 `find_cheapest_price(n, flights, src, dst, k)` を実装してください（到達不能は -1）。",
        "assert find_cheapest_price(4,[(0,1,100),(1,2,100),(2,0,100),(1,3,600),(2,3,200)],0,3,1)==700\nassert find_cheapest_price(4,[(0,1,100),(1,2,100),(2,0,100),(1,3,600),(2,3,200)],0,3,2)==400\nassert find_cheapest_price(3,[(0,1,10)],0,2,1)==-1",
    ),
    (
        "min_window_sub",
        "`t` のすべての文字（重複含む）を含む `s` の最短連続部分文字列を O(|s|+|t|) で返す関数 `min_window(s, t)` を実装してください（存在しなければ `''`）。",
        "assert min_window('ADOBECODEBANC','ABC')=='BANC'\nassert min_window('a','a')=='a'\nassert min_window('a','aa')==''\nassert min_window('cabwefgewcwaefgcf','cae')=='cwae'",
    ),
    (
        "lex_topo_sort",
        "頂点 0..n-1 と有向辺 `edges` (重複辺あり) の辞書順最小トポロジカル順序を返す関数 `lex_topological_sort(n, edges)` を実装してください（閉路時は `[]`）。",
        "assert lex_topological_sort(4,[(1,0),(2,0),(3,1),(3,2)])==[3,1,2,0]\nassert lex_topological_sort(4,[(0,2),(0,2),(1,2)])==[0,1,2,3]\nassert lex_topological_sort(3,[(0,1),(1,2),(2,0)])==[]",
    ),
    (
        "n_queens_fast",
        "N×N 盤面の N-Queens 解の総数をビット演算で高速に返す関数 `total_n_queens(n: int) -> int` を実装してください。",
        "assert total_n_queens(1)==1\nassert total_n_queens(4)==2\nassert total_n_queens(8)==92\nassert total_n_queens(12)==14200",
    ),
    (
        "lru_cache",
        "O(1) 操作の `LRUCache(capacity)`（`get`, `put`, `capacity==0` 対応）を実装してください。",
        "c=LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1; assert c.get(3)==3; assert c.get(4)==4\nz=LRUCache(0); z.put(1,1); assert z.get(1)==-1",
    ),
    (
        "debug_rotated_search",
        "重複を含む回転ソート配列 `nums` から `target` の有無を bool で返す関数 `search_rotated(nums: list[int], target: int) -> bool` を実装してください。",
        "assert search_rotated([],1) is False\nassert search_rotated([2,5,6,0,0,1,2],0) is True\nassert search_rotated([2,5,6,0,0,1,2],3) is False\nassert search_rotated([1,0,1,1,1],0) is True\nassert search_rotated([3,1],1) is True",
    ),
    (
        "sliding_window_max",
        "整数リスト `nums` と幅 `k` に対し各ウィンドウの最大値リストを O(N) で返す関数 `sliding_max(nums, k)` を実装してください。",
        "assert sliding_max([1,3,-1,-3,5,3,6,7],3)==[3,3,5,5,6,7]\nassert sliding_max([1],1)==[1]\nassert sliding_max([9,8,7,6],2)==[9,8,7]",
    ),
    (
        "eval_rpn",
        "逆ポーランド記法トークン列 `tokens`（`/` はゼロ方向切り捨て）を評価する関数 `eval_rpn(tokens)` を実装してください。",
        "assert eval_rpn(['2','1','+','3','*'])==9\nassert eval_rpn(['4','13','5','/','+'])==6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+'])==22",
    ),
    (
        "matrix_pow_paths",
        "0..n-1 の隣接行列 `adj` で頂点 0 から n-1 へちょうど k ステップで到達する経路数を mod (10**9+7) で返す関数 `count_k_paths(adj, k)` を実装してください。",
        "assert count_k_paths([[0,1,1],[0,0,1],[0,0,0]],2)==1\nassert count_k_paths([[1,1],[1,0]],10)==55\nassert count_k_paths([[0,1],[1,0]],5)==1",
    ),
    (
        "kmp_find_all",
        "文字列 `text` 中の `pattern` の全出現開始インデックス（重複許容）を O(N+M) で返す関数 `find_all_occurrences(text, pattern)` を実装してください（空パターンは `[]`）。",
        "assert find_all_occurrences('ababa','aba')==[0,2]\nassert find_all_occurrences('aaaaa','aa')==[0,1,2,3]\nassert find_all_occurrences('abc','')==[]",
    ),
]


def score_code_partial(text: str, test_code: str, timeout_s: float = 4.0) -> tuple[float, bool]:
    fmt = 0.0
    blks = PY_RE.findall(text)
    if blks:
        fmt += 0.2
    if text.strip() and "<think>" not in text:
        fmt += 0.1
    if not blks:
        return fmt, False

    code = blks[-1]
    test_lines = [ln for ln in test_code.splitlines() if ln.strip()]
    harness = (
        f"{code}\n\n"
        f"_passed = 0\n"
        f"_total = {len(test_lines)}\n"
        f"for _stmt in {test_lines!r}:\n"
        f"    try:\n"
        f"        exec(_stmt, globals())\n"
        f"        _passed += 1\n"
        f"    except Exception:\n"
        f"        pass\n"
        f"print(f'__PARTIAL__={{_passed}}/{{_total}}')\n"
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sol.py"
        p.write_text(harness, encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(p)], cwd=td, capture_output=True, text=True, timeout=timeout_s)
            m = re.search(r"__PARTIAL__=(\d+)/(\d+)", proc.stdout or "")
            if m:
                passed_n, total_n = int(m.group(1)), max(1, int(m.group(2)))
                if passed_n == total_n:
                    return 2.0 + fmt, True
                return round(0.2 + 1.4 * (passed_n / total_n), 4) + fmt, False
            try:
                compile(code, "<sol>", "exec")
                return 0.15 + fmt, False
            except SyntaxError:
                return fmt, False
        except subprocess.TimeoutExpired:
            return fmt, False


def main() -> int:
    parser = argparse.ArgumentParser(description="RTX 4070 ローカル Aether-Qwen3.5-9B-v2 R1-Zero GRPO トレーナー")
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--name", default="Aether-Qwen3.5-9B-v2")
    parser.add_argument("--out", default="checkpoints/Aether-Qwen3.5-9B-v2")
    parser.add_argument("--init-adapter", default=None, help="既存の LoRA アダプタ（例: v1）から継続進化する場合のパス")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--grpo-steps", type=int, default=28)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--grpo-lr", type=float, default=2.5e-5)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "evolve.log"
    hist_path = out_dir / "grpo_history.jsonl"
    log_path.write_text("", encoding="utf-8")
    if hist_path.exists():
        hist_path.unlink()

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    t_all = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU が必要です"
    gpu_name = torch.cuda.get_device_name(0)
    log(f"=== {args.name} Local RTX 4070 R1-Zero GRPO Start ===")
    log(f"GPU: {gpu_name} | base={args.model} | steps={args.grpo_steps} x {args.num_generations} | max_new={args.max_new_tokens}")

    import bitsandbytes as bnb
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    log(f"[Model] Loading {args.model} in 4-bit NF4 (BF16 compute, use_kernels=False)...")
    load_kw = dict(
        quantization_config=bnb_cfg,
        device_map={"": 0},
        dtype=torch.bfloat16,
        trust_remote_code=True,
        use_kernels=False,
    )
    try:
        model = AutoModelForImageTextToText.from_pretrained(args.model, **load_kw)
    except TypeError:
        load_kw.pop("use_kernels", None)
        model = AutoModelForImageTextToText.from_pretrained(args.model, **load_kw)
    if hasattr(model, "set_use_kernels"):
        model.set_use_kernels(False)

    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    if args.init_adapter and Path(args.init_adapter).is_dir():
        log(f"[Model] Continuing LoRA from {args.init_adapter} ...")
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        target_regex = (
            r".*language_model\.layers\.\d+\."
            r"(self_attn\.(q|k|v|o)_proj|linear_attn\.out_proj|mlp\.(gate|up|down)_proj)$"
        )
        lora_cfg = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_rank,
            target_modules=target_regex,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
    model.config.use_cache = False
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.max_length = None

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(
        f"[Model] Loaded! trainable={trainable/1e6:.2f}M | "
        f"vram_alloc={torch.cuda.memory_allocated()/(1024**3):.2f} GiB"
    )

    rng = random.Random(2026)
    pool = []
    for _ in range(3):
        for k, q, t in GRPO_CODE_POOL:
            pool.append({"id": k, "prompt": q, "answer": t})
    rng.shuffle(pool)

    def render_prompt(q: str) -> str:
        msgs = [{"role": "system", "content": CODE_SYSTEM_PROMPT}, {"role": "user", "content": q}]
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def completion_logprobs(full_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
        logits = model(input_ids=full_ids, use_cache=False).logits
        shift_logits = logits[0, prompt_len - 1 : -1, :]
        shift_labels = full_ids[0, prompt_len:]
        return -F.cross_entropy(shift_logits.float(), shift_labels, reduction="none")

    optimizer = bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=args.grpo_lr, weight_decay=0.0)
    eos_ids = model.generation_config.eos_token_id
    eos_list = [eos_ids] if isinstance(eos_ids, int) else (list(eos_ids) if isinstance(eos_ids, (list, tuple)) else [tokenizer.eos_token_id])
    eos_tensor = torch.tensor(eos_list, device="cuda", dtype=torch.long)

    rewards_hist: list[float] = []
    pass_hist: list[float] = []
    active_updates = 0
    t_grpo = time.perf_counter()

    for step in range(1, args.grpo_steps + 1):
        row = pool[(step - 1) % len(pool)]
        ptxt = render_prompt(row["prompt"])
        inp = tokenizer([ptxt], return_tensors="pt").to("cuda")
        prompt_len = int(inp["input_ids"].shape[1])

        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            gen_out = model.generate(
                input_ids=inp["input_ids"].repeat(args.num_generations, 1),
                attention_mask=inp["attention_mask"].repeat(args.num_generations, 1),
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        completions_ids: list[torch.Tensor] = []
        rewards: list[float] = []
        passes: list[bool] = []
        for g in range(args.num_generations):
            comp = gen_out[g][prompt_len:]
            eos_pos = torch.isin(comp, eos_tensor).nonzero(as_tuple=False)
            if eos_pos.numel() > 0:
                comp = comp[: int(eos_pos[0].item()) + 1]
            if comp.numel() == 0:
                comp = gen_out[g][prompt_len : prompt_len + 1]
            txt = tokenizer.decode(comp, skip_special_tokens=True)
            r, ok = score_code_partial(txt, row["answer"])
            completions_ids.append(torch.cat([inp["input_ids"][0], comp], dim=0).unsqueeze(0))
            rewards.append(r)
            passes.append(ok)

        mean_r = sum(rewards) / len(rewards)
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
        pass_rate = sum(1 for p in passes if p) / len(passes)
        rewards_hist.append(mean_r)
        pass_hist.append(pass_rate)

        kl_val = 0.0
        updated = False
        if std_r > 1e-5:
            advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]
            model.eval()
            model.config.use_cache = False
            ref_lps: list[torch.Tensor] = []
            with torch.no_grad():
                with model.disable_adapter():
                    for full_ids in completions_ids:
                        ref_lps.append(completion_logprobs(full_ids, prompt_len).detach())

            model.train()
            model.config.use_cache = False
            optimizer.zero_grad(set_to_none=True)
            for full_ids, adv, ref_lp in zip(completions_ids, advs, ref_lps):
                cur_lp = completion_logprobs(full_ids, prompt_len)
                ratio = torch.exp(cur_lp - cur_lp.detach())
                kl = torch.exp(torch.clamp(ref_lp - cur_lp, -10.0, 10.0)) - (ref_lp - cur_lp) - 1.0
                loss = (-(ratio * adv) + args.kl_beta * kl).mean() / args.num_generations
                loss.backward()
                kl_val += float(kl.mean().detach().cpu()) / args.num_generations

            prog = (step - 1) / max(1, args.grpo_steps - 1)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = args.grpo_lr * scale
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            active_updates += 1
            updated = True

        vram_peak = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        rec = {
            "step": step,
            "id": row["id"],
            "mean_reward": round(mean_r, 3),
            "pass_rate": round(pass_rate, 3),
            "updated": updated,
            "kl": round(kl_val, 4),
            "vram_gb": vram_peak,
        }
        with hist_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if step == 1 or step % 4 == 0 or step == args.grpo_steps:
            avg10_r = sum(rewards_hist[-10:]) / len(rewards_hist[-10:])
            avg10_p = sum(pass_hist[-10:]) / len(pass_hist[-10:])
            log(
                f"  [GRPO {step:02d}/{args.grpo_steps}] task={row['id']} r={mean_r:.2f} (avg10={avg10_r:.2f}) "
                f"pass={pass_rate:.0%} (avg10={avg10_p:.0%}) upd={active_updates} kl={kl_val:.4f} vram={vram_peak:.2f}G"
            )
        if step % 6 == 0:
            torch.cuda.empty_cache()

    grpo_dt = time.perf_counter() - t_grpo
    adapter_dir = out_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    log(f"[Export] Saved LoRA adapter to {adapter_dir}")

    # VRAM を完全解放してから FP16 GGUF 変換 + C++ CUDA 厳密ベンチを実行
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    del optimizer, model
    gc.collect()
    torch.cuda.empty_cache()

    # FP16 LoRA GGUF 変換
    lora_gguf = out_dir / f"{args.name}-lora-f16.gguf"
    base_cfg_dir = Path("checkpoints/Aether-Qwen3.5-9B-v1/base_cfg")
    env = {**os.environ, "PYTHONPATH": str(Path("tools/llama-cpp").resolve())}
    log(f"[Export] Converting LoRA to FP16 GGUF: {lora_gguf}")
    subprocess.run(
        [
            sys.executable,
            "tools/llama-cpp/convert_lora_to_gguf.py",
            "--base",
            str(base_cfg_dir),
            "--outtype",
            "f16",
            "--outfile",
            str(lora_gguf),
            str(adapter_dir),
        ],
        env=env,
        check=True,
    )
    log(f"[Export] GGUF ready: {lora_gguf} ({lora_gguf.stat().st_size / (1024**2):.1f} MiB)")

    # C++ CUDA GGUF 上で Held-out 24問を 2048 トークン上限で厳密評価
    base_gguf = Path("checkpoints/Aether-Qwen3.5-9B-v1/gguf/Qwen3.5-9B-Q4_K_M.gguf")
    bench_v2 = None
    if base_gguf.is_file():
        log("[Eval] Running C++ CUDA GGUF Held-out 24 benchmark (max_tokens=2048)...")
        bench_v2 = eval_gguf(args.name, base_gguf, lora_gguf, max_tokens=2048)
        log(f"[Eval] {json.dumps(bench_v2, ensure_ascii=False)}")

    report = {
        "custom_model": args.name,
        "seed_model": args.model,
        "gpu": gpu_name,
        "lora_rank": args.lora_rank,
        "trainable_params_m": round(trainable / 1e6, 2),
        "grpo_steps": args.grpo_steps,
        "active_updates": active_updates,
        "mean_reward_first10": round(sum(rewards_hist[:10]) / max(1, len(rewards_hist[:10])), 3),
        "mean_reward_last10": round(sum(rewards_hist[-10:]) / max(1, len(rewards_hist[-10:])), 3),
        "pass_rate_first10": round(sum(pass_hist[:10]) / max(1, len(pass_hist[:10])), 3),
        "pass_rate_last10": round(sum(pass_hist[-10:]) / max(1, len(pass_hist[-10:])), 3),
        "peak_vram_gb": peak_vram_gb,
        "grpo_elapsed_s": round(grpo_dt, 1),
        "gguf_eval": bench_v2,
        "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
    }
    (out_dir / "evolve_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"ALL DONE ({report['elapsed_min']:.2f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
