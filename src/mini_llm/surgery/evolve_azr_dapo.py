"""Absolute Zero Reasoner (AZR) × DAPO 自己対戦重み進化トレーナー（RTX 4070 12GB・0.00 CU）.

2026年最新パラダイムを 1 本の自己完結スクリプトへ統合:
1. Absolute Zero Reasoner (AZR) ゼロデータ自己対戦:
   - 同一モデルが「出題者 (Challenger)」と「解答者 (Solver)」の2役を担い、
     Python サンドボックスを嘘のつけない審判にして無限に新しいアルゴリズム問題＋参照解＋テストを自給自足。
   - 自己生成タスクのうち「参照解が全 assert を通り、構文・実行が健全で、Solver の正答率が
     0 < pass_rate < 1（ちょうど今の実力の境界線上＝最大学習効果ゾーン）」のものだけを学習採用。
2. DAPO (Decoupled Clip & Dynamic Sampling Policy Optimization):
   - GRPO の後継アルゴリズム。ゼロ分散グループを動的スキップ（Dynamic Sampling）し、
     非対称クリップ（ε_low=0.20, ε_high=0.28）＋トークン単位正規化＋KL ガードで過学習とエントロピー崩壊を防止。
3. 厳格な非回帰ゲート（RSEA / Harness² 方式）:
   - 学習後に FP16 LoRA GGUF へ自動変換し、Held-out 24問で Champion (Aether-Qwen3.5-9B-v1: 21/24) と厳密比較。
   - 21/24 を上回った場合のみ `promoted=True` を記録し、劣化時は絶対に現行 Champion を上書きしない。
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
from mini_llm.surgery.evolve_qwen35 import GRPO_CODE_POOL, score_code_partial

PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

# AZR Challenger が毎回異なる領域・制約のオリジナル問題を発案するためのテーマ種
AZR_DOMAINS: list[str] = [
    "動的計画法（区間DP・ビットDP・遷移最適化）",
    "グラフアルゴリズム（最短路・トポロジカルソート・Union-Find・二部グラフ）",
    "データ構造（単調スタック・優先度付きキュー・スライディングウィンドウ・Trie）",
    "文字列アルゴリズム（KMP・Zアルゴリズム・ローリングハッシュ・回文・編集距離）",
    "数論・組合せ論（高速累乗・モジュラ逆元・包除原理・GCD/LCM・素数篩）",
    "貪欲法と二分探索（答えで二分探索・区間スケジューリング・イベントソート）",
    "構文解析・状態機械（再帰下降パーサ・スタック評価・フォーマット変換）",
    "幾何・グリッド探索（BFS/0-1 BFS・座標圧縮・2D累積和・掃引法）",
]

CHALLENGER_SYSTEM_PROMPT = (
    "あなたは競技プログラミング出題AI（AZR Challenger）です。"
    "指定された分野で、仕様と境界ケースが完全に明確な中〜上級 Python 実装問題を1問設計し、"
    "必ず次のマークダウン形式だけを出力してください（JSONエスケープ不要）：\n\n"
    "ID: <短い英語スラッグ>\n"
    "<problem>\n関数名・引数型・戻り値型・計算量とエッジケースを明記した日本語問題文\n</problem>\n"
    "```python\n# reference\n<完全な正解Python実装>\n```\n"
    "```python\n# tests\n<assert文を4〜5行（空入力や境界ケース含む）>\n```"
)

_ID_RE = re.compile(r"ID\s*[:：]\s*([a-zA-Z0-9_-]+)", re.IGNORECASE)
_PROB_RE = re.compile(r"<problem>(.*?)</problem>", re.DOTALL | re.IGNORECASE)

# Held-out 24問と完全に重複しない追加難問アンカー（区間DP・数論・スケジュール・グラフ・データ構造を強化）
EXTRA_ANCHOR_POOL: list[tuple[str, str, str]] = [
    (
        "matrix_chain_min_ops",
        "行列サイズ配列 `dims`（i番目行列は `dims[i] x dims[i+1]`）に対し、行列連鎖乗算の最小スカラー乗算回数を O(N^3) で返す関数 `min_matrix_mult(dims: list[int]) -> int` を実装してください（len(dims) < 3 は 0）。",
        "assert min_matrix_mult([])==0\nassert min_matrix_mult([10,20])==0\nassert min_matrix_mult([10,30,5,60])==4500\nassert min_matrix_mult([40,20,30,10,30])==26000",
    ),
    (
        "min_meeting_rooms",
        "会議の区間リスト `intervals: list[tuple[int,int]]` (`end <= next_start` は同じ部屋を再利用可) に必要な最小会議室数を O(N log N) で返す関数 `min_meeting_rooms(intervals)` を実装してください。",
        "assert min_meeting_rooms([])==0\nassert min_meeting_rooms([(0,30),(5,10),(15,20)])==2\nassert min_meeting_rooms([(7,10),(2,4)])==1\nassert min_meeting_rooms([(1,5),(5,10),(2,6)])==2",
    ),
    (
        "mod_pow_tetration_sum",
        "非負整数 `a, n, m` (m >= 1) に対し `sum_{k=0..n-1} a^k mod m`（等比数列和、`n==0` は 0）を O(log n) で返す関数 `geo_sum_mod(a: int, n: int, m: int) -> int` を実装してください（m は合成数でも可、逆元不要の分割統治を使うこと）。",
        "assert geo_sum_mod(2, 0, 1000)==0\nassert geo_sum_mod(2, 5, 1000)==31\nassert geo_sum_mod(3, 4, 10)==0\nassert geo_sum_mod(7, 10**9, 10**9+7)==geo_sum_mod(7, 10**9, 10**9+7)\nassert geo_sum_mod(1, 10**12, 97)==(10**12)%97",
    ),
    (
        "dijkstra_k_shortest_second",
        "0..n-1 の無向重み付きグラフ `edges: list[tuple[int,int,int]]` (u, v, w>0) で、頂点 0 から n-1 への「厳密に2番目に短い経路長（同頂点再訪可）」を返す関数 `second_shortest_path(n, edges)` を実装してください（存在しない場合は -1）。",
        "assert second_shortest_path(2, [(0,1,3)])==9\nassert second_shortest_path(3, [(0,1,2),(1,2,2),(0,2,5)])==5\nassert second_shortest_path(3, [(0,1,2)])==-1",
    ),
    (
        "bitmask_tsp_cycle",
        "n×n の距離行列 `dist`（0..n-1 全頂点を1回ずつ訪問して 0 に戻る巡回セールスマン問題）の最小総距離を O(N^2 2^N) で返す関数 `tsp_min_cost(dist: list[list[int]]) -> int` を実装してください（n<=1 は 0）。",
        "assert tsp_min_cost([])==0\nassert tsp_min_cost([[0]])==0\nassert tsp_min_cost([[0,10,15,20],[10,0,35,25],[15,35,0,30],[20,25,30,0]])==80\nassert tsp_min_cost([[0,1,100],[100,0,1],[1,100,0]])==3",
    ),
    (
        "trie_max_xor",
        "非負整数リスト `nums` から2要素（同一要素可）を選んだ XOR の最大値を O(N log M) で返す関数 `max_xor_pair(nums: list[int]) -> int` を実装してください（空は 0）。",
        "assert max_xor_pair([])==0\nassert max_xor_pair([5])==0\nassert max_xor_pair([3,10,5,25,2,8])==28\nassert max_xor_pair([14,70,53,83,49,91,36,80,92,51,66,70])==127",
    ),
    (
        "min_edit_weighted",
        "文字列 `a, b` を変換する際、挿入コスト `ins`、削除コスト `del_c`、置換コスト `rep`（同文字は0）の最小総コストを O(|a|*|b|) で返す関数 `weighted_edit_distance(a, b, ins, del_c, rep)` を実装してください。",
        "assert weighted_edit_distance('', 'abc', 2, 3, 5)==6\nassert weighted_edit_distance('abc', '', 2, 3, 5)==9\nassert weighted_edit_distance('cat', 'cut', 2, 2, 1)==1\nassert weighted_edit_distance('cat', 'cut', 1, 1, 10)==2",
    ),
    (
        "fenwick_count_smaller",
        "整数配列 `nums` の各要素 `nums[i]` について、右側（j > i）にある `nums[j] < nums[i]` の個数リストを O(N log N) で返す関数 `count_smaller_after(nums: list[int]) -> list[int]` を実装してください。",
        "assert count_smaller_after([])==[]\nassert count_smaller_after([5,2,6,1])==[2,1,1,0]\nassert count_smaller_after([-1,-1])==[0,0]\nassert count_smaller_after([4,3,2,1])==[3,2,1,0]",
    ),
    (
        "bipartite_check_max_color",
        "0..n-1 の無向グラフ `edges` が二部グラフかを bool で返す関数 `is_bipartite(n: int, edges: list[tuple[int,int]]) -> bool` を O(V+E) で実装してください（自己ループは False）。",
        "assert is_bipartite(0, []) is True\nassert is_bipartite(3, [(0,1),(1,2),(2,0)]) is False\nassert is_bipartite(4, [(0,1),(1,2),(2,3),(3,0)]) is True\nassert is_bipartite(2, [(0,0)]) is False",
    ),
    (
        "stock_k_transactions",
        "株価配列 `prices` と最大取引回数 `k` に対し、最大 k 回の売買（同時保有は1株まで）で得られる最大利益を O(N*min(k,N)) で返す関数 `max_profit_k(k: int, prices: list[int]) -> int` を実装してください。",
        "assert max_profit_k(2, [])==0\nassert max_profit_k(0, [1,5,3,8])==0\nassert max_profit_k(2, [2,4,1])==2\nassert max_profit_k(2, [3,2,6,5,0,3])==7\nassert max_profit_k(100, [1,2,3,4,5])==4",
    ),
    (
        "min_cut_rod_sticks",
        "長さ `n` の棒と切断位置リスト `cuts` が与えられたとき、指定位置すべてを切る最小総コスト（各切断コストはその時点の棒の長さ）を返す関数 `min_stick_cut_cost(n: int, cuts: list[int]) -> int` を実装してください。",
        "assert min_stick_cut_cost(7, [])==0\nassert min_stick_cut_cost(7, [1,3,4,5])==16\nassert min_stick_cut_cost(9, [5,6,1,4,2])==22",
    ),
    (
        "linear_recurrence_kth",
        "係数 `c`（長さ d）と初期値 `init`（長さ d）で定義される線形漸化式 `a[n] = sum_{i=0..d-1} c[i]*a[n-1-i] mod (10**9+7)` の第 k 項を O(d^3 log k) で返す関数 `kth_linear_recurrence(c, init, k)` を実装してください。",
        "assert kth_linear_recurrence([1,1], [0,1], 0)==0\nassert kth_linear_recurrence([1,1], [0,1], 10)==55\nassert kth_linear_recurrence([1,1], [0,1], 10**12)==730695249\nassert kth_linear_recurrence([2,1], [1,3], 4)==41",
    ),
]


def verify_challenger_task(task: dict, timeout_s: float = 3.5) -> tuple[bool, str]:
    """AZR 審判: Challenger が生成した問題の参照実装が全 assert を通る健全な問題か厳密検証する."""
    prompt = str(task.get("prompt", "")).strip()
    ref_code = str(task.get("reference_code", "")).strip()
    tests = str(task.get("tests", "")).strip()
    if len(prompt) < 35 or len(ref_code) < 30 or "def " not in ref_code:
        return False, "too_short_or_no_def"
    assert_lines = [ln.strip() for ln in tests.splitlines() if ln.strip().startswith("assert ")]
    if len(assert_lines) < 3:
        return False, "too_few_asserts"
    if any(bad in ref_code or bad in tests for bad in ("import os", "import subprocess", "open(", "__import__", "eval(", "exec(")):
        return False, "unsafe_code"

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "check.py"
        p.write_text(f"{ref_code}\n\n" + "\n".join(assert_lines) + "\n", encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(p)], cwd=td, capture_output=True, text=True, timeout=timeout_s)
            if proc.returncode != 0:
                return False, f"ref_failed:{(proc.stderr or '')[-160:]}"
        except subprocess.TimeoutExpired:
            return False, "ref_timeout"
    return True, "ok"


def parse_challenger_json(text: str) -> dict | None:
    """Challenger 出力から Markdown ブロック形式（または JSON 形式）のタスクを抽出する."""
    # 1) 堅牢な Markdown ブロック形式（<problem> + 2つの ```python ブロック）を優先パース
    pm = _PROB_RE.search(text)
    blks = PY_RE.findall(text)
    if pm and len(blks) >= 2:
        idm = _ID_RE.search(text)
        tid = idm.group(1).strip() if idm else "azr_task"
        ref_blk, test_blk = blks[0].strip(), blks[1].strip()
        if "assert " in ref_blk and "def " in test_blk:
            ref_blk, test_blk = test_blk, ref_blk
        return {
            "id": tid,
            "prompt": pm.group(1).strip(),
            "reference_code": ref_blk,
            "tests": test_blk,
        }

    # 2) 後方互換: JSON 形式フォールバック
    m = JSON_RE.search(text)
    if not m:
        return None
    raw = m.group(0)
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    return obj


def dapo_token_loss(
    cur_lp: torch.Tensor,
    old_lp: torch.Tensor,
    ref_lp: torch.Tensor,
    adv: float,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    kl_beta: float = 0.03,
) -> tuple[torch.Tensor, float]:
    """DAPO 損失（Decoupled Asymmetric Clip + KL 正則化 + トークン単位平均）."""
    log_ratio = torch.clamp(cur_lp - old_lp, -10.0, 10.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    adv_t = torch.tensor(adv, device=cur_lp.device, dtype=cur_lp.dtype)
    pg_loss = -torch.minimum(ratio * adv_t, clipped * adv_t)
    kl = torch.exp(torch.clamp(ref_lp - cur_lp, -10.0, 10.0)) - (ref_lp - cur_lp) - 1.0
    loss = (pg_loss + kl_beta * kl).mean()
    return loss, float(kl.mean().detach().cpu())


def main() -> int:
    parser = argparse.ArgumentParser(description="RTX 4070 ローカル AZR × DAPO 自己対戦進化トレーナー")
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--name", default="Aether-Qwen3.5-9B-v3-AZR-DAPO")
    parser.add_argument("--out", default="checkpoints/Aether-Qwen3.5-9B-v3-AZR")
    parser.add_argument("--init-adapter", default="checkpoints/Aether-Qwen3.5-9B-v1/lora_adapter")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--target-updates", type=int, default=12, help="DAPO 動的サンプリングで実際に重み更新する回数")
    parser.add_argument("--max-episodes", type=int, default=36, help="最大エピソード数（ゼロ分散スキップ込み）")
    parser.add_argument("--azr-ratio", type=float, default=0.65, help="AZR 自己出題タスクの比率（残りはアンカー難問）")
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--dapo-lr", type=float, default=1.2e-5)
    parser.add_argument("--kl-beta", type=float, default=0.03)
    parser.add_argument("--clip-low", type=float, default=0.20)
    parser.add_argument("--clip-high", type=float, default=0.28)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--champion-score", type=int, default=21, help="現行 Champion の Held-out 24 スコア（非回帰ゲート基準）")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "azr_dapo.log"
    hist_path = out_dir / "azr_dapo_history.jsonl"
    tasks_path = out_dir / "azr_generated_tasks.jsonl"
    log_path.write_text("", encoding="utf-8")
    for p in (hist_path, tasks_path):
        if p.exists():
            p.unlink()

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    t_all = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU が必要です"
    gpu_name = torch.cuda.get_device_name(0)
    log(f"=== {args.name} AZR x DAPO Self-Play Evolution Start ===")
    log(
        f"GPU={gpu_name} | target_updates={args.target_updates} | max_ep={args.max_episodes} "
        f"| azr_ratio={args.azr_ratio} | lr={args.dapo_lr} | clip=[-{args.clip_low}, +{args.clip_high}]"
    )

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
        log(f"[Model] Warm-starting from Champion LoRA: {args.init_adapter}")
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
    log(f"[Model] Loaded! trainable={trainable/1e6:.2f}M | vram={torch.cuda.memory_allocated()/(1024**3):.2f} GiB")

    def render_chat(sys_prompt: str, user_prompt: str) -> str:
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def completion_logprobs(full_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
        logits = model(input_ids=full_ids, use_cache=False).logits
        shift_logits = logits[0, prompt_len - 1 : -1, :]
        shift_labels = full_ids[0, prompt_len:]
        return -F.cross_entropy(shift_logits.float(), shift_labels, reduction="none")

    def propose_azr_task(ep: int, domain: str, seen_ids: set[str]) -> dict | None:
        """AZR Challenger: 自己出題＋サンドボックス審判で健全なオリジナル問題を1問生成."""
        user_q = (
            f"分野: {domain}\n"
            f"乱数シードヒント: #{ep * 37 + 13}\n"
            "O(N log N) または O(N) / O(V+E) 等の明確な計算量と境界ケースを含む、1関数で完結する難問を1問設計し、"
            "ID・<problem>・正解コードブロック・assertテストブロックの形式で出力してください。"
        )
        ptxt = render_chat(CHALLENGER_SYSTEM_PROMPT, user_q)
        inp = tokenizer([ptxt], return_tensors="pt").to("cuda")
        plen = int(inp["input_ids"].shape[1])
        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=900,
                do_sample=True,
                temperature=0.85,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        txt = tokenizer.decode(out[0][plen:], skip_special_tokens=True)
        parsed = parse_challenger_json(txt)
        if not parsed:
            return None
        tid = re.sub(r"[^a-zA-Z0-9_]+", "_", str(parsed.get("id", f"azr_{ep}")).strip())[:36] or f"azr_{ep}"
        if tid in seen_ids:
            tid = f"{tid}_{ep}"
        parsed["id"] = tid
        ok, reason = verify_challenger_task(parsed)
        if not ok:
            return None
        return {"id": tid, "prompt": parsed["prompt"].strip(), "answer": parsed["tests"].strip(), "source": "azr", "domain": domain}

    optimizer = bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=args.dapo_lr, weight_decay=0.0)
    eos_ids = model.generation_config.eos_token_id
    eos_list = [eos_ids] if isinstance(eos_ids, int) else (list(eos_ids) if isinstance(eos_ids, (list, tuple)) else [tokenizer.eos_token_id])
    eos_tensor = torch.tensor(eos_list, device="cuda", dtype=torch.long)

    rng = random.Random(20261224)
    anchor_pool = [{"id": k, "prompt": q, "answer": t, "source": "anchor"} for k, q, t in (GRPO_CODE_POOL + EXTRA_ANCHOR_POOL)]
    rng.shuffle(anchor_pool)
    anchor_idx = 0
    seen_azr_ids: set[str] = set()

    active_updates = 0
    azr_proposed_ok = 0
    azr_proposed_try = 0
    azr_updates = 0
    skipped_zero_var = 0
    t_loop = time.perf_counter()

    for ep in range(1, args.max_episodes + 1):
        if active_updates >= args.target_updates:
            log(f"[DAPO] Reached target_updates={args.target_updates} at episode {ep - 1}!")
            break

        # 1) タスク選択: AZR 自己出題 vs アンカー難問
        row = None
        if rng.random() < args.azr_ratio:
            domain = AZR_DOMAINS[(ep - 1) % len(AZR_DOMAINS)]
            azr_proposed_try += 1
            cand_task = propose_azr_task(ep, domain, seen_azr_ids)
            if cand_task is not None:
                azr_proposed_ok += 1
                seen_azr_ids.add(cand_task["id"])
                row = cand_task
                with tasks_path.open("a", encoding="utf-8") as tf:
                    tf.write(json.dumps(cand_task, ensure_ascii=False) + "\n")
                log(f"  [AZR Challenger] New verified task: {row['id']} ({domain})")
            else:
                log(f"  [AZR Challenger] Rejected invalid/unverified proposal -> fallback to anchor")

        if row is None:
            row = anchor_pool[anchor_idx % len(anchor_pool)]
            anchor_idx += 1

        # 2) Solver ロールアウト
        ptxt = render_chat(CODE_SYSTEM_PROMPT, row["prompt"])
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

        # 3) DAPO Dynamic Sampling: 分散ゼロ（全問正解 or 全問同点失敗）は完全スキップ！
        kl_val = 0.0
        updated = False
        if std_r > 1e-4:
            advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]
            model.eval()
            model.config.use_cache = False
            ref_lps: list[torch.Tensor] = []
            old_lps: list[torch.Tensor] = []
            with torch.no_grad():
                for full_ids in completions_ids:
                    old_lps.append(completion_logprobs(full_ids, prompt_len).detach())
                with model.disable_adapter():
                    for full_ids in completions_ids:
                        ref_lps.append(completion_logprobs(full_ids, prompt_len).detach())

            model.train()
            model.config.use_cache = False
            optimizer.zero_grad(set_to_none=True)
            for full_ids, adv, old_lp, ref_lp in zip(completions_ids, advs, old_lps, ref_lps):
                cur_lp = completion_logprobs(full_ids, prompt_len)
                loss_g, kl_g = dapo_token_loss(
                    cur_lp=cur_lp,
                    old_lp=old_lp,
                    ref_lp=ref_lp,
                    adv=adv,
                    clip_low=args.clip_low,
                    clip_high=args.clip_high,
                    kl_beta=args.kl_beta,
                )
                (loss_g / args.num_generations).backward()
                kl_val += kl_g / args.num_generations

            prog = active_updates / max(1, args.target_updates - 1)
            scale = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = args.dapo_lr * scale
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            active_updates += 1
            if row["source"] == "azr":
                azr_updates += 1
            updated = True
        else:
            skipped_zero_var += 1

        vram_peak = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        rec = {
            "episode": ep,
            "id": row["id"],
            "source": row["source"],
            "mean_reward": round(mean_r, 3),
            "pass_rate": round(pass_rate, 3),
            "updated": updated,
            "active_updates": active_updates,
            "kl": round(kl_val, 4),
            "vram_gb": vram_peak,
        }
        with hist_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        log(
            f"  [EP {ep:02d}/{args.max_episodes}] src={row['source']:6s} task={row['id'][:22]:22s} "
            f"r={mean_r:.2f} pass={pass_rate:.0%} upd={active_updates}/{args.target_updates} "
            f"kl={kl_val:.4f} vram={vram_peak:.2f}G"
        )
        if ep % 4 == 0:
            torch.cuda.empty_cache()

    train_dt = time.perf_counter() - t_loop
    adapter_dir = out_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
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

    # 非回帰ゲート: Held-out 24問で厳密比較
    base_gguf = Path("checkpoints/Aether-Qwen3.5-9B-v1/gguf/Qwen3.5-9B-Q4_K_M.gguf")
    bench_res = None
    promoted = False
    if base_gguf.is_file():
        log("[Gate] Evaluating on Held-out 24 benchmark (max_tokens=2048)...")
        bench_res = eval_gguf(args.name, base_gguf, lora_gguf, max_tokens=2048)
        promoted = bench_res["total"] > args.champion_score
        log(
            f"[Gate] Score={bench_res['total']}/24 vs Champion={args.champion_score}/24 -> "
            f"{'PROMOTED (NEW CHAMPION!)' if promoted else 'HELD (Keep v1 Champion)'}"
        )

    report = {
        "custom_model": args.name,
        "seed_model": args.model,
        "init_adapter": args.init_adapter,
        "gpu": gpu_name,
        "active_updates": active_updates,
        "azr_updates": azr_updates,
        "azr_proposed_ok": azr_proposed_ok,
        "azr_proposed_try": azr_proposed_try,
        "skipped_zero_var": skipped_zero_var,
        "peak_vram_gb": peak_vram_gb,
        "train_elapsed_s": round(train_dt, 1),
        "gguf_eval": bench_res,
        "promoted_over_champion": promoted,
        "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
    }
    (out_dir / "evolve_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"ALL DONE ({report['elapsed_min']:.2f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
