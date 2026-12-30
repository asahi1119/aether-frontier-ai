"""Colab L4 (24GB) 上で最新 Qwen/Qwen3.5-9B を R1-Zero 純粋 GRPO で独自進化させるジョブ本体."""

from __future__ import annotations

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
import traceback
import zipfile
from pathlib import Path
from typing import Any

LOG_PATH = Path("/content/run.log")
HISTORY_PATH = Path("/content/grpo_history.jsonl")


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
ANS_RE = re.compile(r"####\s*([^\n]+)")

SYSTEM_PROMPT = (
    "あなたは世界最高水準の万能エンジニア兼推論AI（Aether-Qwen3.5 Frontier AI）です。"
    "エッジケースと計算量を厳密に満たす完全な Python 関数を ```python ... ``` ブロックに書き、"
    "数値・根拠質問では最後に `#### <答え>` を1行で明記してください。"
)

# Frontier 級 Held-out 24問（訓練プールとは完全分離）
HELD_OUT_CODE: list[tuple[str, str, str]] = [
    (
        "palindrome_min_cut",
        "文字列 s をすべて回文の部分文字列に分割するとき、必要な最小カット数を O(N^2) で返す関数 `min_palindrome_cuts(s: str) -> int` を実装してください。",
        "assert min_palindrome_cuts('')==0\nassert min_palindrome_cuts('a')==0\nassert min_palindrome_cuts('aab')==1\nassert min_palindrome_cuts('abacdc')==1\nassert min_palindrome_cuts('abccbc')==2",
    ),
    (
        "distinct_subseq_mod",
        "文字列 s の部分列のうち t と一致するものの個数を mod (10**9+7) で返す関数 `num_distinct_subseq(s: str, t: str) -> int` を実装してください。",
        "assert num_distinct_subseq('rabbbit', 'rabbit')==3\nassert num_distinct_subseq('babgbag', 'bag')==5\nassert num_distinct_subseq('abc', '')==1\nassert num_distinct_subseq('', 'a')==0",
    ),
    (
        "interval_job_profit",
        "各ジョブが `(start, end, profit)` で与えられるリスト jobs に対し、互いに時間が重ならない（end <= next_start は許可）ジョブを選んで得られる最大利益を O(N log N) で返す関数 `max_job_profit(jobs: list[tuple[int, int, int]]) -> int` を実装してください。",
        "assert max_job_profit([])==0\nassert max_job_profit([(1,3,50),(2,4,10),(3,5,40),(3,6,70)])==120\nassert max_job_profit([(1,2,20),(2,5,20),(3,10,100),(4,6,70),(6,9,60)])==150",
    ),
    (
        "osa_distance",
        "文字列 a, b に対して、挿入・削除・置換および隣接2文字のスワップ（いずれもコスト1）を含む最適文字列整列距離（OSA / restricted Damerau-Levenshtein）を返す関数 `osa_distance(a: str, b: str) -> int` を実装してください。",
        "assert osa_distance('', '')==0\nassert osa_distance('ca', 'abc')==3\nassert osa_distance('ab', 'ba')==1\nassert osa_distance('kitten', 'sitting')==3\nassert osa_distance('abcdef', 'abcfed')==2",
    ),
    (
        "count_scc",
        "0..n-1 の有向グラフ edges (u, v) に対して、強連結成分（SCC）の個数を O(V+E) で返す関数 `count_scc(n: int, edges: list[tuple[int, int]]) -> int` を実装してください。",
        "assert count_scc(0, [])==0\nassert count_scc(5, [(0,1),(1,2),(2,0),(1,3),(3,4)])==3\nassert count_scc(4, [(0,1),(1,2),(2,3),(3,0)])==1\nassert count_scc(4, [(0,1),(2,3)])==4",
    ),
    (
        "largest_rect_hist",
        "非負整数リスト heights で表されるヒストグラム内の最大長方形面積を O(N) で返す関数 `largest_rectangle_area(heights: list[int]) -> int` を実装してください。",
        "assert largest_rectangle_area([])==0\nassert largest_rectangle_area([2,1,5,6,2,3])==10\nassert largest_rectangle_area([2,4])==4\nassert largest_rectangle_area([6,2,5,4,5,1,6])==12",
    ),
    (
        "count_inversions",
        "整数リスト nums の転倒数（i < j かつ nums[i] > nums[j] の組数）を O(N log N) で返す関数 `count_inversions(nums: list[int]) -> int` を実装してください。",
        "assert count_inversions([])==0\nassert count_inversions([2,4,1,3,5])==3\nassert count_inversions([5,4,3,2,1])==10\nassert count_inversions(list(range(200,0,-1)))==19900",
    ),
    (
        "fib_mod",
        "非負整数 n に対し F(n) mod (10**9+7) (F(0)=0,F(1)=1) を O(log n) で返す関数 `fib_mod(n: int) -> int` を実装してください。",
        "assert fib_mod(0)==0\nassert fib_mod(10)==55\nassert fib_mod(10**12)==730695249",
    ),
    (
        "lfu_cache",
        "容量 `capacity` の `LFUCache` クラスを O(1) 操作で実装してください（`get(key)->int`, `put(key, val)->None`、最小頻度同率時は最古利用を削除、`capacity==0` 対応）。",
        "c=LFUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; assert c.get(3)==3; c.put(4,4); assert c.get(1)==-1; assert c.get(3)==3; assert c.get(4)==4\nz=LFUCache(0); z.put(1,1); assert z.get(1)==-1",
    ),
    (
        "alien_order",
        "未知の言語の辞書順ソート済み単語リスト `words` から、矛盾がなければ辞書順最小の有効な文字順序文字列を返し、矛盾（例: 接頭辞違反や閉路）があれば空文字 `''` を返す関数 `alien_order(words: list[str]) -> str` を実装してください。",
        "assert alien_order(['wrt','wrf','er','ett','rftt'])=='wertf'\nassert alien_order(['z','x','z'])==''\nassert alien_order(['abc','ab'])==''\nassert alien_order(['z','z'])=='z'",
    ),
    (
        "trapping_rain_2d",
        "2D 標高マップ `height_map: list[list[int]]` に溜まる雨水の総量を返す関数 `trap_rain_water_2d(height_map: list[list[int]]) -> int` を実装してください。",
        "assert trap_rain_water_2d([[1,4,3,1,3,2],[3,2,1,3,2,4],[2,3,3,2,3,1]])==4\nassert trap_rain_water_2d([[3,3,3,3,3],[3,2,2,2,3],[3,2,1,2,3],[3,2,2,2,3],[3,3,3,3,3]])==10\nassert trap_rain_water_2d([])==0",
    ),
    (
        "max_flow_dinic",
        "頂点 0..n-1 と容量付き有向辺 `edges: list[tuple[int,int,int]]` (u, v, cap) が与えられたとき、始点 `s` から終点 `t` への最大流を返す関数 `max_flow(n: int, edges: list[tuple[int,int,int]], s: int, t: int) -> int` を実装してください（並列辺も合算）。",
        "assert max_flow(4, [(0,1,3),(0,2,2),(1,2,1),(1,3,2),(2,3,3)], 0, 3)==5\nassert max_flow(2, [(0,1,4),(0,1,5)], 0, 1)==9\nassert max_flow(3, [(0,1,5)], 0, 2)==0",
    ),
    (
        "wildcard_match",
        "文字列 `s` と `?`（任意1文字）および `*`（任意0文字以上）を含むパターン `p` が完全一致するか O(|s|*|p|) 以下で返す関数 `is_wildcard_match(s: str, p: str) -> bool` を実装してください。",
        "assert is_wildcard_match('aa', 'a') is False\nassert is_wildcard_match('aa', '*') is True\nassert is_wildcard_match('adceb', '*a*b') is True\nassert is_wildcard_match('acdcb', 'a*c?b') is False\nassert is_wildcard_match('a'*50+'b', '*a*a*a*a*c') is False",
    ),
    (
        "shortest_superseq",
        "2つの文字列 `a`, `b` の両方を部分列として含む最短文字列（Shortest Common Supersequence）の **長さ** を返す関数 `scs_length(a: str, b: str) -> int` を実装してください。",
        "assert scs_length('abac', 'cab')==5\nassert scs_length('geek', 'eke')==5\nassert scs_length('', 'abc')==3\nassert scs_length('abc', 'abc')==3",
    ),
    (
        "min_cost_connect",
        "2D 平面上の点リスト `points: list[tuple[int,int]]` をマンハッタン距離の辺ですべて連結する最小全域木（MST）の総コストを返す関数 `min_cost_connect_points(points: list[tuple[int,int]]) -> int` を実装してください。",
        "assert min_cost_connect_points([])==0\nassert min_cost_connect_points([(0,0),(2,2),(3,10),(5,2),(7,0)])==20\nassert min_cost_connect_points([(3,12),(-2,5),(-4,1)])==18",
    ),
    (
        "count_range_sum",
        "整数配列 `nums` と範囲 `[lower, upper]` に対し、連続部分配列の和が `lower <= sum <= upper` を満たす区間 `(i, j)` (i <= j) の個数を O(N log N) で返す関数 `count_range_sum(nums: list[int], lower: int, upper: int) -> int` を実装してください。",
        "assert count_range_sum([-2,5,-1], -2, 2)==3\nassert count_range_sum([0], 0, 0)==1\nassert count_range_sum([1,-1,1,-1], 0, 0)==4",
    ),
]

# GRPO 訓練用難問コーディングプール（Held-out と完全分離）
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


def exec_python_test(code: str, test_code: str, timeout_s: float = 4.0, partial: bool = False) -> float:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sol.py"
        if not partial:
            p.write_text(f"{code}\n\n{test_code}\n", encoding="utf-8")
            try:
                proc = subprocess.run([sys.executable, "-I", str(p)], cwd=td, capture_output=True, timeout=timeout_s)
                if proc.returncode == 0:
                    return 2.0
                try:
                    compile(code, "<sol>", "exec")
                    return 0.3
                except SyntaxError:
                    return 0.0
            except subprocess.TimeoutExpired:
                return 0.0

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
        p.write_text(harness, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(p)], cwd=td, capture_output=True, text=True, timeout=timeout_s
            )
            m = re.search(r"__PARTIAL__=(\d+)/(\d+)", proc.stdout or "")
            if m:
                passed_n, total_n = int(m.group(1)), max(1, int(m.group(2)))
                if passed_n == total_n:
                    return 2.0
                return round(0.2 + 1.4 * (passed_n / total_n), 4)
            try:
                compile(code, "<sol>", "exec")
                return 0.15
            except SyntaxError:
                return 0.0
        except subprocess.TimeoutExpired:
            return 0.0


def score_completion(text: str, task_type: str, answer: str, partial_code: bool = False) -> tuple[float, bool]:
    fmt = 0.0
    if PY_RE.search(text) or ANS_RE.search(text):
        fmt += 0.2
    if text.strip() and "<think>" not in text:
        fmt += 0.1
    if task_type == "code":
        blks = PY_RE.findall(text)
        corr = exec_python_test(blks[-1], answer, partial=partial_code) if blks else 0.0
        return corr + fmt, corr >= 2.0
    ms = ANS_RE.findall(text)
    val = re.sub(r"^(?:#+\s*|[:：]\s*|<[^>]+>\s*)+", "", ms[-1].strip()).replace(",", "") if ms else ""
    passed = val == answer.strip()
    return (2.0 if passed else 0.0) + fmt, passed


def run_job() -> None:
    t_all = time.perf_counter()
    LOG_PATH.write_text("", encoding="utf-8")
    if HISTORY_PATH.exists():
        HISTORY_PATH.unlink()
    log("=== Aether-Qwen3.5-9B R1-Zero GRPO Job Start ===")

    import torch
    import torch.nn.functional as F

    assert torch.cuda.is_available(), "CUDA GPU が検出されません"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    log(f"GPU: {gpu_name} ({vram_gb:.1f} GiB) | bf16={torch.cuda.is_bf16_supported()}")

    # 1. 最新 transformers / peft / bitsandbytes 導入
    log("[Setup] Installing transformers>=5.27 peft bitsandbytes accelerate huggingface-hub safetensors...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-U",
            "transformers>=5.27.0",
            "peft>=0.15.0",
            "bitsandbytes>=0.45.0",
            "accelerate>=1.0.0",
            "huggingface-hub",
            "safetensors",
        ],
        check=True,
    )
    import bitsandbytes as bnb
    import peft
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    log(f"[Setup] Ready: transformers={transformers.__version__} peft={peft.__version__} bnb={bnb.__version__}")

    MODEL_NAME = "Qwen/Qwen3.5-9B"
    CUSTOM_TAG = "Aether-Qwen3.5-9B-v1"
    LORA_RANK = 32
    GRPO_STEPS = 36
    NUM_GEN = 4
    GRPO_LR = 2e-5
    KL_BETA = 0.02
    TEMP = 0.95

    # 2. Held-out 24問 + GRPO 難問プール構築
    rng_ev = random.Random(2026)
    items = ["非常口の暗証番号", "サーバー室の鍵番号", "冷凍庫の設定温度", "予備電源コード"]
    eval_rows: list[dict] = [
        {"id": k, "task_type": "code", "prompt": q, "answer": t} for k, q, t in HELD_OUT_CODE
    ]
    for i in range(4):
        a, b, c = rng_ev.randint(23, 97), rng_ev.randint(7, 19), rng_ev.randint(15, 89)
        eval_rows.append(
            {
                "id": f"eval_math_{i}",
                "task_type": "exact",
                "prompt": f"1箱 {a} 個入りの部品箱が {b} 箱あり、検品で {c} 個取り出しました。残りは何個ですか？最後に `#### <数字>` で答えてください。",
                "answer": str(a * b - c),
            }
        )
        it = items[i % len(items)]
        v1, v2, v3 = rng_ev.randint(1000, 9999), rng_ev.randint(1000, 9999), rng_ev.randint(1000, 9999)
        while len({v1, v2, v3}) < 3:
            v2, v3 = rng_ev.randint(1000, 9999), rng_ev.randint(1000, 9999)
        lines = [
            f"[1] 4月1日: {it}は {v1} に設定。",
            f"[2] 4月9日: 点検番号 {rng_ev.randint(100,999)} を実施。",
            f"[3] 4月14日: 一時対応で {it}を {v2} へ変更。",
            f"[4] 4月22日: 本番更新により {it}を {v3} へ再設定。",
        ]
        rng_ev.shuffle(lines)
        eval_rows.append(
            {
                "id": f"eval_photon_{i}",
                "task_type": "exact",
                "prompt": f"次の記録だけを読み、最新の「{it}」を答えてください。最後に `#### <数字>` のみ明記すること。\n\n" + "\n".join(lines),
                "answer": str(v3),
            }
        )

    rng_tr = random.Random(42)
    grpo_rows: list[dict] = []
    for _ in range(3):
        for k, q, t in GRPO_CODE_POOL:
            grpo_rows.append({"id": k, "task_type": "code", "prompt": q, "answer": t})
    rng_tr.shuffle(grpo_rows)
    log(f"[Data] Heldout_eval={len(eval_rows)} (code=16, exact=8) | GRPO_pool={len(grpo_rows)} (100% hard code)")

    # 3. Qwen3.5-9B を 4-bit NF4 でロード + 全32テキスト層へ LoRA 装着
    log(f"[Model] Loading {MODEL_NAME} in 4-bit NF4 (BF16 compute) ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # 全32テキスト層の Full-Attn (q/k/v/o), Linear-Attn (out_proj), MLP (gate/up/down) に LoRA 装着
    # （vision と mtp を除外し、llama.cpp b13649 convert_lora_to_gguf.py と完全互換）
    target_regex = (
        r".*language_model\.layers\.\d+\."
        r"(self_attn\.(q|k|v|o)_proj|linear_attn\.out_proj|mlp\.(gate|up|down)_proj)$"
    )
    lora_cfg = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_RANK,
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
    total_p = sum(p.numel() for p in model.parameters())
    log(
        f"[Model] Loaded! trainable={trainable/1e6:.2f}M / {total_p/1e6:.1f}M "
        f"| vram_alloc={torch.cuda.memory_allocated()/(1024**3):.2f} GiB"
    )

    def render_chat(messages: list[dict[str, str]]) -> str:
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def compute_completion_logprobs(full_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
        logits = model(input_ids=full_ids, use_cache=False).logits
        shift_logits = logits[0, prompt_len - 1 : -1, :]
        shift_labels = full_ids[0, prompt_len:]
        return -F.cross_entropy(shift_logits.float(), shift_labels, reduction="none")

    @torch.no_grad()
    def eval_heldout(label: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        model.eval()
        model.config.use_cache = True
        code_ok = 0
        exact_ok = 0
        tot_tok = 0
        failed: list[str] = []
        for row in eval_rows:
            ptxt = render_chat(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": row["prompt"]}]
            )
            inp = tokenizer([ptxt], return_tensors="pt").to("cuda")
            out = model.generate(
                **inp,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            gen_ids = out[0][inp["input_ids"].shape[1] :]
            tot_tok += int(gen_ids.numel())
            rep = tokenizer.decode(gen_ids, skip_special_tokens=True)
            _, ok = score_completion(rep, row["task_type"], row["answer"], partial_code=False)
            if ok:
                if row["task_type"] == "code":
                    code_ok += 1
                else:
                    exact_ok += 1
            else:
                failed.append(row["id"])
        dt = time.perf_counter() - t0
        tok_s = tot_tok / max(dt, 1e-6)
        log(
            f"[{label}] Held-out: {code_ok+exact_ok}/{len(eval_rows)} "
            f"(code={code_ok}/16, exact={exact_ok}/8) | {dt:.1f}s ({tok_s:.1f} tok/s) | failed={failed}"
        )
        model.config.use_cache = False
        return {
            "total": code_ok + exact_ok,
            "code": code_ok,
            "exact": exact_ok,
            "n": len(eval_rows),
            "code_n": 16,
            "exact_n": 8,
            "elapsed_s": round(dt, 1),
            "tok_s": round(tok_s, 1),
            "failed": failed,
        }

    # Stage 0: Base Held-out
    res_base = eval_heldout("STAGE0_BASE")

    # Stage 1: R1-Zero Pure Coding GRPO
    t_grpo = time.perf_counter()
    log(f"[Stage 1] R1-Zero Pure Coding GRPO start: {GRPO_STEPS} steps x {NUM_GEN} gens (lr={GRPO_LR}, beta={KL_BETA})")
    optimizer = bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=GRPO_LR, weight_decay=0.0)
    rewards_hist: list[float] = []
    pass_hist: list[float] = []
    active_updates = 0

    eos_ids = model.generation_config.eos_token_id
    eos_list = [eos_ids] if isinstance(eos_ids, int) else (list(eos_ids) if isinstance(eos_ids, (list, tuple)) else [tokenizer.eos_token_id])
    eos_tensor = torch.tensor(eos_list, device="cuda", dtype=torch.long)

    for step in range(1, GRPO_STEPS + 1):
        row = grpo_rows[(step - 1) % len(grpo_rows)]
        ptxt = render_chat([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": row["prompt"]}])
        inp = tokenizer([ptxt], return_tensors="pt").to("cuda")
        prompt_len = int(inp["input_ids"].shape[1])

        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            gen_out = model.generate(
                input_ids=inp["input_ids"].repeat(NUM_GEN, 1),
                attention_mask=inp["attention_mask"].repeat(NUM_GEN, 1),
                max_new_tokens=512,
                do_sample=True,
                temperature=TEMP,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        completions_ids: list[torch.Tensor] = []
        rewards: list[float] = []
        passes: list[bool] = []
        for g in range(NUM_GEN):
            comp = gen_out[g][prompt_len:]
            eos_pos = torch.isin(comp, eos_tensor).nonzero(as_tuple=False)
            if eos_pos.numel() > 0:
                comp = comp[: int(eos_pos[0].item()) + 1]
            if comp.numel() == 0:
                comp = gen_out[g][prompt_len : prompt_len + 1]
            txt = tokenizer.decode(comp, skip_special_tokens=True)
            r, ok = score_completion(txt, row["task_type"], row["answer"], partial_code=True)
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
                        ref_lps.append(compute_completion_logprobs(full_ids, prompt_len).detach())

            model.train()
            model.config.use_cache = False
            optimizer.zero_grad(set_to_none=True)
            for full_ids, adv, ref_lp in zip(completions_ids, advs, ref_lps):
                cur_lp = compute_completion_logprobs(full_ids, prompt_len)
                ratio = torch.exp(cur_lp - cur_lp.detach())
                kl = torch.exp(torch.clamp(ref_lp - cur_lp, -10.0, 10.0)) - (ref_lp - cur_lp) - 1.0
                loss = (-(ratio * adv) + KL_BETA * kl).mean() / NUM_GEN
                loss.backward()
                kl_val += float(kl.mean().detach().cpu()) / NUM_GEN

            prog = (step - 1) / max(1, GRPO_STEPS - 1)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = GRPO_LR * scale
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            active_updates += 1
            updated = True

        vram_peak = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        hrec = {
            "step": step,
            "id": row["id"],
            "mean_reward": round(mean_r, 3),
            "pass_rate": round(pass_rate, 3),
            "updated": updated,
            "kl": round(kl_val, 4),
            "vram_gb": vram_peak,
        }
        with HISTORY_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(hrec, ensure_ascii=False) + "\n")

        if step == 1 or step % 4 == 0 or step == GRPO_STEPS:
            avg10_r = sum(rewards_hist[-10:]) / len(rewards_hist[-10:])
            avg10_p = sum(pass_hist[-10:]) / len(pass_hist[-10:])
            log(
                f"  [GRPO {step:02d}/{GRPO_STEPS}] task={row['id']} r={mean_r:.2f} (avg10={avg10_r:.2f}) "
                f"pass={pass_rate:.0%} (avg10={avg10_p:.0%}) upd={active_updates} kl={kl_val:.4f} vram={vram_peak:.2f}G"
            )
        if step % 8 == 0:
            torch.cuda.empty_cache()

    grpo_dt = time.perf_counter() - t_grpo
    del optimizer
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 2: Final Held-out Eval
    res_grpo = eval_heldout("STAGE2_GRPO")

    # Stage 3: Save LoRA + Report + Zip
    export_dir = Path(f"/content/outputs/{CUSTOM_TAG}")
    export_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "custom_model": CUSTOM_TAG,
        "seed_model": MODEL_NAME,
        "gpu": gpu_name,
        "vram_total_gb": round(vram_gb, 1),
        "lora_rank": LORA_RANK,
        "trainable_params_m": round(trainable / 1e6, 2),
        "grpo_steps": GRPO_STEPS,
        "active_updates": active_updates,
        "grpo_elapsed_s": round(grpo_dt, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "stage0_base": res_base,
        "stage2_grpo": res_grpo,
        "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
    }
    (export_dir / "evolve_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if HISTORY_PATH.is_file():
        (export_dir / "grpo_history.jsonl").write_text(HISTORY_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    model.save_pretrained(str(export_dir / "lora_adapter"))
    tokenizer.save_pretrained(str(export_dir / "lora_adapter"))

    zip_path = Path("/content/aether_qwen35_9b_lora_report.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(export_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(export_dir).as_posix())
    log(f"[Export] Zip ready: {zip_path} ({zip_path.stat().st_size / (1024*1024):.1f} MiB)")
    log(f"ALL DONE ({report['elapsed_min']:.2f} min)")


if __name__ == "__main__":
    try:
        run_job()
    except SystemExit:
        raise
    except Exception:
        log("JOB FAILED:\n" + traceback.format_exc())
        sys.exit(1)
