"""Aether-8B-v1 自己進化トレーナー（RTX 4070 12GB / Colab 両対応: 4-bit QLoRA SFT + 検証可能報酬 GRPO）.

特徴:
1. 層の間引きなし（Qwen3-8B 全36層を維持し、1.7B 実験で判明した剪定劣化を回避）
2. 27B Frontier エンジンで生成した検証済みトレース（verified_traces.jsonl）で自己蒸留 SFT（assistant トークン限定損失）
3. 自作 PyTorch GRPO (RLVR) エンジン:
   - Python サンドボックス実行テスト・厳密算術・PHOTON 根拠追跡の検証可能報酬
   - PEFT `disable_adapter()` によるゼロ追加 VRAM の参照モデル KL 正則化
   - マイクロバッチ勾配蓄積により RTX 4070 (12GB) で 8B モデルを安定学習
4. Stage 0 (Base) → Stage 1 (SFT) → Stage 2 (GRPO) を同一の Held-out 28問で厳密比較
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
from typing import Any

import torch
import torch.nn.functional as F

PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
ANS_RE = re.compile(r"####\s*([^\n]+)")

SYSTEM_PROMPT = (
    "あなたは世界最高水準の万能エンジニア兼推論AI（Aether Frontier AI）です。"
    "手順と境界条件を簡潔に整理した上で、コード問題では必ず ```python ... ``` ブロックに完全な関数を書き、"
    "数値や根拠行の質問では最後に `#### <答え>` を1行で明記してください。"
)

# Held-out 評価専用（訓練・蒸留データに一切含まれない 12 問 + 合成算術8 + PHOTON根拠8 = 計28問）
CODE_EVAL_SEEDS: list[tuple[str, str, str]] = [
    (
        "unique_sorted",
        "整数リスト nums の重複を除いた昇順リストを返す関数 `unique_sorted(nums)` を実装してください。",
        "assert unique_sorted([3,1,2,3])==[1,2,3]\nassert unique_sorted([])==[]\nassert unique_sorted([-2,-2,0])==[-2,0]",
    ),
    (
        "valid_brackets",
        "文字列 s の括弧 (), [], {} が正しく対応しているか bool で返す関数 `is_valid_brackets(s)` を実装してください。",
        "assert is_valid_brackets('([{}])') is True\nassert is_valid_brackets('(]') is False\nassert is_valid_brackets('(((') is False",
    ),
    (
        "max_subarray",
        "整数リスト nums の連続部分配列の最大和を O(N) で返す関数 `max_subarray_sum(nums)` を実装してください。",
        "assert max_subarray_sum([-2,1,-3,4,-1,2,1,-5,4])==6\nassert max_subarray_sum([-5,-2,-8])==-2",
    ),
    (
        "merge_intervals",
        "閉区間リスト intervals (タプル (start, end)) を重なり・隣接を含めマージし昇順タプルリストで返す関数 `merge_intervals(intervals)` を実装してください。",
        "assert merge_intervals([(1,3),(2,6),(8,10)])==[(1,6),(8,10)]\nassert merge_intervals([(4,5),(1,4)])==[(1,5)]\nassert merge_intervals([])==[]",
    ),
    (
        "lis_len",
        "整数リスト nums の狭義最長増加部分列の長さを O(N log N) で返す関数 `lis_len(nums)` を実装してください。",
        "assert lis_len([])==0\nassert lis_len([10,9,2,5,3,7,101,18])==4\nassert lis_len([7,7,7])==1",
    ),
    (
        "rle_encode",
        "文字列 s をランレングス圧縮し 'aaabbc'->'a3b2c1' を返す関数 `rle_encode(s)` を実装してください（空文字は空文字）。",
        "assert rle_encode('')==''\nassert rle_encode('aaabbc')=='a3b2c1'\nassert rle_encode('abcd')=='a1b1c1d1'",
    ),
    (
        "fib_mod",
        "非負整数 n に対し F(n) mod (10**9+7) (F(0)=0,F(1)=1) を O(log n) で返す関数 `fib_mod(n)` を実装してください。",
        "assert fib_mod(0)==0\nassert fib_mod(10)==55\nassert fib_mod(10**12)==730695249",
    ),
    (
        "is_prime",
        "正の整数 n が素数か O(sqrt(n)) で判定する関数 `is_prime(n)` を実装してください。",
        "assert is_prime(1) is False\nassert is_prime(2) is True\nassert is_prime(97) is True\nassert is_prime(100) is False",
    ),
    (
        "count_inversions",
        "整数リスト nums の転倒数（i < j かつ nums[i] > nums[j] となる組の個数）を O(N log N) で返す関数 `count_inversions(nums)` を実装してください。",
        "assert count_inversions([])==0\nassert count_inversions([1,2,3])==0\nassert count_inversions([2,4,1,3,5])==3\nassert count_inversions([5,4,3,2,1])==10\nassert count_inversions(list(range(200,0,-1)))==19900",
    ),
    (
        "coin_change_min",
        "正整数リスト coins と目標金額 amount (>=0) に対し、amount を作る最小コイン枚数を返す関数 `min_coins(coins, amount)` を実装してください。作れない場合は -1 を返します。",
        "assert min_coins([1,2,5], 11)==3\nassert min_coins([2], 3)==-1\nassert min_coins([1,3,4], 6)==2\nassert min_coins([5], 0)==0",
    ),
    (
        "dijkstra_path",
        "頂点 0..n-1 と非負重み有向辺 edges (u, v, w) が与えられたとき、始点 src から全頂点への最短距離リスト（到達不能は -1）を返す関数 `shortest_paths(n, edges, src)` を実装してください。",
        "assert shortest_paths(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0)==[0,3,1,4]\nassert shortest_paths(3, [(0,1,2)], 0)==[0,2,-1]\nassert shortest_paths(1, [], 0)==[0]",
    ),
    (
        "word_break_check",
        "文字列 s を辞書リスト word_dict の単語（何度使ってもよい）の連結で分割できるか bool で返す関数 `can_word_break(s, word_dict)` を実装してください。",
        "assert can_word_break('leetcode', ['leet','code']) is True\nassert can_word_break('applepenapple', ['apple','pen']) is True\nassert can_word_break('catsandog', ['cats','dog','sand','and','cat']) is False\nassert can_word_break('a'*40+'b', ['a','aa','aaa','aaaa']) is False",
    ),
    (
        "palindrome_min_cut",
        "文字列 s をすべて回文の部分文字列に分割するとき、必要な最小の分割回数（カット数）を O(N^2) で返す関数 `min_palindrome_cuts(s: str) -> int` を実装してください。",
        "assert min_palindrome_cuts('')==0\nassert min_palindrome_cuts('a')==0\nassert min_palindrome_cuts('aab')==1\nassert min_palindrome_cuts('abacdc')==1\nassert min_palindrome_cuts('abccbc')==2",
    ),
    (
        "largest_rect_hist",
        "非負整数リスト heights で表されるヒストグラム内の最大長方形面積を O(N) で返す関数 `largest_rectangle_area(heights: list[int]) -> int` を実装してください。",
        "assert largest_rectangle_area([])==0\nassert largest_rectangle_area([2,1,5,6,2,3])==10\nassert largest_rectangle_area([2,4])==4\nassert largest_rectangle_area([6,2,5,4,5,1,6])==12",
    ),
    (
        "min_edit_ops_k",
        "文字列 a, b に対して、標準の編集距離（挿入・削除・置換すべてコスト1）ではなく、隣接2文字のスワップ（コスト1）も含む最適文字列整列距離（OSA / restricted Damerau-Levenshtein）を返す関数 `osa_distance(a: str, b: str) -> int` を実装してください。",
        "assert osa_distance('', '')==0\nassert osa_distance('ca', 'abc')==3\nassert osa_distance('ab', 'ba')==1\nassert osa_distance('kitten', 'sitting')==3\nassert osa_distance('abcdef', 'abcfed')==2",
    ),
    (
        "strongly_connected_count",
        "0..n-1 の有向グラフ edges (u, v) に対して、強連結成分（SCC）の個数を O(V+E)（Tarjan または Kosaraju）で返す関数 `count_scc(n: int, edges: list[tuple[int, int]]) -> int` を実装してください。",
        "assert count_scc(0, [])==0\nassert count_scc(5, [(0,1),(1,2),(2,0),(1,3),(3,4)])==3\nassert count_scc(4, [(0,1),(1,2),(2,3),(3,0)])==1\nassert count_scc(4, [(0,1),(2,3)])==4",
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
]

# 追加の難問 GRPO 訓練用コードシード（Held-out とは完全分離）
EXTRA_GRPO_CODE_SEEDS: list[tuple[str, str, str]] = [
    (
        "kmp_find_all",
        "文字列 text の中で pattern が出現するすべての開始インデックス（重なりを含む）を昇順リストで返す関数 `find_all_occurrences(text, pattern)` を O(N+M) で実装してください（pattern が空なら空リスト）。",
        "assert find_all_occurrences('ababa', 'aba')==[0,2]\nassert find_all_occurrences('aaaaa', 'aa')==[0,1,2,3]\nassert find_all_occurrences('abc', 'd')==[]\nassert find_all_occurrences('abc', '')==[]",
    ),
    (
        "matrix_pow_paths",
        "0..n-1 の有向グラフの隣接行列 adj (0/1) が与えられたとき、頂点 0 から頂点 n-1 へちょうど k ステップで到達する経路数を mod (10**9+7) で返す関数 `count_k_paths(adj, k)` を実装してください。",
        "assert count_k_paths([[0,1,1],[0,0,1],[0,0,0]], 2)==1\nassert count_k_paths([[1,1],[1,0]], 10)==55\nassert count_k_paths([[0,1],[1,0]], 5)==1",
    ),
    (
        "median_two_sorted",
        "昇順ソート済みの2つの整数配列 a, b の中央値を float で返す関数 `median_two_sorted(a, b)` を O(log(min(m,n))) で実装してください。",
        "assert median_two_sorted([1,3], [2])==2.0\nassert median_two_sorted([1,2], [3,4])==2.5\nassert median_two_sorted([], [5])==5.0\nassert median_two_sorted([1,2,3], [4,5,6,7])==4.0",
    ),
    (
        "top_k_frequent",
        "整数リスト nums の出現頻度が高い上位 k 個の要素を返す関数 `top_k_frequent(nums, k)` を実装してください（同頻度は値が小さい方を優先）。",
        "assert top_k_frequent([1,1,1,2,2,3], 2)==[1,2]\nassert top_k_frequent([4,4,2,2,1], 2)==[2,4]\nassert top_k_frequent([5], 1)==[5]",
    ),
    (
        "sliding_window_max",
        "整数リスト nums とウィンドウ幅 k に対し、各連続部分配列の最大値リストを O(N) で返す関数 `sliding_max(nums, k)` を実装してください。",
        "assert sliding_max([1,3,-1,-3,5,3,6,7], 3)==[3,3,5,5,6,7]\nassert sliding_max([1], 1)==[1]\nassert sliding_max([9,8,7,6], 2)==[9,8,7]",
    ),
    (
        "eval_rpn",
        "逆ポーランド記法トークン列 tokens (`+`, `-`, `*`, `/` はゼロ方向切り捨て) を評価して int を返す関数 `eval_rpn(tokens)` を実装してください。",
        "assert eval_rpn(['2','1','+','3','*'])==9\nassert eval_rpn(['4','13','5','/','+'])==6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+'])==22",
    ),
]


def exec_python_test(code: str, test_code: str, timeout_s: float = 4.0, partial: bool = False) -> float:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sol.py"
        if not partial:
            p.write_text(f"{code}\n\n{test_code}\n", encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(p)],
                    cwd=td,
                    capture_output=True,
                    timeout=timeout_s,
                )
                if proc.returncode == 0:
                    return 2.0
                try:
                    compile(code, "<sol>", "exec")
                    return 0.3
                except SyntaxError:
                    return 0.0
            except subprocess.TimeoutExpired:
                return 0.0

        # Partial per-assert scoring for GRPO reward variance on hard coding problems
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
                [sys.executable, "-I", str(p)],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_s,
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
    """検証可能報酬 (correctness + format) と正解フラグを返す."""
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
    corr = 2.0 if passed else 0.0
    return corr + fmt, passed


def load_clean_sft_records(traces_path: Path) -> tuple[list[dict], int]:
    """27B 検証済みトレースを読み込み、未閉じ/冗長な <think> リトライ残骸をクリーン化する."""
    records: list[dict] = []
    sanitized = 0
    if not traces_path.is_file():
        return records, sanitized
    for raw_line in traces_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        rec = json.loads(raw_line)
        msgs = list(rec.get("messages", []))
        if rec.get("task_type") == "code" and rec.get("test_code") and msgs and msgs[-1]["role"] == "assistant":
            content = msgs[-1]["content"]
            if "<think>" in content or len(content) > 2500:
                blks = PY_RE.findall(content)
                passing_code = None
                for blk in reversed(blks):
                    if exec_python_test(blk, rec["test_code"]) >= 2.0:
                        passing_code = blk.strip()
                        break
                if passing_code is None:
                    continue
                msgs[-1] = {"role": "assistant", "content": f"```python\n{passing_code}\n```"}
                rec["messages"] = msgs
                sanitized += 1
        records.append(rec)
    return records, sanitized


def build_eval_and_grpo_datasets(sft_records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Held-out 28問（完全分離）と GRPO 訓練データセットを構築する."""
    items = [
        "非常口の暗証番号",
        "サーバー室の鍵番号",
        "冷凍庫の設定温度",
        "予備電源コード",
        "屋上ゲート番号",
        "倉庫Bの解錠番号",
    ]
    rng_eval = random.Random(2026)
    eval_rows: list[dict] = []
    for name, q, test in CODE_EVAL_SEEDS:
        eval_rows.append({"id": name, "task_type": "code", "prompt": q, "answer": test})
    for i in range(8):
        a, b, c = rng_eval.randint(14, 96), rng_eval.randint(4, 18), rng_eval.randint(11, 79)
        eval_rows.append(
            {
                "id": f"eval_math_{i}",
                "task_type": "exact",
                "prompt": f"1箱 {a} 個入りの部品箱が {b} 箱あり、検品で {c} 個取り出しました。残りは何個ですか？最後に `#### <数字>` で答えてください。",
                "answer": str(a * b - c),
            }
        )
        it = items[i % len(items)]
        v1, v2 = rng_eval.randint(1000, 9999), rng_eval.randint(1000, 9999)
        while v2 == v1:
            v2 = rng_eval.randint(1000, 9999)
        lines = [
            f"[1] 4月1日: {it}は {v1} に設定されていた。",
            f"[2] 4月8日: 通路照明をLEDに交換した（作業番号 {rng_eval.randint(100, 999)}）。",
            f"[3] 4月18日: セキュリティ更新により {it}を {v2} へ変更した。",
            f"[4] 4月25日: 定期清掃を実施し異常なしを確認した。",
        ]
        rng_eval.shuffle(lines)
        eval_rows.append(
            {
                "id": f"eval_photon_{i}",
                "task_type": "exact",
                "prompt": f"次の記録だけを読み、最新の「{it}」を答えてください。最後に `#### <数字>` のみ明記すること。\n\n"
                + "\n".join(lines),
                "answer": str(v2),
            }
        )

    rng_tr = random.Random(42)
    grpo_rows: list[dict] = []
    for rec in sft_records:
        if rec.get("task_type") == "code" and rec.get("test_code"):
            u_msg = next((m["content"] for m in rec["messages"] if m["role"] == "user"), "")
            if u_msg:
                for _ in range(3):
                    grpo_rows.append({"id": rec.get("id", "sft_code"), "task_type": "code", "prompt": u_msg, "answer": rec["test_code"]})
    for name, q, test in EXTRA_GRPO_CODE_SEEDS:
        for _ in range(4):
            grpo_rows.append({"id": name, "task_type": "code", "prompt": q, "answer": test})
    for i in range(40):
        # 少し複雑な多段算術（乗算・減算・剰余）と多段更新 PHOTON ログ
        a, b, c, d = rng_tr.randint(17, 89), rng_tr.randint(5, 19), rng_tr.randint(12, 95), rng_tr.randint(3, 12)
        ans = (a * b - c) + d * 7
        grpo_rows.append(
            {
                "id": f"tr_math_{i}",
                "task_type": "exact",
                "prompt": f"1箱 {a} 個入りの部品箱が {b} 箱あり、検品で {c} 個取り出したあと、予備の7個入りパックを {d} パック追加しました。合計は何個ですか？最後に `#### <数字>` で答えてください。",
                "answer": str(ans),
            }
        )
        it = rng_tr.choice(items)
        v1, v2, v3 = rng_tr.randint(1000, 9999), rng_tr.randint(1000, 9999), rng_tr.randint(1000, 9999)
        while len({v1, v2, v3}) < 3:
            v2, v3 = rng_tr.randint(1000, 9999), rng_tr.randint(1000, 9999)
        lines = [
            f"[1] 5月1日: {it}は {v1} で運用開始。",
            f"[2] 5月7日: 換気フィルター清掃（伝票 {rng_tr.randint(100, 999)}）。",
            f"[3] 5月12日: 監査対応で {it}を {v2} へ一時変更。",
            f"[4] 5月19日: 本番切替により {it}を {v3} へ再設定。",
            f"[5] 5月24日: 定期巡回を実施した（担当 {rng_tr.randint(10, 99)}）。",
        ]
        rng_tr.shuffle(lines)
        grpo_rows.append(
            {
                "id": f"tr_photon_{i}",
                "task_type": "exact",
                "prompt": f"次の記録だけを読み、最新の「{it}」を答えてください。最後に `#### <数字>` のみ明記すること。\n\n"
                + "\n".join(lines),
                "answer": str(v3),
            }
        )
    rng_tr.shuffle(grpo_rows)
    return eval_rows, grpo_rows


def render_chat(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def compute_completion_logprobs(
    model: Any,
    full_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """full_ids: (1, T) に対して、prompt_len..T-1 の各トークンの対数確率 (T - prompt_len,) を省VRAMで返す."""
    logits = model(input_ids=full_ids, use_cache=False).logits  # (1, T, V)
    shift_logits = logits[0, prompt_len - 1 : -1, :]  # (L, V)
    shift_labels = full_ids[0, prompt_len:]  # (L,)
    # Fused cross_entropy avoids allocating a separate (L, V) log_softmax float32 tensor
    return -F.cross_entropy(shift_logits.float(), shift_labels, reduction="none")


def load_4bit_lora_model(model_name: str, lora_rank: int) -> tuple[Any, Any]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    load_kwargs: dict[str, Any] = {
        "device_map": {"": 0},
        "dtype": torch.bfloat16,
        "trust_remote_code": True,
        "use_kernels": False,
    }
    # すでに 4-bit 量子化済みのモデル（*-bnb-4bit）は既存 config の量子化設定を優先
    if "bnb-4bit" not in model_name.lower():
        load_kwargs["quantization_config"] = bnb_cfg

    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

    if hasattr(model, "set_use_kernels"):
        model.set_use_kernels(False)

    # IMPORTANT: prepare_model_for_kbit_training() は embed_tokens / lm_head を FP32 化して
    # +2.5 GiB の VRAM 浪費と RTX 4070 (12GB) での WDDM PCIe スワップを引き起こすため、
    # BF16 を維持したまま直接 freeze + gradient checkpointing + input_require_grads を行う。
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.config.use_cache = False
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.max_length = None
    return model, tokenizer


@torch.no_grad()
def evaluate_heldout(
    model: Any,
    tokenizer: Any,
    eval_rows: list[dict],
    stage_label: str,
    max_new_tokens: int = 448,
    log_fn=print,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model.eval()
    model.config.use_cache = True
    code_ok = 0
    exact_ok = 0
    total_gen_tokens = 0
    failed_ids: list[str] = []

    for row in eval_rows:
        prompt_txt = render_chat(
            tokenizer,
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": row["prompt"]}],
            add_generation_prompt=True,
        )
        inp = tokenizer([prompt_txt], return_tensors="pt").to("cuda")
        out = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        gen_ids = out[0][inp["input_ids"].shape[1] :]
        total_gen_tokens += int(gen_ids.numel())
        rep = tokenizer.decode(gen_ids, skip_special_tokens=True)
        _, passed = score_completion(rep, row["task_type"], row["answer"])
        if passed:
            if row["task_type"] == "code":
                code_ok += 1
            else:
                exact_ok += 1
        else:
            failed_ids.append(row["id"])

    dt = time.perf_counter() - t0
    tok_s = total_gen_tokens / max(dt, 1e-6)
    total_ok = code_ok + exact_ok
    code_total = sum(1 for r in eval_rows if r["task_type"] == "code")
    exact_total = len(eval_rows) - code_total
    log_fn(
        f"[{stage_label}] Held-out: {total_ok}/{len(eval_rows)} "
        f"(code={code_ok}/{code_total}, exact={exact_ok}/{exact_total}) | {dt:.1f}s ({tok_s:.1f} tok/s) | failed={failed_ids}"
    )
    model.config.use_cache = False
    return {
        "total": total_ok,
        "code": code_ok,
        "exact": exact_ok,
        "n": len(eval_rows),
        "code_n": code_total,
        "exact_n": exact_total,
        "elapsed_s": round(dt, 1),
        "tok_s": round(tok_s, 1),
        "failed": failed_ids,
    }


def run_sft_stage(
    model: Any,
    tokenizer: Any,
    sft_records: list[dict],
    epochs: int = 4,
    lr: float = 1.5e-4,
    grad_accum: int = 4,
    max_seq_len: int = 1536,
    log_fn=print,
) -> dict[str, Any]:
    """Assistant トークンのみに損失をかけるクリーンな自己蒸留 SFT."""
    import bitsandbytes as bnb

    t0 = time.perf_counter()
    samples: list[tuple[torch.Tensor, torch.Tensor]] = []
    for rec in sft_records:
        msgs = rec["messages"]
        if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
            continue
        prompt_str = render_chat(tokenizer, msgs[:-1], add_generation_prompt=True)
        full_str = render_chat(tokenizer, msgs, add_generation_prompt=False)
        prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"][:max_seq_len]
        if len(full_ids) <= len(prompt_ids) + 2:
            continue
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
        labels = labels[: len(full_ids)]
        samples.append(
            (
                torch.tensor([full_ids], dtype=torch.long),
                torch.tensor([labels], dtype=torch.long),
            )
        )

    log_fn(f"[Stage 1] Self-Distill SFT start: {len(samples)} samples x {epochs} epochs (grad_accum={grad_accum})")
    model.train()
    model.config.use_cache = False
    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    total_opt_steps = max(1, math.ceil(len(samples) * epochs / grad_accum))
    rng = random.Random(42)
    opt_step = 0
    losses: list[float] = []

    optimizer.zero_grad(set_to_none=True)
    micro = 0
    for ep in range(1, epochs + 1):
        order = list(range(len(samples)))
        rng.shuffle(order)
        ep_losses = []
        for idx in order:
            input_ids, labels = samples[idx]
            input_ids = input_ids.to("cuda", non_blocking=True)
            labels = labels.to("cuda", non_blocking=True)
            out = model(input_ids=input_ids, labels=labels, use_cache=False)
            loss = out.loss / grad_accum
            loss.backward()
            val = float(out.loss.detach().cpu())
            ep_losses.append(val)
            losses.append(val)
            micro += 1
            if micro % grad_accum == 0 or (ep == epochs and idx == order[-1]):
                opt_step += 1
                # Cosine schedule with 10% warmup
                warmup = max(1, int(total_opt_steps * 0.1))
                if opt_step <= warmup:
                    scale = opt_step / warmup
                else:
                    prog = (opt_step - warmup) / max(1, total_opt_steps - warmup)
                    scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * scale
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        log_fn(f"  [SFT Epoch {ep}/{epochs}] mean_loss={sum(ep_losses)/max(1,len(ep_losses)):.4f}")

    dt = time.perf_counter() - t0
    del optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "samples": len(samples),
        "epochs": epochs,
        "opt_steps": opt_step,
        "initial_loss": round(losses[0], 4) if losses else 0.0,
        "final_loss": round(sum(losses[-8:]) / max(1, len(losses[-8:])), 4) if losses else 0.0,
        "elapsed_s": round(dt, 1),
    }


def run_grpo_stage(
    model: Any,
    tokenizer: Any,
    grpo_rows: list[dict],
    steps: int = 40,
    num_generations: int = 4,
    lr: float = 8e-6,
    kl_beta: float = 0.04,
    temperature: float = 0.75,
    partial_code_reward: bool = True,
    max_new_tokens: int = 448,
    history_path: Path | None = None,
    log_fn=print,
) -> dict[str, Any]:
    """検証可能報酬による DeepSeek-R1 式 GRPO (RLVR) 強化学習."""
    import bitsandbytes as bnb

    t0 = time.perf_counter()
    log_fn(
        f"[Stage 2] GRPO RLVR start: {steps} steps x {num_generations} gens "
        f"(total {steps * num_generations} rollouts, beta={kl_beta}, lr={lr}, temp={temperature}, partial={partial_code_reward})"
    )
    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.0,
    )

    rewards_hist: list[float] = []
    pass_hist: list[float] = []
    active_updates = 0
    history_records: list[dict] = []

    for step in range(1, steps + 1):
        row = grpo_rows[(step - 1) % len(grpo_rows)]
        prompt_txt = render_chat(
            tokenizer,
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": row["prompt"]}],
            add_generation_prompt=True,
        )
        inp = tokenizer([prompt_txt], return_tensors="pt").to("cuda")
        prompt_len = int(inp["input_ids"].shape[1])

        # 1. バッチ生成で G=4 候補を並列ロールアウト
        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            batched_ids = inp["input_ids"].repeat(num_generations, 1)
            batched_mask = inp["attention_mask"].repeat(num_generations, 1)
            gen_out = model.generate(
                input_ids=batched_ids,
                attention_mask=batched_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        eos_ids = model.generation_config.eos_token_id
        if isinstance(eos_ids, int):
            eos_list = [eos_ids]
        elif isinstance(eos_ids, (list, tuple)):
            eos_list = list(eos_ids)
        else:
            eos_list = [tokenizer.eos_token_id]
        eos_tensor = torch.tensor(eos_list, device=gen_out.device, dtype=gen_out.dtype)

        completions_ids: list[torch.Tensor] = []
        rewards: list[float] = []
        passes: list[bool] = []
        for g in range(num_generations):
            seq = gen_out[g]
            comp = seq[prompt_len:]
            # EOS 以降のパディングを除去
            eos_pos = torch.isin(comp, eos_tensor).nonzero(as_tuple=False)
            if eos_pos.numel() > 0:
                comp = comp[: int(eos_pos[0].item()) + 1]
            if comp.numel() == 0:
                comp = seq[prompt_len : prompt_len + 1]
            text = tokenizer.decode(comp, skip_special_tokens=True)
            r, ok = score_completion(text, row["task_type"], row["answer"], partial_code=partial_code_reward)
            completions_ids.append(torch.cat([inp["input_ids"][0], comp], dim=0).unsqueeze(0))
            rewards.append(r)
            passes.append(ok)

        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
        pass_rate = sum(1 for p in passes if p) / len(passes)
        rewards_hist.append(mean_r)
        pass_hist.append(pass_rate)

        step_loss_val = 0.0
        step_kl_val = 0.0
        updated = False

        # グループ内に報酬差がある場合のみ方策勾配を更新（全問正解/全問不正解は雑音勾配なのでスキップ）
        if std_r > 1e-5:
            advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]
            # 参照モデル（LoRA 無効化＝ベース重み）の対数確率を 0 追加 VRAM で計算
            model.eval()
            model.config.use_cache = False
            ref_lps: list[torch.Tensor] = []
            with torch.no_grad():
                with model.disable_adapter():
                    for full_ids in completions_ids:
                        ref_lps.append(compute_completion_logprobs(model, full_ids, prompt_len).detach())

            model.train()
            model.config.use_cache = False
            optimizer.zero_grad(set_to_none=True)

            total_loss_scalar = 0.0
            total_kl_scalar = 0.0
            for full_ids, adv, ref_lp in zip(completions_ids, advs, ref_lps):
                cur_lp = compute_completion_logprobs(model, full_ids, prompt_len)
                old_lp = cur_lp.detach()
                ratio = torch.exp(cur_lp - old_lp)  # 1-epoch on-policy GRPO: ratio=1, grad flows through cur_lp
                # Schulman unbiased KL estimator: exp(ref - cur) - (ref - cur) - 1
                kl = torch.exp(torch.clamp(ref_lp - cur_lp, -10.0, 10.0)) - (ref_lp - cur_lp) - 1.0
                per_tok_loss = -(ratio * adv) + kl_beta * kl
                loss = per_tok_loss.mean() / num_generations
                loss.backward()
                total_loss_scalar += float(loss.detach().cpu())
                total_kl_scalar += float(kl.mean().detach().cpu()) / num_generations

            # Cosine LR
            prog = (step - 1) / max(1, steps - 1)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = lr * scale

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step_loss_val = total_loss_scalar
            step_kl_val = total_kl_scalar
            active_updates += 1
            updated = True

        rec_out = {
            "step": step,
            "id": row["id"],
            "task_type": row["task_type"],
            "mean_reward": round(mean_r, 3),
            "pass_rate": round(pass_rate, 3),
            "updated": updated,
            "loss": round(step_loss_val, 4),
            "kl": round(step_kl_val, 4),
            "vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        }
        history_records.append(rec_out)
        if history_path is not None:
            with history_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")

        if step == 1 or step % 5 == 0 or step == steps:
            recent_r = sum(rewards_hist[-10:]) / len(rewards_hist[-10:])
            recent_p = sum(pass_hist[-10:]) / len(pass_hist[-10:])
            log_fn(
                f"  [GRPO {step:02d}/{steps}] task={row['id']} r={mean_r:.2f} (avg10={recent_r:.2f}) "
                f"pass={pass_rate:.0%} (avg10={recent_p:.0%}) upd={active_updates} kl={step_kl_val:.4f} "
                f"vram={rec_out['vram_gb']:.2f}G"
            )

        if step % 10 == 0:
            torch.cuda.empty_cache()

    dt = time.perf_counter() - t0
    del optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "steps": steps,
        "num_generations": num_generations,
        "total_rollouts": steps * num_generations,
        "active_updates": active_updates,
        "mean_reward_first10": round(sum(rewards_hist[:10]) / max(1, len(rewards_hist[:10])), 3),
        "mean_reward_last10": round(sum(rewards_hist[-10:]) / max(1, len(rewards_hist[-10:])), 3),
        "pass_rate_first10": round(sum(pass_hist[:10]) / max(1, len(pass_hist[:10])), 3),
        "pass_rate_last10": round(sum(pass_hist[-10:]) / max(1, len(pass_hist[-10:])), 3),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "elapsed_s": round(dt, 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aether-8B-v1 4-bit QLoRA SFT + GRPO 自己進化トレーナー")
    parser.add_argument("--model", default="unsloth/Qwen3-8B-bnb-4bit", help="ベースモデル HF ID")
    parser.add_argument("--name", default="Aether-8B-v1", help="独自モデル名")
    parser.add_argument("--traces", default="data/distill/verified_traces.jsonl", help="27B 自己蒸留トレース JSONL")
    parser.add_argument("--out", default="checkpoints/Aether-8B-v1", help="出力ディレクトリ")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--sft-epochs", type=int, default=4)
    parser.add_argument("--sft-lr", type=float, default=1.5e-4)
    parser.add_argument("--grpo-steps", type=int, default=40)
    parser.add_argument("--grpo-lr", type=float, default=8e-6)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--code-only-grpo", action="store_true", help="GRPO を難問コーディングのみに集中させる（R1-Zero Goldilocks 戦略）")
    parser.add_argument("--skip-base-eval", action="store_true", help="Stage 0 ベース評価を省略（既存測定結果と同一ベースの場合）")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "evolve.log"
    log_path.write_text("", encoding="utf-8")
    history_path = out_dir / "grpo_history.jsonl"
    if history_path.exists():
        history_path.unlink()

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    t_all = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU が必要です"
    gpu_name = torch.cuda.get_device_name(0)
    vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    log(f"=== {args.name} Self-Evolve Start ===")
    log(f"GPU: {gpu_name} ({vram_total:.1f} GiB) | base={args.model} | LoRA r={args.lora_rank}")

    sft_records, sanitized = load_clean_sft_records(Path(args.traces))
    eval_rows, grpo_rows = build_eval_and_grpo_datasets(sft_records)
    if args.code_only_grpo:
        grpo_rows = [r for r in grpo_rows if r["task_type"] == "code"]
    log(
        f"[Data] SFT={len(sft_records)} (sanitized={sanitized}) | "
        f"GRPO_pool={len(grpo_rows)} (code_only={args.code_only_grpo}) | Heldout_eval={len(eval_rows)}"
    )

    log(f"[Model] Loading 4-bit QLoRA model {args.model} ...")
    model, tokenizer = load_4bit_lora_model(args.model, lora_rank=args.lora_rank)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    log(
        f"[Model] Loaded! trainable={trainable/1e6:.2f}M / {total_p/1e6:.1f}M "
        f"| vram_alloc={torch.cuda.memory_allocated()/(1024**3):.2f} GiB"
    )

    # Stage 0: Base Held-out Eval
    if args.skip_base_eval:
        res_base = {"skipped": True}
        log("[STAGE0_BASE] Skipped (--skip-base-eval)")
    else:
        res_base = evaluate_heldout(model, tokenizer, eval_rows, "STAGE0_BASE", log_fn=log)

    # Stage 1: Self-Distill SFT
    if args.sft_epochs > 0 and sft_records:
        sft_stats = run_sft_stage(model, tokenizer, sft_records, epochs=args.sft_epochs, lr=args.sft_lr, log_fn=log)
        res_sft = evaluate_heldout(model, tokenizer, eval_rows, "STAGE1_SFT", log_fn=log)
        sft_dir = out_dir / "lora_after_sft"
        model.save_pretrained(str(sft_dir))
        tokenizer.save_pretrained(str(sft_dir))
    else:
        sft_stats = {"skipped": True, "epochs": 0}
        res_sft = res_base
        log("[Stage 1] SFT skipped (R1-Zero Pure GRPO mode)")

    # Stage 2: Verifiable-Reward GRPO
    grpo_stats = run_grpo_stage(
        model,
        tokenizer,
        grpo_rows,
        steps=args.grpo_steps,
        num_generations=args.num_generations,
        lr=args.grpo_lr,
        kl_beta=args.kl_beta,
        temperature=args.temperature,
        partial_code_reward=True,
        history_path=history_path,
        log_fn=log,
    )
    res_grpo = evaluate_heldout(model, tokenizer, eval_rows, "STAGE2_GRPO", log_fn=log)

    # Stage 3: Save final LoRA adapter + report
    adapter_dir = out_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    report = {
        "custom_model": args.name,
        "seed_model": args.model,
        "gpu": gpu_name,
        "lora_rank": args.lora_rank,
        "trainable_params_m": round(trainable / 1e6, 2),
        "stage0_base": res_base,
        "stage1_sft_stats": sft_stats,
        "stage1_sft": res_sft,
        "stage2_grpo_stats": grpo_stats,
        "stage2_grpo": res_grpo,
        "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
    }
    report_path = out_dir / "evolve_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[Export] Saved adapter to {adapter_dir} & report to {report_path}")
    log(f"ALL DONE ({report['elapsed_min']:.2f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
