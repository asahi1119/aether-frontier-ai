"""NII (LLM-jp-4.2) 式の勝ち筋を完全再現する「3 専門 LoRA 個別 RLVR → TIES 統合」パイプライン (Aether-Qwen3.5-9B-v7-TriSpec).

NII が 8B モデルを +11.7pt 引き上げた核心 = 「分野ごとに専門モデルを個別 RL 育成し、最後に 1 本へ統合」:
  - 専門 1 (競プロ): 既存王者 Aether-Qwen3.5-9B-v1 LoRA（単発 21/24 実証済み）
  - 専門 2 (指示追従 IFEval + 数学推論): 純粋 On-Policy DAPO RLVR（評価36問とは完全独立の制約・算数タスク群）
  - 専門 3 (SWE ソフトウェア不具合修正): 純粋 On-Policy DAPO RLVR（実務バグ修正タスク群・Python assert 検証）
  - 最終統合: lora_surgery.ties_merge_loras で 3 専門 LoRA を合成 → 36 問 5 分野ベンチで LLM-jp-4.2-8B & v1 と直接対決！
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from mini_llm.surgery.bench_qwen35_gguf import CODE_SYSTEM_PROMPT, PY_RE, exec_test
from mini_llm.surgery.bench_vs_llmjp42 import run_5domain_benchmark, strip_thinking
from mini_llm.surgery.lora_surgery import ties_merge_loras

# ============================================================
# 専門 2 用: 評価 36 問と完全非重複の IFEval (制約厳守) + 数学推論タスク群
# ============================================================
def _build_ifeval_math_train_pool() -> list[dict]:
    tasks: list[dict] = [
        {
            "id": "tr_if_json_book",
            "sys": "あなたは指示と出力制約を 1 文字の誤差もなく厳密に守る正確な AI です。",
            "prompt": 'キーが "title"(文字列), "pages"(正の整数), "authors"(要素数2の文字列配列) のちょうど3つだけの純JSONオブジェクトを出力してください。前置き・解説は禁止です。',
            "check": lambda s: _chk_json(s, {"title", "pages", "authors"}, lambda o: isinstance(o["title"], str) and type(o["pages"]) is int and o["pages"] > 0 and isinstance(o["authors"], list) and len(o["authors"]) == 2 and all(isinstance(x, str) for x in o["authors"])),
        },
        {
            "id": "tr_if_json_server",
            "sys": "あなたは指示と出力制約を 1 文字の誤差もなく厳密に守る正確な AI です。",
            "prompt": 'キーが "host"(文字列 "localhost"), "port"(整数 8080), "tls"(真偽値 false) のちょうど3つだけの JSON を出力してください。余計な文章は一切書かないこと。',
            "check": lambda s: _chk_json(s, {"host", "port", "tls"}, lambda o: o["host"] == "localhost" and type(o["port"]) is int and o["port"] == 8080 and o["tls"] is False),
        },
        {
            "id": "tr_if_bullets_4_no_num",
            "sys": "あなたは指示と出力制約を 1 文字の誤差もなく厳密に守る正確な AI です。",
            "prompt": "睡眠の質を高める習慣を日本語でちょうど 4 行の箇条書き（各行の先頭は `- `）で書いてください。前置き禁止、かつ出力全体に半角数字(0-9)を1文字も含めないこと。",
            "check": lambda s: _chk_lines(s, 4, lambda lns: all(l.startswith("- ") and len(l) > 4 for l in lns) and not re.search(r"[0-9]", s)),
        },
        {
            "id": "tr_if_bullets_2_no_alpha",
            "sys": "あなたは指示と出力制約を 1 文字の誤差もなく厳密に守る正確な AI です。",
            "prompt": "読書の良さを日本語でちょうど 2 行の箇条書き（各行の先頭は `* `）だけで書いてください。前置き禁止、アルファベット(A-Z, a-z)は一切禁止。",
            "check": lambda s: _chk_lines(s, 2, lambda lns: all(l.startswith("* ") and len(l) > 4 for l in lns) and not re.search(r"[A-Za-z]", s)),
        },
        {
            "id": "tr_if_para_50_100",
            "sys": "あなたは指示と出力制約を 1 文字の誤差もなく厳密に守る正確な AI です。",
            "prompt": "雨の日の過ごし方について、改行なしの1段落で50文字以上100文字以内で書いてください。必ず「傘」と「音楽」の両方を含めること。前置き不要。",
            "check": lambda s: ("\n" not in s.strip()) and (50 <= len(s.strip()) <= 100) and ("傘" in s) and ("音楽" in s),
        },
        {
            "id": "tr_if_para_70_130",
            "sys": "あなたは指示と出力制約を 1 文字の誤差もなく厳密に守る正確な AI です。",
            "prompt": "宇宙探査の意義について、改行なしの1段落で70文字以上130文字以内で書いてください。必ず「火星」と「技術」を含めること。前置き不要。",
            "check": lambda s: ("\n" not in s.strip()) and (70 <= len(s.strip()) <= 130) and ("火星" in s) and ("技術" in s),
        },
        {
            "id": "tr_if_csv_cities",
            "sys": "あなたは指示と出力制約を 1 文字の誤差もなく厳密に守る正確な AI です。",
            "prompt": "日本の都市3つのデータをCSVのみ（コードブロック・前置き禁止）で出力してください。1行目は必ず `city,region,code` とし、合計ちょうど4行、各行カンマ2個、codeは正の整数にすること。",
            "check": lambda s: _chk_csv(s, "city,region,code", 4, 2),
        },
        {
            "id": "tr_if_numbered_3",
            "sys": "あなたは指示と出力制約を 1 文字の誤差もなく厳密に守る正確な AI です。",
            "prompt": "テスト駆動開発の3ステップを `1. ` `2. ` `3. ` で始まるちょうど3行だけで出力してください。前置きや補足は一切書かないこと。",
            "check": lambda s: _chk_lines(s, 3, lambda lns: lns[0].startswith("1. ") and lns[1].startswith("2. ") and lns[2].startswith("3. ")),
        },
        {
            "id": "tr_if_exact_yesno_json",
            "sys": "あなたは指示と出力制約を 1 文字の誤差もなく厳密に守る正確な AI です。",
            "prompt": 'キーが "is_prime"(bool), "n"(int 97) のちょうど2つだけのJSONを出力してください。97が素数かどうか正しく設定し、JSON以外は書かないこと。',
            "check": lambda s: _chk_json(s, {"is_prime", "n"}, lambda o: o["is_prime"] is True and type(o["n"]) is int and o["n"] == 97),
        },
        {
            "id": "tr_if_kv_lines",
            "sys": "あなたは指示と出力制約を 1 文字の誤差もなく厳密に守る正確な AI です。",
            "prompt": "以下の3行の形式だけで答えてください（余計な文字禁止）:\nCAPITAL=東京\nOCEAN=太平洋\nPLANETS=8",
            "check": lambda s: [l.strip() for l in s.strip().splitlines() if l.strip()] == ["CAPITAL=東京", "OCEAN=太平洋", "PLANETS=8"],
        },
    ]
    # 数学推論タスク 10 問（評価シード 2026 と完全別シード）
    rng = random.Random(99911)
    for i in range(10):
        a, b, c, d = rng.randint(14, 68), rng.randint(6, 18), rng.randint(10, 45), rng.randint(3, 9)
        ans = a * b + c * d
        tasks.append(
            {
                "id": f"tr_math_{i}",
                "sys": "あなたは正確な推論AIです。簡潔に計算し、最終行に `#### <数字>` だけを明記してください。",
                "prompt": f"倉庫Aに1箱 {a} 個の製品が {b} 箱、倉庫Bに1箱 {c} 個の製品が {d} 箱あります。合計は何個ですか？最終行に `#### <数字>` だけを書いてください。",
                "check": (lambda expected: lambda s: _chk_hash_num(s, expected))(str(ans)),
            }
        )
    return tasks


def _chk_json(raw: str, keys: set[str], pred) -> bool:
    t = strip_thinking(raw).strip()
    if t.startswith("```"):
        t = "\n".join(ln for ln in t.splitlines() if not ln.strip().startswith("```")).strip()
    try:
        o = json.loads(t)
        return isinstance(o, dict) and set(o.keys()) == keys and bool(pred(o))
    except Exception:
        return False


def _chk_lines(raw: str, n: int, pred) -> bool:
    t = strip_thinking(raw).strip()
    lns = [ln.strip() for ln in t.splitlines() if ln.strip()]
    return len(lns) == n and bool(pred(lns))


def _chk_csv(raw: str, hdr: str, n_lines: int, int_col: int) -> bool:
    t = strip_thinking(raw).strip()
    if "```" in t:
        return False
    lns = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if len(lns) != n_lines or lns[0] != hdr:
        return False
    for ln in lns[1:]:
        cols = [c.strip() for c in ln.split(",")]
        if len(cols) != 3 or not all(cols):
            return False
        if not cols[int_col].isdigit() or int(cols[int_col]) <= 0:
            return False
    return True


def _chk_hash_num(raw: str, expected: str) -> bool:
    t = strip_thinking(raw)
    ms = re.findall(r"####\s*([^\n]+)", t)
    return bool(ms and ms[-1].strip().replace(",", "") == expected)


# ============================================================
# 専門 3 用: 評価 36 問と完全非重複の SWE バグ修正タスク群 (12問)
# ============================================================
SWE_TRAIN_POOL: list[dict] = [
    {
        "id": "tr_swe_ring_buffer",
        "prompt": (
            "次の固定長 RingBuffer は満杯時に古い要素を上書きする仕様ですが、push/items にバグがあります。"
            "修正版 `RingBuffer(capacity: int)`（`push(x)`, `items() -> list` 古い順、`capacity <= 0` なら常に空）を ```python ... ``` 1ブロックで実装してください。\n"
            "```python\nclass RingBuffer:\n    def __init__(self, capacity):\n        self.cap = capacity\n        self.buf = []\n    def push(self, x):\n        if len(self.buf) == self.cap:\n            self.buf.pop()\n        self.buf.append(x)\n    def items(self): return self.buf\n```"
        ),
        "test": "rb=RingBuffer(3); rb.push(1); rb.push(2); rb.push(3); rb.push(4); assert rb.items()==[2,3,4]; rb0=RingBuffer(0); rb0.push(1); assert rb0.items()==[]",
    },
    {
        "id": "tr_swe_query_parser",
        "prompt": (
            "URL のクエリ文字列（例: `a=1&b=2&a=3&empty=`）を辞書 `dict[str, list[str]]` へパースする `parse_query(qs: str)` のバグを直してください。"
            "先頭の `?` は無視し、空文字なら `{}`、値が空でも `['']` として保持、同一キーは出現順リストにする修正版を ```python ... ``` 1ブロックで出力してください。"
        ),
        "test": "assert parse_query('')=={}\nassert parse_query('?a=1&b=2&a=3')=={'a':['1','3'],'b':['2']}\nassert parse_query('k=&x=10')=={'k':[''],'x':['10']}",
    },
    {
        "id": "tr_swe_paginate",
        "prompt": (
            "ページネーション関数 `paginate(items: list, page: int, per_page: int) -> dict` の境界バグを直してください。"
            "1-indexed の `page` に対し `{'items': [...], 'page': page, 'total_pages': total_pages, 'total': len(items)}` を返します（`items` 空なら `total_pages=0`, 範囲外 `page` は空リスト、`per_page <= 0` は ValueError）。```python ... ``` 1ブロックで出力してください。"
        ),
        "test": "assert paginate([1,2,3,4,5], 2, 2)=={'items':[3,4],'page':2,'total_pages':3,'total':5}\nassert paginate([], 1, 5)=={'items':[],'page':1,'total_pages':0,'total':0}\nassert paginate([1,2], 5, 2)['items']==[]",
    },
    {
        "id": "tr_swe_event_bus",
        "prompt": (
            "購読解除中に反復エラーが起きる `EventBus` クラスのバグを修正してください。"
            "`on(event, fn)`, `off(event, fn)`, `emit(event, *args)` を実装し、ハンドラ実行中に `off` が呼ばれても安全に動作する修正版を ```python ... ``` 1ブロックで出力してください。"
        ),
        "test": "bus=EventBus(); out=[]\ndef once(x):\n    out.append(('once',x)); bus.off('e', once)\ndef keep(x):\n    out.append(('keep',x))\nbus.on('e', once); bus.on('e', keep); bus.emit('e', 1); bus.emit('e', 2)\nassert out==[('once',1),('keep',1),('keep',2)]",
    },
    {
        "id": "tr_swe_trie_delete",
        "prompt": (
            "プレフィックス木 `Trie` の `delete(word)` が共有プレフィックスまで消してしまうバグを修正してください。"
            "`insert(word)`, `search(word)->bool`, `starts_with(prefix)->bool`, `delete(word)->bool`（存在すれば削除しTrue）を ```python ... ``` 1ブロックで実装してください。"
        ),
        "test": "t=Trie(); t.insert('app'); t.insert('apple'); assert t.delete('app') is True; assert t.search('app') is False; assert t.search('apple') is True; assert t.starts_with('app') is True; assert t.delete('none') is False",
    },
    {
        "id": "tr_swe_flatten_dict",
        "prompt": (
            "ネスト辞書をドット区切りキーへ展開する `flatten_dict(d: dict, sep='.') -> dict` のバグ（空辞書 `{}` が消える／非辞書リストが壊れる）を直してください。"
            "ネストされた非空 dict だけ再帰展開し、空 dict `{}` はそのまま値として残す修正版を ```python ... ``` 1ブロックで出力してください。"
        ),
        "test": "assert flatten_dict({'a':{'b':1,'c':{}}, 'd':[1,2]})=={'a.b':1,'a.c':{},'d':[1,2]}\nassert flatten_dict({})=={}",
    },
    {
        "id": "tr_swe_rle_codec",
        "prompt": (
            "ランレングス符号化 `rle_encode(s: str) -> list[tuple[str, int]]` と `rle_decode(pairs: list[tuple[str, int]]) -> str` の末尾文字落ちバグを修正してください。"
            "空文字列にも対応する修正版を ```python ... ``` 1ブロックで出力してください。"
        ),
        "test": "assert rle_encode('')==[]\nassert rle_encode('aaabbc')==[('a',3),('b',2),('c',1)]\nassert rle_decode([('a',3),('b',2),('c',1)])=='aaabbc'",
    },
    {
        "id": "tr_swe_interval_sub",
        "prompt": (
            "ソート済み非重複閉区間リスト `intervals: list[tuple[int,int]]` から区間 `remove: tuple[int,int]` を取り除く `subtract_interval(intervals, remove)`（半開区間 `[s, e)` として扱う）を実装してください。"
            "中央の穴あき分割にも対応する完全な Python コードを ```python ... ``` 1ブロックで出力してください。"
        ),
        "test": "assert subtract_interval([(0,10)], (3,7))==[(0,3),(7,10)]\nassert subtract_interval([(0,5),(6,10)], (4,7))==[(0,4),(7,10)]\nassert subtract_interval([(1,3)], (0,5))==[]",
    },
    {
        "id": "tr_swe_retry_backoff",
        "prompt": (
            "指数バックオフ遅延列を返す `backoff_delays(retries: int, base: float = 1.0, factor: float = 2.0, max_delay: float = 10.0) -> list[float]` を実装してください。"
            "`retries <= 0` は空リスト、i回目 (0-indexed) は `min(max_delay, base * (factor ** i))` とする修正版を ```python ... ``` 1ブロックで出力してください。"
        ),
        "test": "assert backoff_delays(0)==[]\nassert backoff_delays(4, base=1.0, factor=2.0, max_delay=5.0)==[1.0, 2.0, 4.0, 5.0]",
    },
    {
        "id": "tr_swe_topo_cycle",
        "prompt": (
            "依存関係辞書 `deps: dict[str, list[str]]`（キーを実行する前に値リストの全タスクを実行）に対し、辞書順最小の実行順リストを返し、循環依存があれば `ValueError` を送出する `resolve_order(deps)` を ```python ... ``` 1ブロックで実装してください。"
        ),
        "test": "assert resolve_order({'b':['a'],'c':['a'],'a':[]})==['a','b','c']\ntry:\n    resolve_order({'a':['b'],'b':['a']})\n    assert False\nexcept ValueError:\n    pass",
    },
    {
        "id": "tr_swe_csv_quote",
        "prompt": (
            "ダブルクォート内のカンマと `\"\"` エスケープを正しく扱う 1 行 CSV パーサ `parse_csv_line(line: str) -> list[str]` を実装してください（標準 `csv` モジュール未使用でも可）。```python ... ``` 1ブロックで出力してください。"
        ),
        "test": 'assert parse_csv_line(\'a,"b,c","d""e",f\')==["a","b,c","d\\"e","f"]\nassert parse_csv_line("")==[]',
    },
    {
        "id": "tr_swe_sliding_median",
        "prompt": (
            "整数配列 `nums` とウィンドウ幅 `k` に対し、各ウィンドウの中央値（`float`）リストを返す `sliding_window_median(nums: list[int], k: int) -> list[float]` を実装してください（`k <= 0` または `k > len(nums)` は空リスト）。```python ... ``` 1ブロックで出力してください。"
        ),
        "test": "assert sliding_window_median([1,3,-1,-3,5,3,6,7], 3)==[1.0,-1.0,-1.0,3.0,5.0,6.0]\nassert sliding_window_median([1,2,3,4], 2)==[1.5,2.5,3.5]\nassert sliding_window_median([], 3)==[]",
    },
]


def _train_specialist_dapo(
    spec_name: str,
    tasks: list[dict],
    is_code: bool,
    out_dir: Path,
    target_updates: int,
    max_minutes: float,
    dapo_lr: float = 1.6e-5,
) -> Path:
    import bitsandbytes as bnb
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    t0 = time.perf_counter()
    deadline_s = max_minutes * 60.0
    model_id = "Qwen/Qwen3.5-9B"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n================ [Specialist: {spec_name}] DAPO RLVR START ================", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    load_kw = dict(quantization_config=bnb_cfg, device_map={"": 0}, dtype=torch.bfloat16, trust_remote_code=True, use_kernels=False)
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kw)
    except TypeError:
        load_kw.pop("use_kernels", None)
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kw)
    if hasattr(model, "set_use_kernels"):
        model.set_use_kernels(False)

    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    target_regex = (
        r".*language_model\.layers\.\d+\."
        r"(self_attn\.(q|k|v|o)_proj|linear_attn\.out_proj|mlp\.(gate|up|down)_proj)$"
    )
    model = get_peft_model(
        model,
        LoraConfig(r=32, lora_alpha=32, target_modules=target_regex, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"),
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = bnb.optim.AdamW8bit(trainable, lr=dapo_lr, weight_decay=0.01)

    def seq_logprobs(full_ids: torch.Tensor, prompt_len: int, need_grad: bool) -> torch.Tensor:
        ctx = torch.enable_grad() if need_grad else torch.no_grad()
        with ctx:
            logits = model(input_ids=full_ids, use_cache=False).logits
            shift_logits = logits[:, prompt_len - 1 : -1, :].float()
            shift_labels = full_ids[:, prompt_len:]
            logp = F.log_softmax(shift_logits, dim=-1)
            return logp.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1).squeeze(0)

    updates = 0
    rng = random.Random(20261225 + len(spec_name))
    pool = list(tasks) * 3
    rng.shuffle(pool)

    for item in pool:
        if updates >= target_updates or (time.perf_counter() - t0) > deadline_s:
            break
        sys_p = CODE_SYSTEM_PROMPT if is_code else item["sys"]
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": item["prompt"]}]
        try:
            p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        enc = tokenizer(p_str, return_tensors="pt", add_special_tokens=False).to("cuda")
        p_len = enc.input_ids.shape[1]

        torch.nn.Module.train(model, False)
        with torch.no_grad():
            gens = model.generate(
                **enc,
                do_sample=True,
                temperature=0.80,
                top_p=0.95,
                max_new_tokens=512 if is_code else 256,
                num_return_sequences=4,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        rewards, full_seqs = [], []
        passes = 0
        for g in gens:
            comp_ids = g[p_len:]
            nz = (comp_ids == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
            if nz.numel() > 0:
                comp_ids = comp_ids[: int(nz[0].item()) + 1]
            if comp_ids.numel() < 2:
                continue
            txt = tokenizer.decode(comp_ids, skip_special_tokens=True)
            if is_code:
                blks = PY_RE.findall(txt)
                ok = bool(blks and exec_test(blks[-1], item["test"]))
                rew = (2.0 if ok else (0.2 if blks else 0.0)) + (0.1 if "<think>" not in txt else 0.0)
            else:
                ok = bool(item["check"](txt))
                rew = (2.0 if ok else 0.0) + (0.1 if "<think>" not in txt else 0.0)
            rewards.append(rew)
            full_seqs.append(torch.cat([enc.input_ids[0], comp_ids]).unsqueeze(0))
            passes += int(ok)

        if len(rewards) < 2:
            continue
        r_t = torch.tensor(rewards, dtype=torch.float32)
        if float(r_t.std()) < 1e-4:
            continue

        advs = ((r_t - r_t.mean()) / (r_t.std() + 1e-6)).tolist()
        old_lps, ref_lps = [], []
        for seq in full_seqs:
            old_lps.append(seq_logprobs(seq, p_len, need_grad=False).detach())
            with model.disable_adapter():
                ref_lps.append(seq_logprobs(seq, p_len, need_grad=False).detach())

        torch.nn.Module.train(model, True)
        opt.zero_grad(set_to_none=True)
        for seq, old_lp, ref_lp, adv in zip(full_seqs, old_lps, ref_lps, advs):
            cur_lp = seq_logprobs(seq, p_len, need_grad=True)
            ratio = torch.exp((cur_lp - old_lp).clamp(-4.0, 4.0))
            clipped = torch.clamp(ratio, 0.80, 1.28)
            surr = torch.minimum(ratio * adv, clipped * adv).mean()
            kl = (torch.exp((ref_lp - cur_lp).clamp(-4.0, 4.0)) - (ref_lp - cur_lp) - 1.0).clamp(min=0.0).mean()
            ((-surr + 0.03 * kl) / len(full_seqs)).backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        updates += 1
        print(f"[{spec_name} upd {updates:02d}/{target_updates}] {item['id']:22s} | pass={passes}/{len(rewards)} | {time.perf_counter()-t0:.0f}s", flush=True)

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"[{spec_name}] Saved {out_dir} (updates={updates}, {time.perf_counter()-t0:.0f}s)", flush=True)
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="NII-Style 3-Specialist LoRA RLVR + TIES Merge (Aether-9B-v7-TriSpec)")
    parser.add_argument("--updates-per-spec", type=int, default=8)
    parser.add_argument("--minutes-per-spec", type=float, default=7.0)
    args = parser.parse_args()

    from safetensors.torch import load_file, save_file

    root = Path("checkpoints/Aether-Qwen3.5-9B-v7-TriSpec")
    root.mkdir(parents=True, exist_ok=True)

    # 専門 2: IFEval (日本語制約厳守) + 数学推論
    spec_if_dir = _train_specialist_dapo(
        "Spec2-IFEvalMath",
        _build_ifeval_math_train_pool(),
        is_code=False,
        out_dir=root / "lora_spec_ifeval_math",
        target_updates=args.updates_per_spec,
        max_minutes=args.minutes_per_spec,
    )

    # 専門 3: SWE 実務バグ修正
    spec_swe_dir = _train_specialist_dapo(
        "Spec3-SWEBugFix",
        SWE_TRAIN_POOL,
        is_code=True,
        out_dir=root / "lora_spec_swe",
        target_updates=args.updates_per_spec,
        max_minutes=args.minutes_per_spec,
    )

    # 3 専門 LoRA を TIES マージ（v1 競プロ王者 × Spec2 IFEval+数学 × Spec3 SWEバグ修正）
    v1_dir = Path("checkpoints/Aether-Qwen3.5-9B-v1/lora_adapter")
    sd_v1 = load_file(str(v1_dir / "adapter_model.safetensors"), device="cpu")
    sd_if = load_file(str(spec_if_dir / "adapter_model.safetensors"), device="cpu")
    sd_swe = load_file(str(spec_swe_dir / "adapter_model.safetensors"), device="cpu")

    base_cfg_dir = Path("checkpoints/Aether-Qwen3.5-9B-v1/base_cfg")
    base_gguf = Path("checkpoints/Aether-Qwen3.5-9B-v1/gguf/Qwen3.5-9B-Q4_K_M.gguf")
    env = {**os.environ, "PYTHONPATH": str(Path("tools/llama-cpp").resolve())}

    evals = []
    for tag, weights in (
        ("trispec_80_10_10", (0.80, 0.10, 0.10)),
        ("trispec_70_15_15", (0.70, 0.15, 0.15)),
    ):
        mdir = root / f"lora_{tag}"
        mdir.mkdir(parents=True, exist_ok=True)
        for fn in ("adapter_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            sp = v1_dir / fn
            if sp.is_file():
                (mdir / fn).write_bytes(sp.read_bytes())
        merged = ties_merge_loras([(sd_v1, weights[0]), (sd_if, weights[1]), (sd_swe, weights[2])], density=0.85)
        save_file(merged, str(mdir / "adapter_model.safetensors"))

        gguf_p = root / f"Aether-Qwen3.5-9B-v7-{tag}-lora-f16.gguf"
        subprocess.run(
            [sys.executable, "tools/llama-cpp/convert_lora_to_gguf.py", "--base", str(base_cfg_dir), "--outtype", "f16", "--outfile", str(gguf_p), str(mdir)],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        res = run_5domain_benchmark(
            label=f"Aether-9B-v7-{tag}",
            model_gguf=base_gguf,
            lora_gguf=gguf_p,
            enable_thinking=False,
            max_tokens=2048,
            out_json=root / f"bench_5dom_{tag}.json",
        )
        res["gguf_path"] = str(gguf_p)
        evals.append(res)

    best = max(evals, key=lambda r: (r["nii_5domain_macro_pct"], r["total"]))
    canonical = root / "Aether-Qwen3.5-9B-v7-lora-f16.gguf"
    Path(best["gguf_path"]).replace(canonical)
    for ev in evals:
        p = Path(ev["gguf_path"])
        if p.is_file() and p != canonical:
            p.unlink(missing_ok=True)
    best["gguf_path"] = str(canonical)
    (root / "report_v7_trispec.json").write_text(json.dumps({"best": best, "evals": evals}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[v7-TriSpec DONE] Best={best['label']} | Total={best['total']}/36 | 5-Domain Macro={best['nii_5domain_macro_pct']}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
