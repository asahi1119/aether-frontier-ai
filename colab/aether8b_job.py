"""Colab (L4 / A100) 上で Aether-8B-v1（27B自己蒸留 SFT → GRPO 強化学習 → マージ GGUF）を実行するジョブ本体."""

from __future__ import annotations

import inspect
import json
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

LOG_PATH = Path("/content/run.log")


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _filter_kwargs(cls, kwargs: dict) -> dict:
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def run_job() -> None:
    t_all = time.perf_counter()
    LOG_PATH.write_text("", encoding="utf-8")
    log("=== Aether-8B-v1 Self-Evolve Job Start ===")

    import torch

    assert torch.cuda.is_available(), "CUDA GPU が検出されません"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    log(f"GPU: {gpu_name} ({vram_gb:.1f} GiB) | bf16={torch.cuda.is_bf16_supported()}")

    # 1. 依存パッケージ導入
    log("[Setup] Installing unsloth / trl / datasets / peft / bitsandbytes...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "unsloth",
            "trl",
            "datasets",
            "accelerate",
            "bitsandbytes",
            "peft",
        ],
        check=True,
    )
    log("[Setup] Packages ready.")

    # IMPORTANT: unsloth MUST be imported before trl / transformers / peft
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel

    try:
        from unsloth import PatchFastRL

        PatchFastRL("GRPO", FastLanguageModel)
        log("[Setup] PatchFastRL('GRPO') enabled.")
    except Exception as exc:
        log(f"[Setup] PatchFastRL optional skip: {exc}")

    import trl
    import transformers
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    log(f"[Setup] versions: unsloth={getattr(unsloth, '__version__', '?')} trl={trl.__version__} transformers={transformers.__version__}")

    MODEL_NAME = "unsloth/Qwen3-8B-unsloth-bnb-4bit"
    CUSTOM_TAG = "Aether-8B-v1"
    LORA_RANK = 32
    SFT_EPOCHS = 4
    GRPO_STEPS = 80  # 80 steps x grad_accum 2 x 4 gens = 640 rollouts
    MAX_SEQ_LENGTH = 2048

    PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
    ANS_RE = re.compile(r"####\s*([^\n]+)")

    def _exec_test(code: str, test_code: str, timeout_s: float = 4.0) -> float:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sol.py"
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

    # 2. 手元 27B 生成の verified_traces.jsonl 読み込み & クリーン化
    # （Adaptive <think> リトライ由来で未閉じ・冗長な <think> を取り除き、実際にテスト合格するコードだけを残す）
    traces_path = Path("/content/verified_traces.jsonl")
    sft_records: list[dict] = []
    cleaned_count = 0
    if traces_path.is_file():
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
                        if _exec_test(blk, rec["test_code"]) >= 2.0:
                            passing_code = blk.strip()
                            break
                    if passing_code is None:
                        continue  # 検証を通らない壊れたレコードは除外
                    msgs[-1] = {"role": "assistant", "content": f"```python\n{passing_code}\n```"}
                    rec["messages"] = msgs
                    cleaned_count += 1
            sft_records.append(rec)
    log(f"[Data] Loaded verified_traces.jsonl: {len(sft_records)} clean records (sanitized={cleaned_count})")

    SYSTEM_PROMPT = (
        "あなたは世界最高水準の万能エンジニア兼推論AI（Aether Frontier AI）です。"
        "手順と境界条件を簡潔に整理した上で、コード問題では必ず ```python ... ``` ブロックに完全な関数を書き、"
        "数値や根拠行の質問では最後に `#### <答え>` を1行で明記してください。"
    )

    # Held-out 評価専用（訓練・蒸留データに一切含まれない 28 問: コード12 + 算術8 + PHOTON根拠8）
    CODE_EVAL_SEEDS = [
        ("unique_sorted", "整数リスト nums の重複を除いた昇順リストを返す関数 `unique_sorted(nums)` を実装してください。", "assert unique_sorted([3,1,2,3])==[1,2,3]\nassert unique_sorted([])==[]\nassert unique_sorted([-2,-2,0])==[-2,0]"),
        ("valid_brackets", "文字列 s の括弧 (), [], {} が正しく対応しているか bool で返す関数 `is_valid_brackets(s)` を実装してください。", "assert is_valid_brackets('([{}])') is True\nassert is_valid_brackets('(]') is False\nassert is_valid_brackets('(((') is False"),
        ("max_subarray", "整数リスト nums の連続部分配列の最大和を O(N) で返す関数 `max_subarray_sum(nums)` を実装してください。", "assert max_subarray_sum([-2,1,-3,4,-1,2,1,-5,4])==6\nassert max_subarray_sum([-5,-2,-8])==-2"),
        ("merge_intervals", "閉区間リスト intervals (タプル (start, end)) を重なり・隣接を含めマージし昇順タプルリストで返す関数 `merge_intervals(intervals)` を実装してください。", "assert merge_intervals([(1,3),(2,6),(8,10)])==[(1,6),(8,10)]\nassert merge_intervals([(4,5),(1,4)])==[(1,5)]\nassert merge_intervals([])==[]"),
        ("lis_len", "整数リスト nums の狭義最長増加部分列の長さを O(N log N) で返す関数 `lis_len(nums)` を実装してください。", "assert lis_len([])==0\nassert lis_len([10,9,2,5,3,7,101,18])==4\nassert lis_len([7,7,7])==1"),
        ("rle_encode", "文字列 s をランレングス圧縮し 'aaabbc'->'a3b2c1' を返す関数 `rle_encode(s)` を実装してください（空文字は空文字）。", "assert rle_encode('')==''\nassert rle_encode('aaabbc')=='a3b2c1'\nassert rle_encode('abcd')=='a1b1c1d1'"),
        ("fib_mod", "非負整数 n に対し F(n) mod (10**9+7) (F(0)=0,F(1)=1) を O(log n) で返す関数 `fib_mod(n)` を実装してください。", "assert fib_mod(0)==0\nassert fib_mod(10)==55\nassert fib_mod(10**12)==730695249"),
        ("is_prime", "正の整数 n が素数か O(sqrt(n)) で判定する関数 `is_prime(n)` を実装してください。", "assert is_prime(1) is False\nassert is_prime(2) is True\nassert is_prime(97) is True\nassert is_prime(100) is False"),
        ("count_inversions", "整数リスト nums の転倒数（i < j かつ nums[i] > nums[j] となる組の個数）を O(N log N) で返す関数 `count_inversions(nums)` を実装してください。", "assert count_inversions([])==0\nassert count_inversions([1,2,3])==0\nassert count_inversions([2,4,1,3,5])==3\nassert count_inversions([5,4,3,2,1])==10\nassert count_inversions(list(range(200,0,-1)))==19900"),
        ("coin_change_min", "正整数リスト coins と目標金額 amount (>=0) に対し、amount を作る最小コイン枚数を返す関数 `min_coins(coins, amount)` を実装してください。作れない場合は -1 を返します。", "assert min_coins([1,2,5], 11)==3\nassert min_coins([2], 3)==-1\nassert min_coins([1,3,4], 6)==2\nassert min_coins([5], 0)==0"),
        ("dijkstra_path", "頂点 0..n-1 と非負重み有向辺 edges (u, v, w) が与えられたとき、始点 src から全頂点への最短距離リスト（到達不能は -1）を返す関数 `shortest_paths(n, edges, src)` を実装してください。", "assert shortest_paths(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0)==[0,3,1,4]\nassert shortest_paths(3, [(0,1,2)], 0)==[0,2,-1]\nassert shortest_paths(1, [], 0)==[0]"),
        ("word_break_check", "文字列 s を辞書リスト word_dict の単語（何度使ってもよい）の連結で分割できるか bool で返す関数 `can_word_break(s, word_dict)` を実装してください。", "assert can_word_break('leetcode', ['leet','code']) is True\nassert can_word_break('applepenapple', ['apple','pen']) is True\nassert can_word_break('catsandog', ['cats','dog','sand','and','cat']) is False\nassert can_word_break('a'*40+'b', ['a','aa','aaa','aaaa']) is False"),
    ]

    rng_eval = random.Random(2026)
    ITEMS = ["非常口の暗証番号", "サーバー室の鍵番号", "冷凍庫の設定温度", "予備電源コード", "屋上ゲート番号", "倉庫Bの解錠番号"]
    eval_rows = []
    for _, q, test in CODE_EVAL_SEEDS:
        eval_rows.append({"task_type": "code", "prompt": q, "answer": test})
    for i in range(8):
        a, b, c = rng_eval.randint(14, 96), rng_eval.randint(4, 18), rng_eval.randint(11, 79)
        eval_rows.append({
            "task_type": "exact",
            "prompt": f"1箱 {a} 個入りの部品箱が {b} 箱あり、検品で {c} 個取り出しました。残りは何個ですか？最後に `#### <数字>` で答えてください。",
            "answer": str(a * b - c),
        })
        it = ITEMS[i % len(ITEMS)]
        v1, v2 = rng_eval.randint(1000, 9999), rng_eval.randint(1000, 9999)
        while v2 == v1:
            v2 = rng_eval.randint(1000, 9999)
        lines = [
            f"[1] 4月1日: {it}は {v1} に設定されていた。",
            f"[2] 4月8日: 通路照明をLEDに交換した（作業番号 {rng_eval.randint(100,999)}）。",
            f"[3] 4月18日: セキュリティ更新により {it}を {v2} へ変更した。",
            f"[4] 4月25日: 定期清掃を実施し異常なしを確認した。",
        ]
        rng_eval.shuffle(lines)
        eval_rows.append({
            "task_type": "exact",
            "prompt": f"次の記録だけを読み、最新の「{it}」を答えてください。最後に `#### <数字>` のみ明記すること。\n\n" + "\n".join(lines),
            "answer": str(v2),
        })

    # GRPO 訓練データ構築（27B 蒸留コード問題 + 合成算術・PHOTON 問題）
    rng_tr = random.Random(42)
    train_rows = []
    for rec in sft_records:
        if rec.get("task_type") == "code" and rec.get("test_code"):
            u_msg = next((m["content"] for m in rec["messages"] if m["role"] == "user"), "")
            if u_msg:
                for _ in range(6):
                    train_rows.append({"task_type": "code", "prompt": u_msg, "answer": rec["test_code"]})
    for _ in range(80):
        a, b, c = rng_tr.randint(13, 97), rng_tr.randint(3, 19), rng_tr.randint(10, 85)
        train_rows.append({
            "task_type": "exact",
            "prompt": f"1箱 {a} 個入りの部品箱が {b} 箱あり、検品で {c} 個取り出しました。残りは何個ですか？最後に `#### <数字>` で答えてください。",
            "answer": str(a * b - c),
        })
        it = rng_tr.choice(ITEMS)
        v1, v2 = rng_tr.randint(1000, 9999), rng_tr.randint(1000, 9999)
        while v2 == v1:
            v2 = rng_tr.randint(1000, 9999)
        lines = [
            f"[1] 5月1日: {it}は {v1} で運用開始。",
            f"[2] 5月7日: 換気フィルター清掃（伝票 {rng_tr.randint(100,999)}）。",
            f"[3] 5月16日: セキュリティ改定で {it}を {v2} へ更新。",
            f"[4] 5月22日: 定期巡回を実施した。",
        ]
        rng_tr.shuffle(lines)
        train_rows.append({
            "task_type": "exact",
            "prompt": f"次の記録だけを読み、最新の「{it}」を答えてください。最後に `#### <数字>` のみ明記すること。\n\n" + "\n".join(lines),
            "answer": str(v2),
        })
    rng_tr.shuffle(train_rows)

    # 3. 検証可能報酬関数
    def _txt(c) -> str:
        return c[-1].get("content", "") if isinstance(c, list) and c else str(c)

    def format_reward(completions, **kwargs):
        out = []
        for c in completions:
            t = _txt(c)
            s = 0.0
            if PY_RE.search(t) or ANS_RE.search(t):
                s += 0.3
            if len(t.strip()) > 0 and "<think>" not in t:
                s += 0.1
            out.append(s)
        return out

    def correctness_reward(completions, task_type, answer, **kwargs):
        out = []
        for c, tt, ans in zip(completions, task_type, answer):
            t = _txt(c)
            if tt == "code":
                blks = PY_RE.findall(t)
                out.append(_exec_test(blks[-1], ans) if blks else 0.0)
            else:
                ms = ANS_RE.findall(t)
                val = re.sub(r"^(?:#+\s*|[:：]\s*|<[^>]+>\s*)+", "", ms[-1].strip()).replace(",", "") if ms else ""
                out.append(2.0 if val == ans.strip() else 0.0)
        return out

    # 4. 種モデル読み込み
    log(f"[Model] Loading {MODEL_NAME} ...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_RANK,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=LORA_RANK,
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    def _render_chat(messages: list[dict], add_generation_prompt: bool) -> str:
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

    def to_grpo_ds(rows):
        return Dataset.from_list([
            {
                "prompt": _render_chat(
                    [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": r["prompt"]}],
                    add_generation_prompt=True,
                ),
                "task_type": r["task_type"],
                "answer": r["answer"],
            }
            for r in rows
        ])

    train_grpo_ds = to_grpo_ds(train_rows)
    log(f"[Data] SFT={len(sft_records)} | GRPO_train={len(train_grpo_ds)} | Heldout_eval={len(eval_rows)}")

    def eval_heldout(stage_label: str) -> dict:
        t0 = time.perf_counter()
        FastLanguageModel.for_inference(model)
        code_ok = 0
        exact_ok = 0
        failed_ids = []
        for idx, row in enumerate(eval_rows):
            txt = _render_chat(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": row["prompt"]}],
                add_generation_prompt=True,
            )
            inp = tokenizer([txt], return_tensors="pt").to("cuda")
            with torch.no_grad():
                out = model.generate(
                    **inp, max_new_tokens=512, do_sample=False, pad_token_id=tokenizer.eos_token_id
                )
            rep = tokenizer.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
            sc = correctness_reward([rep], [row["task_type"]], [row["answer"]])[0]
            if sc >= 2.0:
                if row["task_type"] == "code":
                    code_ok += 1
                else:
                    exact_ok += 1
            else:
                failed_ids.append(f"{idx}:{row['task_type']}")
        total_ok = code_ok + exact_ok
        dt = time.perf_counter() - t0
        log(
            f"[{stage_label}] Held-out: total={total_ok}/{len(eval_rows)} "
            f"(code={code_ok}/12, exact={exact_ok}/16) in {dt:.1f}s | failed={failed_ids[:8]}"
        )
        return {
            "total": total_ok,
            "code": code_ok,
            "exact": exact_ok,
            "n": len(eval_rows),
            "code_n": 12,
            "exact_n": 16,
            "elapsed_s": round(dt, 1),
            "failed": failed_ids,
        }

    res_base = eval_heldout("STAGE0_BASE")

    # 5. Stage 1: 27B 検証済みオリジナルデータで自己蒸留 SFT
    if sft_records:
        log(f"[Stage 1] Self-Distill SFT ({len(sft_records)} records x {SFT_EPOCHS} epochs)...")
        FastLanguageModel.for_training(model)
        sft_texts = [
            {"text": _render_chat(r["messages"], add_generation_prompt=False)}
            for r in sft_records
        ]
        sft_ds = Dataset.from_list(sft_texts)
        sft_cfg_kw = _filter_kwargs(
            SFTConfig,
            {
                "output_dir": "/content/outputs/stage1_sft",
                "num_train_epochs": SFT_EPOCHS,
                "per_device_train_batch_size": 2,
                "gradient_accumulation_steps": 2,
                "learning_rate": 1.2e-4,
                "lr_scheduler_type": "cosine",
                "warmup_steps": 4,
                "bf16": torch.cuda.is_bf16_supported(),
                "fp16": not torch.cuda.is_bf16_supported(),
                "logging_steps": 5,
                "report_to": "none",
                "dataset_text_field": "text",
                "max_length": MAX_SEQ_LENGTH,
                "max_seq_length": MAX_SEQ_LENGTH,
                "packing": False,
            },
        )
        sft_trainer_kw = _filter_kwargs(
            SFTTrainer,
            {
                "model": model,
                "processing_class": tokenizer,
                "tokenizer": tokenizer,
                "train_dataset": sft_ds,
                "args": SFTConfig(**sft_cfg_kw),
            },
        )
        if "processing_class" in sft_trainer_kw and "tokenizer" in sft_trainer_kw:
            sft_trainer_kw.pop("tokenizer", None)
        sft_trainer = SFTTrainer(**sft_trainer_kw)
        sft_out = sft_trainer.train()
        log(f"[Stage 1] SFT finished: train_loss={getattr(sft_out, 'training_loss', None)}")
        res_sft = eval_heldout("STAGE1_SFT")
    else:
        res_sft = res_base

    # 6. Stage 2: GRPO 検証可能報酬の強化学習
    log(f"[Stage 2] GRPO RLVR ({GRPO_STEPS} steps, 4 gens/prompt, batch=4, grad_accum=2)...")
    FastLanguageModel.for_training(model)
    grpo_cfg_kw = _filter_kwargs(
        GRPOConfig,
        {
            "output_dir": "/content/outputs/stage2_grpo",
            "learning_rate": 5e-6,
            "warmup_steps": 8,
            "lr_scheduler_type": "cosine",
            "optim": "paged_adamw_8bit",
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 2,
            "num_generations": 4,
            "max_prompt_length": 512,
            "max_completion_length": 512,
            "max_steps": GRPO_STEPS,
            "logging_steps": 10,
            "save_steps": GRPO_STEPS,
            "bf16": torch.cuda.is_bf16_supported(),
            "fp16": not torch.cuda.is_bf16_supported(),
            "report_to": "none",
        },
    )
    grpo_trainer_kw = _filter_kwargs(
        GRPOTrainer,
        {
            "model": model,
            "processing_class": tokenizer,
            "tokenizer": tokenizer,
            "reward_funcs": [format_reward, correctness_reward],
            "train_dataset": train_grpo_ds,
            "args": GRPOConfig(**grpo_cfg_kw),
        },
    )
    if "processing_class" in grpo_trainer_kw and "tokenizer" in grpo_trainer_kw:
        grpo_trainer_kw.pop("tokenizer", None)
    grpo_trainer = GRPOTrainer(**grpo_trainer_kw)
    grpo_out = grpo_trainer.train()
    log(f"[Stage 2] GRPO finished: train_loss={getattr(grpo_out, 'training_loss', None)}")
    res_grpo = eval_heldout("STAGE2_GRPO")

    # 7. Stage 3: LoRA & レポート保存 + GGUF (q4_k_m) マージ書き出し
    export_dir = Path(f"/content/outputs/{CUSTOM_TAG}")
    export_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "custom_model": CUSTOM_TAG,
        "seed_model": MODEL_NAME,
        "gpu": gpu_name,
        "sft_records": len(sft_records),
        "grpo_steps": GRPO_STEPS,
        "stage0_base": res_base,
        "stage1_sft": res_sft,
        "stage2_grpo": res_grpo,
        "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
    }
    (export_dir / "evolve_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    model.save_pretrained(str(export_dir / "lora_adapter"))
    tokenizer.save_pretrained(str(export_dir / "lora_adapter"))
    log(f"[Export] Saved LoRA & report: {json.dumps(report, ensure_ascii=False)}")

    # LoRA パック（軽量・確実回収用）
    lora_zip = Path("/content/aether8b_lora_report.zip")
    with zipfile.ZipFile(lora_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(export_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(export_dir).as_posix())
    log(f"[Export] LoRA zip ready: {lora_zip} ({lora_zip.stat().st_size / (1024*1024):.1f} MiB)")

    # GGUF (q4_k_m) マージ書き出し
    gguf_dir = export_dir / "gguf"
    gguf_paths: list[str] = []
    try:
        log("[Export] Merging and exporting GGUF (q4_k_m)...")
        model.save_pretrained_gguf(str(gguf_dir), tokenizer, quantization_method="q4_k_m")
        found = sorted(set(list(gguf_dir.rglob("*.gguf")) + list(Path("/content").glob("*Q4_K_M*.gguf")) + list(export_dir.glob("*.gguf"))))
        gguf_paths = [str(f) for f in found]
        for f in found:
            log(f"[Export] GGUF file: {f} ({f.stat().st_size / (1024**3):.2f} GiB)")
    except Exception as exc:
        log(f"[Export WARN] GGUF export failed (LoRA is safely saved): {exc}")
        log(traceback.format_exc())

    manifest = {
        "lora_zip": str(lora_zip),
        "report": str(export_dir / "evolve_report.json"),
        "gguf_files": gguf_paths,
        "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
    }
    Path("/content/manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"ALL DONE ({(time.perf_counter() - t_all) / 60.0:.1f} min)")


if __name__ == "__main__":
    try:
        run_job()
    except Exception:
        log("JOB FAILED:\n" + traceback.format_exc())
        sys.exit(1)
