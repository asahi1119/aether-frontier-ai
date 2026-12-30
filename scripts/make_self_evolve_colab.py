"""自己進化パイプライン Step 2: オリジナル重み焼き上げ Colab キット（SFT 自己蒸留 → GRPO 強化学習 → マージ GGUF）.

「オープンウェイトの初期重みを“種”として活用しつつ、自分のデータ・思考・報酬で
オリジナル派生モデルの重みを焼き上げる」ための Colab (L4 / A100) 全自動ノートブックを生成します。

特徴:
- オプションで「層プルーニング（例: 末尾の冗長層を刈り込んで軽量な独自構造へ改変）」も可能
- Stage 1: 手元の Frontier 27B が生成した `verified_traces.jsonl` で自己蒸留 SFT
- Stage 2: 検証可能報酬（コード実行テスト + 算術 + PHOTON 根拠検索）で GRPO 強化学習
- Stage 3: LoRA を本体重みへ完全マージし、RTX 4070 ですぐ動くオリジナル GGUF (q4_k_m) を書き出し
- PHOTON Colab 鉄則: T4 ガード、学習前後の同一テスト比較、結果自動ダウンロード、自動ランタイム解放

使い方:
    uv run python scripts/make_self_evolve_colab.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = ROOT / "colab"


def _md(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def _code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def build_self_evolve_notebook() -> dict:
    cells = [
        _md(
            """
# 自己進化パイプライン：自分専用のオリジナル重み（MyFrontier）を焼き上げる Colab ノートブック

手元の **Frontier 思考エンジン（27B + 自動検証）** が生み出したオリジナル学習データ（`verified_traces.jsonl`）を使い、
オープンウェイトの初期重みを「種（シード）」にして **Stage 1: 自己蒸留 SFT → Stage 2: GRPO 強化学習 → Stage 3: 完全マージ＆GGUF書き出し** まで全自動で行います。

- **推奨ランタイム**: **L4 (24GB)** または **A100 (40GB+)**（T4 自動停止ガード付き）
- **モデル選択**:
  - `unsloth/Qwen3-4B-unsloth-bnb-4bit`（超軽量・RTX 4070 で爆速・学習も速い）
  - `unsloth/Qwen3-8B-unsloth-bnb-4bit`（高性能バランス型・おすすめ）
- **手順**: 左のファイル欄に手元で生成した `verified_traces.jsonl` をアップロード（未アップロードでも内蔵シード問題でそのまま実行可能）し、「すべてのセルを実行」を押すだけです。
"""
        ),
        _code(
            """
#@title 1. GPU チェック & オリジナル重み設定（PHOTON Colab 鉄則入り）
import torch

MODEL_NAME = "unsloth/Qwen3-8B-unsloth-bnb-4bit"  #@param ["unsloth/Qwen3-8B-unsloth-bnb-4bit", "unsloth/Qwen3-4B-unsloth-bnb-4bit", "unsloth/DeepSeek-R1-Distill-Qwen-7B-unsloth-bnb-4bit"]
CUSTOM_MODEL_TAG = "Aether-8B-v1"  #@param {type:"string"}
LORA_RANK = 64  #@param {type:"integer"}
SFT_EPOCHS = 3  #@param {type:"integer"}
GRPO_STEPS = 200  #@param {type:"integer"}
EXPORT_GGUF = True  #@param {type:"boolean"}
GGUF_QUANT = "q4_k_m"  #@param ["q4_k_m", "q8_0"]
ALLOW_T4 = False  #@param {type:"boolean"}
AUTO_DISCONNECT = True  #@param {type:"boolean"}

assert torch.cuda.is_available(), "L4 または A100 ランタイムを選択してください。"
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"GPU: {gpu_name} ({vram_gb:.1f} GiB) | bf16: {torch.cuda.is_bf16_supported()}")

if "T4" in gpu_name and not ALLOW_T4:
    raise RuntimeError("T4 は非効率なため停止しました。L4 または A100 へ切り替えてください。")

MAX_SEQ_LENGTH = 2048 if vram_gb >= 20 else 1024
print(f"作成モデル名: {CUSTOM_MODEL_TAG} | 種モデル: {MODEL_NAME} | rank={LORA_RANK} | GGUF={EXPORT_GGUF}({GGUF_QUANT})")
"""
        ),
        _code(
            """
#@title 2. 依存パッケージ導入（Unsloth + TRL + Datasets）
%%capture
!pip install --no-deps unsloth trl datasets accelerate bitsandbytes peft
"""
        ),
        _code(
            """
#@title 3. 手元 Frontier 27B 生成のオリジナルデータ（verified_traces.jsonl）読み込み
import json
import random
from pathlib import Path
from datasets import Dataset

TRACES_PATH = Path("/content/verified_traces.jsonl")
sft_records = []

if TRACES_PATH.exists():
    for line in TRACES_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            sft_records.append(json.loads(line))
    print(f"アップロード済みオリジナルデータを読み込みました: {len(sft_records)} 件")
else:
    print("※ /content/verified_traces.jsonl が未配置のため、GRPO 強化学習中心モード（Stage 2）で進行します。")

# 検証可能報酬（GRPO）＆ Held-out 評価用の問題セット構築
SYSTEM_PROMPT = (
    "あなたは世界最高水準のエンジニア兼推論AIです。"
    "手順と境界条件を簡潔に整理し、コード問題では ```python ... ``` ブロックに完全な関数を書き、"
    "数値や根拠行の質問では最後に `#### <答え>` を1行で明記してください。"
)

CODE_SEEDS = [
    ("unique_sorted", "整数リスト nums の重複を除いた昇順リストを返す関数 `unique_sorted(nums)` を実装してください。", "assert unique_sorted([3,1,2,3])==[1,2,3]\nassert unique_sorted([])==[]"),
    ("valid_brackets", "文字列 s の括弧 (), [], {} が正しく対応しているか bool で返す関数 `is_valid_brackets(s)` を実装してください。", "assert is_valid_brackets('([{}])') is True\nassert is_valid_brackets('(]') is False"),
    ("max_subarray", "整数リスト nums の連続部分配列の最大和を O(N) で返す関数 `max_subarray_sum(nums)` を実装してください。", "assert max_subarray_sum([-2,1,-3,4,-1,2,1,-5,4])==6\nassert max_subarray_sum([-5,-2,-8])==-2"),
    ("merge_intervals", "閉区間リスト intervals を重なり・隣接含めマージし昇順で返す関数 `merge_intervals(intervals)` を実装してください。", "assert merge_intervals([(1,3),(2,6),(8,10)])==[(1,6),(8,10)]\nassert merge_intervals([(4,5),(1,4)])==[(1,5)]"),
    ("lis_len", "整数リスト nums の狭義最長増加部分列の長さを O(N log N) で返す関数 `lis_len(nums)` を実装してください。", "assert lis_len([])==0\nassert lis_len([10,9,2,5,3,7,101,18])==4\nassert lis_len([7,7,7])==1"),
    ("rle_encode", "文字列 s をランレングス圧縮する関数 `rle_encode(s)` (例 'aaabbc'->'a3b2c1') を実装してください。", "assert rle_encode('')==''\nassert rle_encode('aaabbc')=='a3b2c1'"),
    ("fib_mod", "非負整数 n に対し F(n) mod (10**9+7) を O(log n) で返す関数 `fib_mod(n)` を実装してください。", "assert fib_mod(0)==0\nassert fib_mod(10)==55\nassert fib_mod(10**12)==730695249"),
]

rng = random.Random(123)
grpo_rows = []
for _, q, test in CODE_SEEDS * 12:
    grpo_rows.append({"task_type": "code", "prompt": q, "answer": test})

# アップロードした verified_traces にコードテストがあれば GRPO 側にも自動編入！
for rec in sft_records:
    if rec.get("task_type") == "code" and rec.get("test_code"):
        user_msg = next((m["content"] for m in rec["messages"] if m["role"] == "user"), "")
        if user_msg:
            for _ in range(4):
                grpo_rows.append({"task_type": "code", "prompt": user_msg, "answer": rec["test_code"]})

ITEMS = ["非常口の暗証番号", "サーバー室の鍵番号", "冷凍庫の設定温度", "予備電源コード", "屋上ゲート番号"]
for _ in range(120):
    a, b, c = rng.randint(12, 95), rng.randint(3, 19), rng.randint(10, 80)
    grpo_rows.append({
        "task_type": "exact",
        "prompt": f"1箱 {a} 個入りの部品箱が {b} 箱あり、検品で {c} 個取り出しました。残りは何個ですか？最後に `#### <数字>` で答えてください。",
        "answer": str(a * b - c),
    })
    it = rng.choice(ITEMS)
    v1, v2 = rng.randint(1000, 9999), rng.randint(1000, 9999)
    while v2 == v1:
        v2 = rng.randint(1000, 9999)
    lines = [
        f"[1] 4月1日: {it}は {v1} に設定されていた。",
        f"[2] 4月8日: 通路照明を交換した（作業 {rng.randint(100,999)}）。",
        f"[3] 4月18日: セキュリティ更新により {it}を {v2} へ変更した。",
        f"[4] 4月25日: 定期清掃を完了した。",
    ]
    rng.shuffle(lines)
    grpo_rows.append({
        "task_type": "exact",
        "prompt": f"次の記録から最新の「{it}」を答え、最後に `#### <数字>` のみ明記してください。\\n\\n" + "\\n".join(lines),
        "answer": str(v2),
    })

rng.shuffle(grpo_rows)
eval_rows = grpo_rows[:30]
train_rows = grpo_rows[30:]

def build_grpo_ds(rows):
    return Dataset.from_list([
        {
            "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": r["prompt"]}],
            "task_type": r["task_type"],
            "answer": r["answer"],
        }
        for r in rows
    ])

train_grpo_ds = build_grpo_ds(train_rows)
eval_grpo_ds = build_grpo_ds(eval_rows)
print(f"SFT蒸留データ: {len(sft_records)} 件 | GRPO訓練: {len(train_grpo_ds)} 問 | Held-out評価: {len(eval_grpo_ds)} 問")
"""
        ),
        _code(
            """
#@title 4. 種モデル読み込み & 学習前（Seed Base）の実力測定
import re, subprocess, sys, tempfile
from unsloth import FastLanguageModel

PY_RE = re.compile(r"```(?:python|py)\\s*\\n(.*?)```", re.DOTALL | re.IGNORECASE)
ANS_RE = re.compile(r"####\\s*([^\\n]+)")

def _txt(c):
    return c[-1].get("content", "") if isinstance(c, list) and c else str(c)

def _exec_test(code: str, test_code: str, timeout_s: float = 4.0) -> float:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sol.py"
        p.write_text(f"{code}\\n\\n{test_code}\\n", encoding="utf-8")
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

def format_reward(completions, **kwargs):
    out = []
    for c in completions:
        t = _txt(c)
        s = 0.0
        if PY_RE.search(t) or ANS_RE.search(t):
            s += 0.3
        if "<think>" in t and "</think>" in t:
            s += 0.2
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
            val = re.sub(r"^(?:#+\\s*|[:：]\\s*|<[^>]+>\\s*)+", "", ms[-1].strip()).replace(",", "") if ms else ""
            out.append(2.0 if val == ans.strip() else 0.0)
    return out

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

def eval_score(label):
    FastLanguageModel.for_inference(model)
    ok = 0
    for row in eval_grpo_ds:
        txt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        inp = tokenizer([txt], return_tensors="pt").to("cuda")
        out = model.generate(**inp, max_new_tokens=512, temperature=0.0, do_sample=False)
        rep = tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        if correctness_reward([rep], [row["task_type"]], [row["answer"]])[0] >= 2.0:
            ok += 1
    print(f"[{label}] Held-out 正答率: {ok}/{len(eval_grpo_ds)} ({ok/len(eval_grpo_ds)*100:.1f}%)")
    return ok

score_base = eval_score("Stage 0: Seed Base")
"""
        ),
        _code(
            """
#@title 5. Stage 1: Frontier 27B の検証済みデータで自己蒸留 SFT
from trl import SFTConfig, SFTTrainer

if sft_records:
    FastLanguageModel.for_training(model)
    sft_texts = [
        {"text": tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)}
        for r in sft_records
    ]
    sft_ds = Dataset.from_list(sft_texts)
    sft_trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=sft_ds,
        args=SFTConfig(
            output_dir="outputs/stage1_sft",
            num_train_epochs=SFT_EPOCHS,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_ratio=0.1,
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=5,
            report_to="none",
            dataset_text_field="text",
            max_length=MAX_SEQ_LENGTH,
        ),
    )
    sft_trainer.train()
    score_sft = eval_score("Stage 1: After Self-Distill SFT")
else:
    score_sft = score_base
    print("SFT スキップ（verified_traces.jsonl 未配置のため Stage 2 GRPO へ進みます）")
"""
        ),
        _code(
            """
#@title 6. Stage 2: GRPO 強化学習（検証可能報酬でオリジナル重みを鍛える）
from trl import GRPOConfig, GRPOTrainer

FastLanguageModel.for_training(model)
grpo_trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[format_reward, correctness_reward],
    train_dataset=train_grpo_ds,
    args=GRPOConfig(
        output_dir="outputs/stage2_grpo",
        learning_rate=5e-6,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_generations=4,
        max_prompt_length=512,
        max_completion_length=512,
        max_steps=GRPO_STEPS,
        logging_steps=10,
        bf16=torch.cuda.is_bf16_supported(),
        report_to="none",
    ),
)
grpo_trainer.train()
score_final = eval_score(f"Stage 2: {CUSTOM_MODEL_TAG} (Final)")
"""
        ),
        _code(
            """
#@title 7. Stage 3: オリジナル重み書き出し（LoRA + マージ済み GGUF）・自動ダウンロード・ランタイム停止
import time, zipfile

export_dir = Path(f"outputs/{CUSTOM_MODEL_TAG}")
export_dir.mkdir(parents=True, exist_ok=True)

report = {
    "custom_model": CUSTOM_MODEL_TAG,
    "seed_model": MODEL_NAME,
    "sft_traces": len(sft_records),
    "grpo_steps": GRPO_STEPS,
    "eval_total": len(eval_grpo_ds),
    "score_seed_base": score_base,
    "score_after_sft": score_sft,
    "score_final_grpo": score_final,
}
print("\\n=== 自己進化パイプライン 最終結果 ===")
print(json.dumps(report, ensure_ascii=False, indent=2))
(export_dir / "evolve_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

model.save_pretrained(str(export_dir / "lora_adapter"))
tokenizer.save_pretrained(str(export_dir / "lora_adapter"))

if EXPORT_GGUF:
    print(f"オリジナル重みをマージして GGUF ({GGUF_QUANT}) へ書き出し中...")
    model.save_pretrained_gguf(str(export_dir / "gguf"), tokenizer, quantization_method=GGUF_QUANT)

zip_path = Path(f"/content/{CUSTOM_MODEL_TAG}_results.zip")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(export_dir.rglob("*")):
        if p.is_file():
            zf.write(p, arcname=p.relative_to(export_dir).as_posix())

print(f"完成アーカイブ: {zip_path} ({zip_path.stat().st_size / (1024*1024):.1f} MiB)")

from google.colab import files
files.download(str(zip_path))

if AUTO_DISCONNECT:
    print("ダウンロード完了のため 60 秒待機後にランタイムを自動停止します（CU 浪費防止）...")
    time.sleep(60)
    from google.colab import runtime
    runtime.unassign()
"""
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    out = COLAB_DIR / "self_evolve_colab.ipynb"
    out.write_text(json.dumps(build_self_evolve_notebook(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Self-Evolve Colab Kit] 生成完了: {out}")


if __name__ == "__main__":
    main()
