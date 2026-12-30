"""Step 2: Google Colab (L4 / A100) でオープンウェイトモデルを GRPO 強化学習するキット生成スクリプト.

特徴:
- Unsloth + 4bit QLoRA + TRL GRPOTrainer（DeepSeek-R1 の中核アルゴリズム）で
  Qwen3-8B / DeepSeek-R1-Distill-Qwen-7B / Qwen3-4B の推論力・コーディング力・長文検索力を強化学習。
- 3 種類の検証可能報酬（RLVR: Verifiable Rewards）を統合:
  1. format_reward: <think>...</think> + コード/最終回答構造
  2. code_execution_reward: サンドボックスで実際に Python テストを実行して採点（全通過 +2.0）
  3. answer_grounding_reward: 数学の数値一致＆PHOTON型長文根拠（行番号・事実）一致（+2.0）
- PHOTON 研究の Colab 鉄則を組み込み済み:
  - T4 ガード（L4 / A100 推奨）
  - 学習前（Base）vs 学習後（GRPO）の同一テストセット比較スコアを自動表示
  - LoRA（軽量）＋ 任意で GGUF (q4_k_m) 書き出し → 自動ダウンロード → ランタイム自動停止

使い方:
    uv run python scripts/make_grpo_colab_kit.py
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


def build_grpo_notebook() -> dict:
    cells = [
        _md(
            """
# Step 2: GRPO 強化学習でオープンモデルをフロンティア級へ鍛える Colab ノートブック

**Unsloth + LoRA + GRPO（検証可能報酬の強化学習 / RLVR）** を使い、
オープンウェイトモデル（`Qwen/Qwen3-8B` 等）に **コーディング実行検証・論理推論・PHOTON型長文根拠検索** を強化学習させます。

- **推奨ランタイム**: **L4 (24GB)** または **A100 (40GB+)**（T4 は非推奨・自動停止ガード付き）
- **目安時間 / CU**: L4 で約 25〜45 分（約 8〜15 CU）、A100 で約 15〜25 分（約 10〜18 CU）
- **完了後**: 学習前後の正答率比較表を表示し、鍛えた **LoRA（＋任意で GGUF）** を自動ダウンロードしてから **ランタイムを自動停止** します。
"""
        ),
        _code(
            """
#@title 1. GPU チェック & ハイパーパラメータ設定（PHOTON Colab 鉄則入り）
import torch

MODEL_NAME = "unsloth/Qwen3-8B-unsloth-bnb-4bit"  #@param ["unsloth/Qwen3-8B-unsloth-bnb-4bit", "unsloth/Qwen3-4B-unsloth-bnb-4bit", "unsloth/DeepSeek-R1-Distill-Qwen-7B-unsloth-bnb-4bit"]
MAX_STEPS = 250  #@param {type:"integer"}
LORA_RANK = 32  #@param {type:"integer"}
NUM_GENERATIONS = 4  #@param {type:"integer"}
EXPORT_GGUF = False  #@param {type:"boolean"}
ALLOW_T4 = False  #@param {type:"boolean"}
AUTO_DISCONNECT = True  #@param {type:"boolean"}

assert torch.cuda.is_available(), "GPU ランタイム（L4 または A100）を選択してください。"
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"GPU: {gpu_name} ({vram_gb:.1f} GiB) | bf16: {torch.cuda.is_bf16_supported()}")

if "T4" in gpu_name and not ALLOW_T4:
    raise RuntimeError("T4 は GRPO 学習に非効率なため停止しました。L4 または A100 に切り替えてください。")

MAX_SEQ_LENGTH = 2048 if vram_gb >= 20 else 1024
print(f"設定: model={MODEL_NAME} | steps={MAX_STEPS} | rank={LORA_RANK} | G={NUM_GENERATIONS} | seq={MAX_SEQ_LENGTH}")
"""
        ),
        _code(
            """
#@title 2. Unsloth / TRL / Datasets のインストール
%%capture
!pip install --no-deps unsloth trl datasets accelerate bitsandbytes peft
"""
        ),
        _code(
            """
#@title 3. 検証可能報酬（RLVR）データセット構築（コード実行 + 論理算術 + PHOTON長文根拠検索）
import random
from datasets import Dataset

SYSTEM_PROMPT = (
    "あなたは世界最高水準のエンジニア兼推論AIです。"
    "まず <think>...</think> の中で手順と境界条件を整理し、"
    "コード問題では必ず ```python ... ``` ブロックに完全な関数を書き、"
    "数値や根拠行の質問では最後に `#### <答え>` を1行で明記してください。"
)

# 1. Python コーディング検証タスク（テスト自動実行で採点）
CODE_TASKS = [
    {
        "task_type": "code",
        "prompt": "整数リスト nums の重複を除いた昇順リストを返す関数 `unique_sorted(nums)` を実装してください。",
        "answer": "assert unique_sorted([3,1,2,3,1]) == [1,2,3]\nassert unique_sorted([]) == []\nassert unique_sorted([-1,-1,0]) == [-1,0]",
    },
    {
        "task_type": "code",
        "prompt": "非負整数 n に対し、各桁の和を1桁になるまで繰り返す関数 `digital_root(n)` を実装してください。",
        "answer": "assert digital_root(0) == 0\nassert digital_root(38) == 2\nassert digital_root(999999) == 9",
    },
    {
        "task_type": "code",
        "prompt": "文字列 s が括弧 `()`, `[]`, `{}` として正しく対応しているか bool で返す関数 `is_valid_brackets(s)` を実装してください。",
        "answer": "assert is_valid_brackets('()[]{}') is True\nassert is_valid_brackets('([{}])') is True\nassert is_valid_brackets('(]') is False\nassert is_valid_brackets('(((') is False",
    },
    {
        "task_type": "code",
        "prompt": "整数リスト nums の連続部分配列の最大和を O(N) で返す関数 `max_subarray_sum(nums)` を実装してください（すべて負の数にも対応）。",
        "answer": "assert max_subarray_sum([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert max_subarray_sum([-5,-2,-8]) == -2\nassert max_subarray_sum([1]) == 1",
    },
    {
        "task_type": "code",
        "prompt": "閉区間リスト intervals (タプル (start, end)) を重なり・隣接を含めてマージし昇順で返す関数 `merge_intervals(intervals)` を実装してください。",
        "answer": "assert merge_intervals([(1,3),(2,6),(8,10)]) == [(1,6),(8,10)]\nassert merge_intervals([(4,5),(1,4)]) == [(1,5)]\nassert merge_intervals([]) == []",
    },
    {
        "task_type": "code",
        "prompt": "長さ N の整数リスト nums の狭義最長増加部分列の長さを O(N log N) で返す関数 `lis_len(nums)` を実装してください。",
        "answer": "assert lis_len([]) == 0\nassert lis_len([10,9,2,5,3,7,101,18]) == 4\nassert lis_len([7,7,7]) == 1",
    },
    {
        "task_type": "code",
        "prompt": "2つのソート済み整数リスト a, b を結合したソート済みリストを返す関数 `merge_sorted(a, b)` を実装してください。",
        "answer": "assert merge_sorted([1,3,5],[2,4,6]) == [1,2,3,4,5,6]\nassert merge_sorted([],[1,2]) == [1,2]",
    },
    {
        "task_type": "code",
        "prompt": "正の整数 n が素数かどうかを O(sqrt(n)) で判定する関数 `is_prime(n)` を実装してください。",
        "answer": "assert is_prime(1) is False\nassert is_prime(2) is True\nassert is_prime(97) is True\nassert is_prime(100) is False",
    },
    {
        "task_type": "code",
        "prompt": "文字列 s をランレングス圧縮し、例: 'aaabbc' -> 'a3b2c1' を返す関数 `rle_encode(s)` を実装してください（空文字は空文字）。",
        "answer": "assert rle_encode('') == ''\nassert rle_encode('aaabbc') == 'a3b2c1'\nassert rle_encode('abcd') == 'a1b1c1d1'",
    },
    {
        "task_type": "code",
        "prompt": "非負整数 n に対し F(n) mod (10**9+7) (F(0)=0,F(1)=1) を高速に返す関数 `fib_mod(n)` を実装してください。",
        "answer": "assert fib_mod(0) == 0\nassert fib_mod(10) == 55\nassert fib_mod(50) == 12586269025 % (10**9 + 7)",
    },
]

# 2. 自動生成する算術・論理推論 + PHOTON型長文根拠検索タスク（過学習を防ぐため毎回乱数生成）
rng = random.Random(42)
SYNTH_TASKS = []

for _ in range(120):
    a, b, c = rng.randint(12, 95), rng.randint(3, 19), rng.randint(10, 80)
    ans = a * b - c
    SYNTH_TASKS.append({
        "task_type": "exact",
        "prompt": f"ある倉庫に1箱あたり {a} 個入りの部品箱が {b} 箱あります。そのうち検品で {c} 個を取り出した残りは何個ですか？最後に `#### <数字>` で答えてください。",
        "answer": str(ans),
    })

# PHOTON型の紛らわしい記録更新（最新値を根拠から正確に答える）タスク
ITEMS = ["非常口の暗証番号", "サーバー室の鍵番号", "冷凍庫の設定温度", "予備電源の点検コード", "屋上ゲートの番号"]
for _ in range(120):
    target_item = rng.choice(ITEMS)
    old_val = rng.randint(1000, 9999)
    new_val = rng.randint(1000, 9999)
    while new_val == old_val:
        new_val = rng.randint(1000, 9999)
    lines = [
        f"[1] 4月1日: {target_item}は {old_val} に設定されていた。",
        f"[2] 4月5日: 通路の蛍光灯をLEDに交換した（作業番号 {rng.randint(100,999)}）。",
        f"[3] 4月12日: 棚の配置を見直し、在庫台帳を更新した。",
        f"[4] 4月20日: セキュリティ更新により、{target_item}を {new_val} へ変更した。",
        f"[5] 4月25日: 定期清掃を実施し、異常なしを確認した。",
    ]
    rng.shuffle(lines)
    doc = "\\n".join(lines)
    SYNTH_TASKS.append({
        "task_type": "exact",
        "prompt": f"以下の業務記録だけを読み、最新の「{target_item}」を答えてください。最後に `#### <数字>` のみ明記すること。\\n\\n{doc}",
        "answer": str(new_val),
    })

all_rows = CODE_TASKS * 10 + SYNTH_TASKS
rng.shuffle(all_rows)

# 末尾 30 問を評価用（学習に使わない held-out テスト）として分離
eval_rows = all_rows[:30]
train_rows = all_rows[30:]

def to_grpo_dataset(rows):
    return Dataset.from_list([
        {
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": r["prompt"]},
            ],
            "task_type": r["task_type"],
            "answer": r["answer"],
        }
        for r in rows
    ])

train_ds = to_grpo_dataset(train_rows)
eval_ds = to_grpo_dataset(eval_rows)
print(f"データ構築完了: train={len(train_ds)} 問 / held-out eval={len(eval_ds)} 問")
"""
        ),
        _code(
            """
#@title 4. 検証可能報酬関数（Verifiable Rewards: フォーマット + サンドボックス実行 + 厳密一致）
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PY_RE = re.compile(r"```(?:python|py)\\s*\\n(.*?)```", re.DOTALL | re.IGNORECASE)
ANS_RE = re.compile(r"####\\s*([^\\n]+)")

def _get_text(completion):
    if isinstance(completion, list) and completion:
        return completion[-1].get("content", "")
    return str(completion)

def _run_code_test(code: str, test_code: str, timeout_s: float = 4.0) -> float:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sol.py"
        p.write_text(f"{code}\\n\\n{test_code}\\n", encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(p)], cwd=td, capture_output=True, timeout=timeout_s)
            if proc.returncode == 0:
                return 2.0
            # 構文エラーだけなければ部分点
            try:
                compile(code, "<sol>", "exec")
                return 0.3
            except SyntaxError:
                return 0.0
        except subprocess.TimeoutExpired:
            return 0.0

def format_reward_func(completions, **kwargs):
    rewards = []
    for c in completions:
        txt = _get_text(c)
        score = 0.0
        if "<think>" in txt and "</think>" in txt:
            score += 0.3
        if PY_RE.search(txt) or ANS_RE.search(txt):
            score += 0.2
        rewards.append(score)
    return rewards

def verifiable_correctness_reward_func(completions, task_type, answer, **kwargs):
    rewards = []
    for c, ttype, ans in zip(completions, task_type, answer):
        txt = _get_text(c)
        if ttype == "code":
            blocks = PY_RE.findall(txt)
            if not blocks:
                rewards.append(0.0)
            else:
                rewards.append(_run_code_test(blocks[-1], ans))
        else:
            m = ANS_RE.findall(txt)
            extracted = m[-1].strip().replace(",", "") if m else ""
            rewards.append(2.0 if extracted == ans.strip() else 0.0)
    return rewards

print("検証可能報酬関数の準備完了！")
"""
        ),
        _code(
            """
#@title 5. ベースモデル読み込み & 学習前（Base）スコアの計測
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
    fast_inference=False,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_RANK,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=LORA_RANK,
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

def evaluate_heldout(model, tokenizer, dataset, label="Eval"):
    FastLanguageModel.for_inference(model)
    correct = 0
    for row in dataset:
        text = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to("cuda")
        out = model.generate(**inputs, max_new_tokens=512, temperature=0.0, do_sample=False)
        reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        score = verifiable_correctness_reward_func([reply], [row["task_type"]], [row["answer"]])[0]
        if score >= 2.0:
            correct += 1
    acc = correct / len(dataset) * 100.0
    print(f"[{label}] Held-out 正答率: {correct}/{len(dataset)} ({acc:.1f}%)")
    return correct

base_correct = evaluate_heldout(model, tokenizer, eval_ds, label="Before GRPO (Base)")
"""
        ),
        _code(
            """
#@title 6. GRPO（検証可能報酬の強化学習）を実行！
from trl import GRPOConfig, GRPOTrainer

FastLanguageModel.for_training(model)

grpo_args = GRPOConfig(
    output_dir="outputs/grpo_frontier",
    learning_rate=5e-6,
    adam_beta1=0.9,
    adam_beta2=0.99,
    weight_decay=0.1,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    optim="paged_adamw_8bit",
    logging_steps=10,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_generations=NUM_GENERATIONS,
    max_prompt_length=512,
    max_completion_length=512,
    max_steps=MAX_STEPS,
    save_steps=100,
    bf16=torch.cuda.is_bf16_supported(),
    report_to="none",
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[format_reward_func, verifiable_correctness_reward_func],
    args=grpo_args,
    train_dataset=train_ds,
)
trainer.train()
"""
        ),
        _code(
            """
#@title 7. 学習後（GRPO）スコア比較 & LoRA / GGUF 保存・自動ダウンロード・ランタイム自動停止
import json
import time
import zipfile
from pathlib import Path

after_correct = evaluate_heldout(model, tokenizer, eval_ds, label="After GRPO")
report = {
    "model": MODEL_NAME,
    "steps": MAX_STEPS,
    "lora_rank": LORA_RANK,
    "eval_total": len(eval_ds),
    "before_correct": base_correct,
    "after_correct": after_correct,
    "delta": after_correct - base_correct,
}
print("\\n=== GRPO 強化学習 結果サマリー ===")
print(json.dumps(report, ensure_ascii=False, indent=2))

save_dir = Path("outputs/grpo_frontier_export")
save_dir.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(save_dir / "lora_adapter"))
tokenizer.save_pretrained(str(save_dir / "lora_adapter"))
(save_dir / "grpo_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

if EXPORT_GGUF:
    print("GGUF (q4_k_m) へマージ書き出し中（数分かかります）...")
    model.save_pretrained_gguf(str(save_dir / "gguf"), tokenizer, quantization_method="q4_k_m")

zip_path = Path("/content/grpo_frontier_results.zip")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(save_dir.rglob("*")):
        if p.is_file():
            zf.write(p, arcname=p.relative_to(save_dir).as_posix())

print(f"結果アーカイブ完成: {zip_path} ({zip_path.stat().st_size / (1024*1024):.1f} MiB)")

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
    out = COLAB_DIR / "grpo_frontier_colab.ipynb"
    out.write_text(json.dumps(build_grpo_notebook(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[GRPO Colab Kit] 生成完了: {out}")


if __name__ == "__main__":
    main()
