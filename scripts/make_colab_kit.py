"""Google Colab（L4 / A100）で MiniLLM 本格学習＆5技術ハイブリッド実験を行うキット生成スクリプト.

PHOTON 研究で得られた Colab 運用の教訓をすべて組み込んでいます:
- T4 は bf16 が遅いためデフォルトで警告停止し、L4 / A100 を推奨
- Google Drive マウント不具合に依存しない、単一 zip アップロード＆完了時自動ダウンロード設計
- 途中再開用 resume.pt の定期保存 + 軽量 bf16 チェックポイント保存
- 完了時の自動ランタイム解放（CU の無駄消費を防止）

使い方:
    uv run python scripts/make_colab_kit.py
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = ROOT / "colab"


def _md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def _code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def build_notebook() -> dict:
    cells = [
        _md_cell(
            """
# 自作AI MiniLLM（PHOTON × Titans × Doc-to-LoRA × Theta）Colab 本格学習ノートブック

- **推奨ランタイム**: **L4 GPU (24GB)** または **A100 GPU (40GB+)**（T4 は bf16 が遅いため非推奨）
- **目安時間 / CU**: L4 で約 15〜25 分（約 5〜8 CU）、A100 で約 8〜15 分（約 6〜10 CU）
- **手順**:
  1. 右上のランタイム設定で **L4** または **A100** を選択
  2. 左のファイル欄に `mini_llm_src.zip` をアップロード（またはセル2のダイアログから選択）
  3. **「ランタイム → すべてのセルを実行」** を押すだけ！
  4. 学習とハイブリッド実験が終わると、結果 `mini_llm_colab_results.zip` が自動ダウンロードされ、ランタイムが自動停止します。
"""
        ),
        _code_cell(
            """
#@title 1. GPU チェック & T4 ガード（PHOTON研究の教訓）
import os
import torch

ALLOW_T4 = False  #@param {type:"boolean"}
AUTO_DISCONNECT = True  #@param {type:"boolean"}
STEPS = 3000  #@param {type:"integer"}
VOCAB_SIZE = 4096  #@param {type:"integer"}

assert torch.cuda.is_available(), "GPU ランタイムが選択されていません。ランタイム → ランタイムのタイプを変更 から L4 または A100 を選んでください。"

gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"検出GPU: {gpu_name} ({vram_gb:.1f} GiB) | bf16対応: {torch.cuda.is_bf16_supported()}")

if "T4" in gpu_name and not ALLOW_T4:
    raise RuntimeError(
        "T4 GPU が割り当てられました。T4 は bf16 が遅く学習効率が悪いため、L4 または A100 へ切り替えてください。"
        "（テスト目的で強行する場合のみ ALLOW_T4=True にしてください）"
    )

# GPU に応じて最適な学習パラメータを自動設定
if "A100" in gpu_name or vram_gb >= 35:
    PRESET = "large"
    CONTEXT_LENGTH = 1024
    BATCH_SIZE = 32
    GRAD_ACCUM = 2
elif "L4" in gpu_name or vram_gb >= 20:
    PRESET = "large"
    CONTEXT_LENGTH = 1024
    BATCH_SIZE = 16
    GRAD_ACCUM = 4
else:
    PRESET = "medium"
    CONTEXT_LENGTH = 512
    BATCH_SIZE = 16
    GRAD_ACCUM = 2

print(
    f"選択設定: preset={PRESET} | context={CONTEXT_LENGTH} | "
    f"batch={BATCH_SIZE} x accum={GRAD_ACCUM} (実効={BATCH_SIZE * GRAD_ACCUM}) | steps={STEPS}"
)
"""
        ),
        _code_cell(
            """
#@title 2. ソースコード展開 & パッケージ導入（約 2 秒）
import shutil
import subprocess
import zipfile
from pathlib import Path

ZIP_PATH = Path("/content/mini_llm_src.zip")
WORK_DIR = Path("/content/mini_llm_work")

if not ZIP_PATH.exists():
    from google.colab import files
    print("mini_llm_src.zip をアップロードしてください...")
    uploaded = files.upload()
    first_name = next(iter(uploaded.keys()))
    if Path(first_name).resolve() != ZIP_PATH:
        shutil.move(first_name, ZIP_PATH)

if WORK_DIR.exists():
    shutil.rmtree(WORK_DIR)
WORK_DIR.mkdir(parents=True)

with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    zf.extractall(WORK_DIR)

os.chdir(WORK_DIR)
subprocess.run(["pip", "install", "-q", "-e", ".", "--no-deps"], check=True)
subprocess.run(["pytest", "-q"], check=True)
print("セットアップ＆単体テスト完了！")
"""
        ),
        _code_cell(
            """
#@title 3. 青空文庫コーパス（19作品・7作家・約150〜200万文字）を自動取得
import subprocess
from pathlib import Path

subprocess.run(["python", "scripts/download_aozora.py"], check=True)
aozora_txt = Path("data/downloaded/aozora.txt")
print(f"コーパスサイズ: {aozora_txt.stat().st_size / (1024 * 1024):.2f} MiB")
"""
        ),
        _code_cell(
            """
#@title 4. 本格ハイブリッド自作AI（QK-Norm + GQA + Titans）を学習
import subprocess

OUT_DIR = "checkpoints/aozora_large"
cmd = [
    "mini-llm-train",
    "--data", "data/downloaded/aozora.txt",
    "--out-dir", OUT_DIR,
    "--preset", PRESET,
    "--vocab-size", str(VOCAB_SIZE),
    "--context-length", str(CONTEXT_LENGTH),
    "--batch-size", str(BATCH_SIZE),
    "--grad-accum", str(GRAD_ACCUM),
    "--steps", str(STEPS),
    "--lr", "6e-4",
    "--warmup-steps", "150",
    "--eval-interval", "250",
    "--save-every", "500",
    "--save-bf16",
    "--resume",
    "--prompt", "ある晴れた日の午後、",
]
print("実行コマンド:", " ".join(cmd))
subprocess.run(cmd, check=True)
"""
        ),
        _code_cell(
            """
#@title 5. 5技術ハイブリッド一括実測（1024長文 KV量子化 + Titans + 作家別 Doc-to-LoRA + Theta 作家ブレンド）
import subprocess
from pathlib import Path

ckpt = "checkpoints/aozora_large/best.pt"
if not Path(ckpt).exists():
    ckpt = "checkpoints/aozora_large/latest.pt"

cmd = [
    "mini-llm-hybrid",
    "--checkpoint", ckpt,
    "--data", "data/downloaded/aozora.txt",
    "--sections-dir", "data/downloaded/aozora_by_author",
    "--save-bundle", "checkpoints/aozora_large/hybrid_artifacts",
    "--lora-rank", "8",
    "--hyper-steps", "160",
    "--latent-dim", "32",
    "--vae-steps", "200",
    "--prompt", "夜空の下、",
]
print("実行コマンド:", " ".join(cmd))
proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
print(proc.stdout)
if proc.stderr:
    print(proc.stderr)
Path("checkpoints/aozora_large/hybrid_report.txt").write_text(proc.stdout, encoding="utf-8")
print("レポートを checkpoints/aozora_large/hybrid_report.txt に保存しました。")
"""
        ),
        _code_cell(
            """
#@title 6. 成果物の自動アーカイブ・ダウンロード & ランタイム自動停止（CU節約）
import time
import zipfile
from pathlib import Path

RESULT_ZIP = Path("/content/mini_llm_colab_results.zip")
out_dir = Path("checkpoints/aozora_large")

include_files = [
    out_dir / "best.pt",
    out_dir / "latest.pt",
    out_dir / "tokenizer.json",
    out_dir / "metrics.json",
    out_dir / "hybrid_report.txt",
]
artifacts_dir = out_dir / "hybrid_artifacts"
if artifacts_dir.exists():
    include_files.extend(sorted(artifacts_dir.glob("*")))

with zipfile.ZipFile(RESULT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for f in include_files:
        if f.exists() and f.is_file():
            # resume.pt は大きいため除外し、持ち帰り用の軽量ファイルだけ格納
            zf.write(f, arcname=str(f))

size_mb = RESULT_ZIP.stat().st_size / (1024 * 1024)
print(f"結果アーカイブ作成完了: {RESULT_ZIP} ({size_mb:.1f} MiB)")

from google.colab import files
files.download(str(RESULT_ZIP))
print("ダウンロードを開始しました！ブラウザの保存完了を確認してください。")

if AUTO_DISCONNECT:
    print("ダウンロード完了のため 60 秒待機してからランタイムを自動停止します（CU 消費防止）...")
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
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def create_source_zip(zip_path: Path) -> int:
    """Colab へアップロードする軽量ソース一式を作成する."""
    include_globs = [
        "pyproject.toml",
        "README.md",
        "src/**/*.py",
        "scripts/download_aozora.py",
        "tests/**/*.py",
        "data/sample_ja.txt",
    ]
    files_added = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        seen: set[Path] = set()
        for pattern in include_globs:
            for p in sorted(ROOT.glob(pattern)):
                if not p.is_file() or "__pycache__" in p.parts or p in seen:
                    continue
                seen.add(p)
                zf.write(p, arcname=p.relative_to(ROOT).as_posix())
                files_added += 1
    return files_added


def main() -> None:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    nb_path = COLAB_DIR / "mini_llm_colab.ipynb"
    zip_path = COLAB_DIR / "mini_llm_src.zip"

    nb = build_notebook()
    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    count = create_source_zip(zip_path)

    print(f"[Colab Kit] ノートブック生成: {nb_path}")
    print(f"[Colab Kit] ソースパック生成: {zip_path} ({count} ファイル, {zip_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
