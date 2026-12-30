"""Colab (L4 / A100) で Qwen3-4B / 8B を分解・冗長層切除・Titans 外科移植・回復蒸留するノートブック生成."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = ROOT / "colab"


def _md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in src.strip().splitlines()]}


def _code(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in src.strip().splitlines()],
    }


def build_surgery_notebook() -> dict:
    cells = [
        _md(
            """
# Qwen3 分解・冗長層切除・自作 Titans 外科移植（Aether-Qwen-Titans）Colab ノートブック

`Qwen3-4B` または `Qwen3-8B` の全層を分解して重要度（Block Influence）を計測し、
冗長層を外科切除したうえで、自作の **Titans `NeuralMemory`（推論時重み学習層）** を直接移植して回復学習します。

- **推奨ランタイム**: **L4 (24GB)** または **A100 (40GB+)**（T4 停止ガード付き）
- **手順**: `colab/mini_llm_src.zip`（および任意で `data/distill/verified_traces.jsonl`）をアップロードして全セル実行するだけ！
"""
        ),
        _code(
            """
#@title 1. GPU チェック & 手術パラメータ設定
import torch

SOURCE_MODEL = "Qwen/Qwen3-4B"  #@param ["Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3-1.7B"]
DROP_LAYERS = 6  #@param {type:"integer"}
GRAFT_EVERY = 4  #@param {type:"integer"}
HEAL_STEPS = 120  #@param {type:"integer"}
ALLOW_T4 = False  #@param {type:"boolean"}
AUTO_DISCONNECT = True  #@param {type:"boolean"}

assert torch.cuda.is_available(), "L4 または A100 ランタイムを選択してください。"
gpu_name = torch.cuda.get_device_name(0)
print(f"GPU: {gpu_name} | bf16: {torch.cuda.is_bf16_supported()}")
if "T4" in gpu_name and not ALLOW_T4:
    raise RuntimeError("T4 は遅いため停止しました。L4 または A100 に切り替えてください。")
"""
        ),
        _code(
            """
#@title 2. ソース展開 & 依存導入
import os, shutil, subprocess, zipfile
from pathlib import Path

ZIP_PATH = Path("/content/mini_llm_src.zip")
WORK_DIR = Path("/content/mini_llm_surgery_work")
if not ZIP_PATH.exists():
    from google.colab import files
    uploaded = files.upload()
    first = next(iter(uploaded.keys()))
    if Path(first).resolve() != ZIP_PATH:
        shutil.move(first, ZIP_PATH)

if WORK_DIR.exists():
    shutil.rmtree(WORK_DIR)
WORK_DIR.mkdir(parents=True)
with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    zf.extractall(WORK_DIR)

os.chdir(WORK_DIR)
subprocess.run(["pip", "install", "-q", "transformers>=4.51.0", "accelerate>=1.0.0", "safetensors>=0.4.0"], check=True)
subprocess.run(["pip", "install", "-q", "-e", ".", "--no-deps"], check=True)
if Path("/content/verified_traces.jsonl").exists():
    Path("data/distill").mkdir(parents=True, exist_ok=True)
    shutil.copy("/content/verified_traces.jsonl", "data/distill/verified_traces.jsonl")
print("準備完了！")
"""
        ),
        _code(
            """
#@title 3. Qwen3 分解 → 層重要度解析 → 冗長層切除 → Titans 外科移植 → 回復学習
import subprocess

OUT_DIR = "checkpoints/aether_qwen_titans_colab"
cmd = [
    "mini-llm-surgery",
    "--model", SOURCE_MODEL,
    "--out-dir", OUT_DIR,
    "--drop-layers", str(DROP_LAYERS),
    "--graft-every", str(GRAFT_EVERY),
    "--heal-steps", str(HEAL_STEPS),
]
subprocess.run(cmd, check=True)
"""
        ),
        _code(
            """
#@title 4. 改造モデルを自動アーカイブ・ダウンロード & ランタイム自動停止
import time, zipfile
from pathlib import Path

out_dir = Path("checkpoints/aether_qwen_titans_colab")
zip_path = Path("/content/aether_qwen_titans_results.zip")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            zf.write(p, arcname=str(p))

print(f"完了: {zip_path} ({zip_path.stat().st_size / (1024*1024):.1f} MiB)")
from google.colab import files
files.download(str(zip_path))

if AUTO_DISCONNECT:
    print("60秒待機後にランタイムを自動停止します...")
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
    out = COLAB_DIR / "qwen_surgery_colab.ipynb"
    out.write_text(json.dumps(build_surgery_notebook(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Surgery Colab Kit] 生成完了: {out}")


if __name__ == "__main__":
    main()
