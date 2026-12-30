"""torch を読み込まずに GGUF 系スクリプトを起動するランチャ（コミットメモリ節約用）.

使い方: python src/mini_llm/surgery/_light_run.py <module> [args...]
GGUF 推論 (llama-server) とサンドボックス採点だけのスクリプトに torch は不要なので、
torch をスタブ化し、重い __init__ を持つパッケージは __path__ だけの空モジュールに差し替える。
"""
import runpy
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

SRC = Path(__file__).resolve().parents[2]
sys.path[0] = str(SRC)
for name in ("mini_llm", "mini_llm.frontier", "mini_llm.surgery"):
    mod = types.ModuleType(name)
    mod.__path__ = [str(SRC / name.replace(".", "/"))]
    sys.modules[name] = mod
for name in ("torch", "mini_llm.chat", "mini_llm.kv_cache", "mini_llm.model", "mini_llm.tokenizer"):
    sys.modules[name] = MagicMock()

if __name__ == "__main__":
    target = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_module(target, run_name="__main__")
