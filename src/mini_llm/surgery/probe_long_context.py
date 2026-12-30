"""35B を長文脈 1 スロットで起動し、VRAM・プロンプト処理速度・生成速度を実測する（SWE-bench 実行可否の判断用）."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--n-cpu-moe", type=int, default=28)
    ap.add_argument("--ubatch", type=int, default=2048)
    ap.add_argument("--lengths", default="2000,30000,60000")
    ap.add_argument("--port", type=int, default=8141)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path.cwd()
    exe = root / "tools/llama-cpp/llama-server.exe"
    model = next((root / "checkpoints/Qwen3.6-35B-A3B/gguf").glob("*.gguf"))
    log = open(Path(a.out).with_suffix(".server.log"), "wb")
    p = subprocess.Popen(
        [str(exe), "-m", str(model), "-ngl", "99", "-c", str(a.ctx), "-np", "1", "-b", str(a.ubatch), "-ub", str(a.ubatch),
         "-fa", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--cache-ram", "0", "--n-cpu-moe", str(a.n_cpu_moe),
         "--host", "127.0.0.1", "--port", str(a.port), "--jinja"], stdout=log, stderr=subprocess.STDOUT, cwd=str(exe.parent))
    base = f"http://127.0.0.1:{a.port}"
    src = "\n".join(f.read_text(encoding="utf-8") for f in sorted((root / "src/mini_llm").rglob("*.py")))
    rows = []
    try:
        for _ in range(240):
            if p.poll() is not None:
                raise RuntimeError(f"server exited {p.returncode}")
            try:
                urllib.request.urlopen(base + "/health", timeout=2)
                break
            except Exception:
                time.sleep(0.5)
        vram = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        print("up vram", vram, flush=True)

        def post(path: str, body: dict) -> dict:
            r = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(r, timeout=900).read())

        toks = post("/tokenize", {"content": src})["tokens"]
        while len(toks) < max(map(int, a.lengths.split(","))):
            toks = toks + toks
        for n in map(int, a.lengths.split(",")):
            t = post("/completion", {"prompt": toks[-n:], "n_predict": 100, "ignore_eos": True, "cache_prompt": False, "temperature": 0})["timings"]
            row = {"ctx_tokens": n, "prompt_tok_s": round(t["prompt_per_second"], 1), "gen_tok_s": round(t["predicted_per_second"], 1),
                   "prompt_s": round(t["prompt_ms"] / 1000, 1)}
            rows.append(row)
            print(row, flush=True)
        Path(a.out).write_text(json.dumps({"args": vars(a), "vram": vram, "rows": rows}, indent=1), encoding="utf-8")
    finally:
        p.kill()
        p.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
