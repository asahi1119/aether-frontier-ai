"""v6.6 切り分け: 35B 単体を Critic 無し・思考枠拡大で解かせ、失敗原因が「思考切れ」か「Critic」かを分離する.

隠しテストは生成後の採点にだけ使う（モデルへは一切渡さない）。llama-server の並列スロットで同時生成する。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mini_llm.frontier.council import CODE_SOLVER_SYS, detect_local_35b_moe_gguf
from mini_llm.frontier.sandbox import extract_python_blocks
from mini_llm.surgery.bench_opus_tier import OPUS_HARD_TASKS, grade_opus_task

HARD4 = ["opus_algo_regex_nfa", "opus_swe_cron_next", "opus_swe_sql_where", "opus_swe_unified_patch"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=",".join(HARD4))
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--modes", default="think,nothink")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--n-cpu-moe", type=int, default=30)
    ap.add_argument("--port", type=int, default=8137)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    root = Path.cwd()
    exe = root / "tools/llama-cpp/llama-server.exe"
    ctx = (a.max_tokens + 1536) * a.parallel
    log = open(Path(a.out).with_suffix(".server.log"), "wb")
    proc = subprocess.Popen(
        [str(exe), "-m", str(detect_local_35b_moe_gguf(root)), "-ngl", "99", "-c", str(ctx), "-np", str(a.parallel),
         "-b", "512", "-ub", "256", "-fa", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--cache-ram", "0",
         "--n-cpu-moe", str(a.n_cpu_moe), "--host", "127.0.0.1", "--port", str(a.port), "--jinja"],
        stdout=log, stderr=subprocess.STDOUT, cwd=str(exe.parent))
    base = f"http://127.0.0.1:{a.port}"
    rows: list[dict] = []
    lock = threading.Lock()
    tasks = {t["id"]: t for t in OPUS_HARD_TASKS}
    try:
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError("llama-server exited")
            try:
                urllib.request.urlopen(base + "/health", timeout=2)
                break
            except Exception:
                time.sleep(0.5)
        print("server up", flush=True)

        def job(tid: str, seed: int, mode: str) -> None:
            t = tasks[tid]
            body = {"messages": [{"role": "system", "content": CODE_SOLVER_SYS}, {"role": "user", "content": t["prompt"]}],
                    "max_tokens": a.max_tokens if mode == "think" else 6144, "temperature": a.temp, "top_p": 0.95,
                    "seed": seed, "chat_template_kwargs": {"enable_thinking": mode == "think"}}
            req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            t0 = time.perf_counter()
            d = json.loads(urllib.request.urlopen(req, timeout=3600).read())
            ch = d["choices"][0]
            content = ch["message"].get("content") or ""
            blks = extract_python_blocks(content)
            code = blks[-1] if blks else ""
            ok = bool(code) and grade_opus_task(t, f"```python\n{code}\n```")
            row = {"id": tid, "seed": seed, "mode": mode, "tokens": d["usage"]["completion_tokens"],
                   "finish": ch["finish_reason"], "has_code": bool(code), "passed": ok,
                   "s": round(time.perf_counter() - t0, 1), "code": code}
            with lock:
                rows.append(row)
                Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
                print({k: v for k, v in row.items() if k != "code"}, flush=True)

        with ThreadPoolExecutor(a.parallel) as ex:
            fs = [ex.submit(job, i, int(s), m) for m in a.modes.split(",") for s in a.seeds.split(",") for i in a.ids.split(",")]
            for f in fs:
                f.result()
    finally:
        proc.kill()
        proc.wait()
    print("PROBE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
