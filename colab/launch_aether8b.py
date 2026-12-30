"""Colab L4/A100 空き枠を取得して Aether-8B-v1 学習ジョブを自動起動するランチャー."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SESSION = "aether8b"
COLAB_CMD = ["uvx", "--offline", "--from", "google-colab-cli", "colab"]
ENV = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


def run_colab(args: list[str], timeout_s: int = 240) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            COLAB_CMD + args,
            cwd=str(ROOT),
            env=ENV,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        return proc.returncode, out
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or "") + (exc.stderr or "") if isinstance(exc.stdout, str) else ""
        return 124, out + "\n[TIMEOUT]"


def main() -> int:
    # まず L4 と A100 を交互にリトライ（T4 は遅いため使わない）
    gpus = ["L4", "A100"]
    acquired_gpu = None
    for attempt in range(1, 13):
        gpu = gpus[(attempt - 1) % len(gpus)]
        print(f"[{time.strftime('%H:%M:%S')}] Attempt {attempt}/12: colab new -s {SESSION} --gpu {gpu}", flush=True)
        rc, out = run_colab(["new", "-s", SESSION, "--gpu", gpu], timeout_s=240)
        tail = " | ".join(line.strip() for line in out.splitlines()[-3:] if line.strip())
        print(f"  rc={rc} | {tail}", flush=True)
        if rc == 0 and "READY" in out:
            acquired_gpu = gpu
            break
        # 念のため途中で作られたセッションがないか確認
        rc_s, out_s = run_colab(["sessions"], timeout_s=30)
        if SESSION in out_s:
            print(f"[{time.strftime('%H:%M:%S')}] Session '{SESSION}' appeared in colab sessions!", flush=True)
            acquired_gpu = gpu
            break
        time.sleep(15)

    if not acquired_gpu:
        print("FAILED: Could not allocate Colab L4/A100 after 12 attempts.", flush=True)
        return 1

    print(f"[{time.strftime('%H:%M:%S')}] Acquired Colab {acquired_gpu}! Uploading job files...", flush=True)
    uploads = [
        ("data/distill/verified_traces.jsonl", "/content/verified_traces.jsonl"),
        ("colab/aether8b_job.py", "/content/aether8b_job.py"),
        ("colab/start_aether8b.py", "/content/start_aether8b.py"),
        ("colab/poll_aether8b.py", "/content/poll_aether8b.py"),
    ]
    for local_p, remote_p in uploads:
        rc, out = run_colab(["upload", "-s", SESSION, local_p, remote_p], timeout_s=180)
        print(f"  upload {local_p} -> {remote_p}: rc={rc}", flush=True)
        if rc != 0:
            print(out, flush=True)
            return 2

    print(f"[{time.strftime('%H:%M:%S')}] Launching background job via start_aether8b.py...", flush=True)
    rc, out = run_colab(["exec", "-s", SESSION, "-f", "colab/start_aether8b.py", "--timeout", "90"], timeout_s=120)
    print(out.strip(), flush=True)
    if rc != 0 or "STARTED pid=" not in out:
        print("FAILED to start remote job!", flush=True)
        return 3

    print(f"LAUNCHED_OK gpu={acquired_gpu}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
