"""Colab L4 (24GB) 確保 → Aether-Qwen3.5-9B-v5-ScaleRLVR → 回収 → ACK送信 → 確実 stop まで全自動実行."""

from __future__ import annotations

import os
import subprocess
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "checkpoints" / "Aether-Qwen3.5-9B-v5-Scale"
SESSION = "aether_v5"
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
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "[TIMEOUT]"


def stop_session() -> None:
    print(f"[{time.strftime('%H:%M:%S')}] Stopping Colab session '{SESSION}'...", flush=True)
    rc, out = run_colab(["stop", "-s", SESSION], timeout_s=60)
    print(f"  stop rc={rc} | {out.strip()}", flush=True)
    _, usage = run_colab(["usage"], timeout_s=30)
    print(usage.strip(), flush=True)


def main() -> int:
    acquired = False
    for attempt in range(1, 10):
        print(f"[{time.strftime('%H:%M:%S')}] Attempt {attempt}/9: colab new -s {SESSION} --gpu L4", flush=True)
        rc, out = run_colab(["new", "-s", SESSION, "--gpu", "L4"], timeout_s=240)
        tail = " | ".join(l.strip() for l in out.splitlines()[-2:] if l.strip())
        print(f"  rc={rc} | {tail}", flush=True)
        if rc == 0 and "READY" in out:
            acquired = True
            break
        time.sleep(20)

    if not acquired:
        print("FAILED: Could not allocate Colab L4.", flush=True)
        return 1

    try:
        print(f"[{time.strftime('%H:%M:%S')}] Acquired Colab L4! Uploading job files...", flush=True)
        for lp, rp in [
            ("colab/aether_v5_scale_job.py", "/content/aether_v5_scale_job.py"),
            ("colab/start_aether_v5_scale.py", "/content/start_aether_v5_scale.py"),
            ("colab/poll_aether8b.py", "/content/poll_aether8b.py"),
        ]:
            rc, out = run_colab(["upload", "-s", SESSION, lp, rp], timeout_s=180)
            print(f"  upload {lp} -> {rp}: rc={rc}", flush=True)
            if rc != 0:
                print(out, flush=True)
                return 2

        rc, out = run_colab(["exec", "-s", SESSION, "-f", "colab/start_aether_v5_scale.py", "--timeout", "90"], timeout_s=120)
        print(out.strip(), flush=True)
        if rc != 0 or "STARTED pid=" not in out:
            print("FAILED to launch remote job.", flush=True)
            return 3

        print(f"[{time.strftime('%H:%M:%S')}] LAUNCHED_OK gpu=L4 (45m hard cap + VM auto-shutdown). Polling every 60s...", flush=True)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        poll_fails = 0
        while True:
            time.sleep(60)
            rc_p, out_p = run_colab(["exec", "-s", SESSION, "-f", "colab/poll_aether8b.py", "--timeout", "60"], timeout_s=120)
            if rc_p != 0:
                poll_fails += 1
                print(f"[{time.strftime('%H:%M:%S')}] Poll warning ({poll_fails}/8): rc={rc_p}", flush=True)
                if poll_fails >= 8:
                    return 4
                continue
            poll_fails = 0
            lines = [l for l in out_p.splitlines() if l.strip()]
            print(f"[{time.strftime('%H:%M:%S')}] " + " | ".join(lines[-4:]), flush=True)

            if "ALL DONE" in out_p:
                print(f"[{time.strftime('%H:%M:%S')}] Job finished! Downloading zip & log...", flush=True)
                run_colab(["download", "-s", SESSION, "/content/run.log", str(OUT_DIR / "run.log")], timeout_s=120)
                zip_local = OUT_DIR / "aether_v5_scale_report.zip"
                rc_z, out_z = run_colab(
                    ["download", "-s", SESSION, "/content/aether_v5_scale_report.zip", str(zip_local)],
                    timeout_s=360,
                )
                print(f"  download zip rc={rc_z} | {out_z.strip()}", flush=True)
                # VM へ回収完了 ACK を送る
                run_colab(["exec", "-s", SESSION, "-c", "open('/content/DOWNLOAD_ACK','w').write('ok')"], timeout_s=30)
                if zip_local.is_file():
                    with zipfile.ZipFile(zip_local, "r") as zf:
                        zf.extractall(OUT_DIR)
                    print(f"[{time.strftime('%H:%M:%S')}] Extracted all checkpoints to {OUT_DIR}", flush=True)
                return 0

            if "JOB FAILED" in out_p or "alive=False" in out_p:
                run_colab(["download", "-s", SESSION, "/content/run.log", str(OUT_DIR / "run.log")], timeout_s=120)
                print(f"[{time.strftime('%H:%M:%S')}] Remote job ended abnormally.", flush=True)
                return 5
    finally:
        stop_session()


if __name__ == "__main__":
    raise SystemExit(main())
