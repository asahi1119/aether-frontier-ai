"""Colab Pro GPU (L4 -> A100 -> T4 フォールバック) 確保 -> Aether 4B-v1 & 9B-v6 連続育成 -> 回収 -> 確実 stop."""

from __future__ import annotations

import os
import subprocess
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "checkpoints" / "Aether-v6-Multi"
SESSION = "aether_v6_multi"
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
    acquired_gpu = None
    # L4 (24GB, 高コスパ) を最優先し、503 なら A100 (40GB) を試す
    for gpu in ("L4", "L4", "A100", "L4"):
        print(f"[{time.strftime('%H:%M:%S')}] Trying colab new -s {SESSION} --gpu {gpu} ...", flush=True)
        rc, out = run_colab(["new", "-s", SESSION, "--gpu", gpu], timeout_s=240)
        tail = " | ".join(l.strip() for l in out.splitlines()[-2:] if l.strip())
        print(f"  rc={rc} | {tail}", flush=True)
        if rc == 0 and "READY" in out:
            acquired_gpu = gpu
            break
        time.sleep(10)

    if not acquired_gpu:
        print("UNAVAILABLE: Colab Pro L4/A100 could not be allocated (0 CU spent).", flush=True)
        return 10

    start_py = ROOT / "colab" / "start_aether_v6_multi.py"
    start_py.write_text(
        "import subprocess, sys\n"
        "p = subprocess.Popen([sys.executable, '/content/aether_v6_multi_job.py'], stdout=open('/content/nohup.out','w'), stderr=subprocess.STDOUT)\n"
        "print(f'STARTED pid={p.pid}')\n",
        encoding="utf-8",
    )

    try:
        print(f"[{time.strftime('%H:%M:%S')}] Acquired Colab {acquired_gpu}! Uploading job...", flush=True)
        for lp, rp in [
            ("colab/aether_v6_multi_job.py", "/content/aether_v6_multi_job.py"),
            ("colab/start_aether_v6_multi.py", "/content/start_aether_v6_multi.py"),
            ("colab/poll_aether8b.py", "/content/poll_aether8b.py"),
        ]:
            rc, out = run_colab(["upload", "-s", SESSION, lp, rp], timeout_s=180)
            print(f"  upload {lp}: rc={rc}", flush=True)
            if rc != 0:
                print(out, flush=True)
                return 2

        rc, out = run_colab(["exec", "-s", SESSION, "-f", "colab/start_aether_v6_multi.py", "--timeout", "90"], timeout_s=120)
        print(out.strip(), flush=True)
        if rc != 0 or "STARTED pid=" not in out:
            return 3

        print(f"[{time.strftime('%H:%M:%S')}] LAUNCHED_OK gpu={acquired_gpu} (42m total budget + VM auto-shutdown).", flush=True)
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
                print(f"[{time.strftime('%H:%M:%S')}] Finished! Downloading zip & log...", flush=True)
                run_colab(["download", "-s", SESSION, "/content/run.log", str(OUT_DIR / "run.log")], timeout_s=120)
                zip_local = OUT_DIR / "aether_v6_multi_report.zip"
                rc_z, _ = run_colab(["download", "-s", SESSION, "/content/aether_v6_multi_report.zip", str(zip_local)], timeout_s=420)
                print(f"  download zip rc={rc_z} | exists={zip_local.is_file()}", flush=True)
                if zip_local.is_file():
                    with zipfile.ZipFile(zip_local, "r") as zf:
                        zf.extractall(OUT_DIR)
                    print(f"  extracted to {OUT_DIR}", flush=True)
                run_colab(["exec", "-s", SESSION, "-c", "open('/content/DOWNLOAD_ACK','w').write('ok'); print('ACK_SENT')"], timeout_s=60)
                return 0
    finally:
        stop_session()


if __name__ == "__main__":
    raise SystemExit(main())
