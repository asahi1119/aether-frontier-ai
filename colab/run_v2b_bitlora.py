"""ウォーム Colab Pro T4 `colab_exp` 上のハングプロセスを掃除 → V2-B (Goldilocks BitLoRA-RLVR, timeout付) 実行 → 回収 → 確実 stop."""

from __future__ import annotations

import os
import subprocess
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "checkpoints" / "Colab-V4-V2B"
SESSION = "colab_exp"
COLAB_CMD = ["uvx", "--offline", "--from", "google-colab-cli", "colab"]
ENV = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


def run_colab(args: list[str], timeout_s: int = 120) -> tuple[int, str]:
    try:
        p = subprocess.run(
            COLAB_CMD + args,
            cwd=str(ROOT),
            env=ENV,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "[TIMEOUT]"


def stop_session() -> None:
    print(f"[{time.strftime('%H:%M:%S')}] Stopping Colab session '{SESSION}'...", flush=True)
    rc, out = run_colab(["stop", "-s", SESSION], timeout_s=60)
    print(f"  stop rc={rc} | {out.strip()}", flush=True)
    _, usage = run_colab(["usage"], timeout_s=30)
    print(usage.strip(), flush=True)


def main() -> int:
    start_py = ROOT / "colab" / "start_v2b.py"
    start_py.write_text(
        "import os, subprocess, sys, time\n"
        "subprocess.run(['pkill', '-9', '-f', 'v4_and_v2b_job.py'], check=False)\n"
        "time.sleep(1)\n"
        "p = subprocess.Popen([sys.executable, '/content/v2b_bitlora_job.py'], stdout=open('/content/nohup_v2b.out','w'), stderr=subprocess.STDOUT)\n"
        "print(f'STARTED pid={p.pid}')\n",
        encoding="utf-8",
    )
    poll_py = ROOT / "colab" / "poll_v2b.py"
    poll_py.write_text(
        "from pathlib import Path\n"
        "p = Path('/content/run_v2b.log')\n"
        "if p.exists():\n"
        "    lines = p.read_text(encoding='utf-8', errors='replace').splitlines()\n"
        "    print('\\n'.join(lines[-4:]))\n"
        "else:\n"
        "    print('NO_LOG_YET')\n",
        encoding="utf-8",
    )
    try:
        for lp, rp in [
            ("colab/v2b_bitlora_job.py", "/content/v2b_bitlora_job.py"),
            ("colab/start_v2b.py", "/content/start_v2b.py"),
        ]:
            rc, out = run_colab(["upload", "-s", SESSION, lp, rp], timeout_s=90)
            print(f"  upload {lp}: rc={rc}", flush=True)
            if rc != 0:
                print(out, flush=True)
                return 2

        rc, out = run_colab(["exec", "-s", SESSION, "-f", "colab/start_v2b.py", "--timeout", "45"], timeout_s=60)
        print(out.strip(), flush=True)
        if rc != 0 or "STARTED pid=" not in out:
            return 3

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        deadline = time.perf_counter() + 10 * 60
        poll_fails = 0
        while time.perf_counter() < deadline:
            time.sleep(20)
            rc_p, out_p = run_colab(["exec", "-s", SESSION, "-f", "colab/poll_v2b.py", "--timeout", "35"], timeout_s=50)
            if rc_p != 0:
                poll_fails += 1
                print(f"[{time.strftime('%H:%M:%S')}] Poll warn ({poll_fails}/5): rc={rc_p}", flush=True)
                if poll_fails >= 5:
                    break
                continue
            poll_fails = 0
            lines = [l for l in out_p.splitlines() if l.strip()]
            print(f"[{time.strftime('%H:%M:%S')}] " + " | ".join(lines[-3:]), flush=True)
            if "ALL DONE" in out_p or "FATAL ERROR" in out_p or "Traceback" in out_p:
                break

        run_colab(["download", "-s", SESSION, "/content/run_v2b.log", str(OUT_DIR / "run_v2b.log")], timeout_s=90)
        run_colab(["download", "-s", SESSION, "/content/nohup_v2b.out", str(OUT_DIR / "nohup_v2b.out")], timeout_s=90)
        zip_local = OUT_DIR / "v2b_bitlora_report.zip"
        rc_z, _ = run_colab(["download", "-s", SESSION, "/content/v2b_bitlora_report.zip", str(zip_local)], timeout_s=120)
        print(f"  download zip rc={rc_z} | exists={zip_local.is_file()}", flush=True)
        if zip_local.is_file():
            with zipfile.ZipFile(zip_local, "r") as zf:
                zf.extractall(OUT_DIR)
            print(f"  extracted to {OUT_DIR}", flush=True)
        return 0
    finally:
        stop_session()


if __name__ == "__main__":
    raise SystemExit(main())
