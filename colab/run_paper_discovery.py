"""Colab Pro T4 確保 → 論文級 3モデル横断実験 (Sign-vs-Magnitude Dissociation) 実行 → 回収 → 確実 stop."""

from __future__ import annotations

import os
import subprocess
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "checkpoints" / "Paper-SignMagnitude"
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
    print(f"[{time.strftime('%H:%M:%S')}] Starting Colab Pro T4 session '{SESSION}'...", flush=True)
    rc_s, out_s = run_colab(["start", "-s", SESSION, "--gpu", "T4"], timeout_s=180)
    print(f"  start rc={rc_s} | {out_s.strip()}", flush=True)
    if rc_s != 0:
        return 1

    start_py = ROOT / "colab" / "start_paper.py"
    start_py.write_text(
        "import subprocess, sys\n"
        "p = subprocess.Popen([sys.executable, '/content/paper_sign_magnitude_job.py'], stdout=open('/content/nohup_paper.out','w'), stderr=subprocess.STDOUT)\n"
        "print(f'STARTED pid={p.pid}')\n",
        encoding="utf-8",
    )
    poll_py = ROOT / "colab" / "poll_paper.py"
    poll_py.write_text(
        "from pathlib import Path\n"
        "p = Path('/content/run_paper.log')\n"
        "if p.exists():\n"
        "    lines = p.read_text(encoding='utf-8', errors='replace').splitlines()\n"
        "    print('\\n'.join(lines[-4:]))\n"
        "else:\n"
        "    print('NO_LOG_YET')\n",
        encoding="utf-8",
    )
    try:
        for lp, rp in [
            ("colab/paper_sign_magnitude_job.py", "/content/paper_sign_magnitude_job.py"),
            ("colab/start_paper.py", "/content/start_paper.py"),
        ]:
            rc, out = run_colab(["upload", "-s", SESSION, lp, rp], timeout_s=90)
            print(f"  upload {lp}: rc={rc}", flush=True)
            if rc != 0:
                print(out, flush=True)
                return 2

        rc, out = run_colab(["exec", "-s", SESSION, "-f", "colab/start_paper.py", "--timeout", "45"], timeout_s=60)
        print(out.strip(), flush=True)
        if rc != 0 or "STARTED pid=" not in out:
            return 3

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        deadline = time.perf_counter() + 28 * 60
        poll_fails = 0
        while time.perf_counter() < deadline:
            time.sleep(25)
            rc_p, out_p = run_colab(["exec", "-s", SESSION, "-f", "colab/poll_paper.py", "--timeout", "35"], timeout_s=50)
            if rc_p != 0:
                poll_fails += 1
                print(f"[{time.strftime('%H:%M:%S')}] Poll warn ({poll_fails}/6): rc={rc_p}", flush=True)
                if poll_fails >= 6:
                    break
                continue
            poll_fails = 0
            lines = [l for l in out_p.splitlines() if l.strip()]
            print(f"[{time.strftime('%H:%M:%S')}] " + " | ".join(lines[-3:]), flush=True)
            if "ALL DONE" in out_p or "FATAL ERROR" in out_p:
                break

        run_colab(["download", "-s", SESSION, "/content/run_paper.log", str(OUT_DIR / "run_paper.log")], timeout_s=90)
        run_colab(["download", "-s", SESSION, "/content/nohup_paper.out", str(OUT_DIR / "nohup_paper.out")], timeout_s=90)
        zip_local = OUT_DIR / "paper_discovery_report.zip"
        rc_z, _ = run_colab(["download", "-s", SESSION, "/content/paper_discovery_report.zip", str(zip_local)], timeout_s=120)
        print(f"  download zip rc={rc_z} | exists={zip_local.is_file()}", flush=True)
        if zip_local.is_file():
            with zipfile.ZipFile(zip_local, "r") as zf:
                zf.extractall(OUT_DIR)
            print(f"  extracted to {OUT_DIR}", flush=True)
        else:
            # Fallback: download incremental JSON if zip not yet written
            run_colab(["download", "-s", SESSION, "/content/paper_discovery_report.json", str(OUT_DIR / "paper_discovery_report.json")], timeout_s=90)
        return 0
    finally:
        stop_session()


if __name__ == "__main__":
    raise SystemExit(main())
