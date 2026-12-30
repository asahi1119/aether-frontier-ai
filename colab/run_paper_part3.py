"""Colab Pro GPU 確保 (L4優先→A100→T4フォールバック) → Paper Part 3 (SGD因果証明 + LoRA対決 + 7B/4Bスケール) → 回収 → 確実 stop."""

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
    # Prefer L4 (24GB VRAM => Clean FP16 Qwen2.5-7B-Instruct!), fallback A100, then T4 (4B clean FP16)
    acquired = None
    for gpu in ["L4", "A100", "T4"]:
        print(f"[{time.strftime('%H:%M:%S')}] Trying Colab Pro {gpu} for session '{SESSION}'...", flush=True)
        rc_s, out_s = run_colab(["start", "-s", SESSION, "--gpu", gpu], timeout_s=120)
        print(f"  start({gpu}) rc={rc_s} | {out_s.strip()}", flush=True)
        if rc_s == 0:
            acquired = gpu
            break
    if acquired is None:
        return 1

    start_py = ROOT / "colab" / "start_paper_p3.py"
    start_py.write_text(
        "import subprocess, sys\n"
        "p = subprocess.Popen([sys.executable, '/content/paper_part3_causal_scale_job.py'], stdout=open('/content/nohup_p3.out','w'), stderr=subprocess.STDOUT)\n"
        "print(f'STARTED pid={p.pid}')\n",
        encoding="utf-8",
    )
    poll_py = ROOT / "colab" / "poll_paper_p3.py"
    poll_py.write_text(
        "from pathlib import Path\n"
        "p = Path('/content/run_paper_p3.log')\n"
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
            ("colab/paper_part2_s2ternary_job.py", "/content/paper_part2_s2ternary_job.py"),
            ("colab/paper_part3_causal_scale_job.py", "/content/paper_part3_causal_scale_job.py"),
            ("colab/start_paper_p3.py", "/content/start_paper_p3.py"),
        ]:
            rc, out = run_colab(["upload", "-s", SESSION, lp, rp], timeout_s=90)
            print(f"  upload {lp}: rc={rc}", flush=True)
            if rc != 0:
                print(out, flush=True)
                return 2

        rc, out = run_colab(["exec", "-s", SESSION, "-f", "colab/start_paper_p3.py", "--timeout", "45"], timeout_s=60)
        print(out.strip(), flush=True)
        if rc != 0 or "STARTED pid=" not in out:
            return 3

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        deadline = time.perf_counter() + 26 * 60
        poll_fails = 0
        while time.perf_counter() < deadline:
            time.sleep(25)
            rc_p, out_p = run_colab(["exec", "-s", SESSION, "-f", "colab/poll_paper_p3.py", "--timeout", "35"], timeout_s=50)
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

        run_colab(["download", "-s", SESSION, "/content/run_paper_p3.log", str(OUT_DIR / "run_paper_p3.log")], timeout_s=90)
        run_colab(["download", "-s", SESSION, "/content/nohup_p3.out", str(OUT_DIR / "nohup_p3.out")], timeout_s=90)
        zip_local = OUT_DIR / "paper_part3_report.zip"
        rc_z, _ = run_colab(["download", "-s", SESSION, "/content/paper_part3_report.zip", str(zip_local)], timeout_s=120)
        print(f"  download zip rc={rc_z} | exists={zip_local.is_file()}", flush=True)
        if zip_local.is_file():
            with zipfile.ZipFile(zip_local, "r") as zf:
                zf.extractall(OUT_DIR)
            print(f"  extracted to {OUT_DIR}", flush=True)
        else:
            run_colab(["download", "-s", SESSION, "/content/paper_part3_report.json", str(OUT_DIR / "paper_part3_report.json")], timeout_s=90)
        return 0
    finally:
        stop_session()


if __name__ == "__main__":
    raise SystemExit(main())
