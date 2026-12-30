"""既に確保済みの Colab Pro T4 セッション `colab_exp` 上で BitLoRA-RLVR & IP-TTCD 実験を実行→回収→確実 stop."""

from __future__ import annotations

import os
import subprocess
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "checkpoints" / "Colab-BitLoRA-IPTTCD"
SESSION = "colab_exp"
COLAB_CMD = ["uvx", "--offline", "--from", "google-colab-cli", "colab"]
ENV = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


def run_colab(args: list[str], timeout_s: int = 180) -> tuple[int, str]:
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
    start_py = ROOT / "colab" / "start_bitlora_ipttcd.py"
    start_py.write_text(
        "import subprocess, sys\n"
        "p = subprocess.Popen([sys.executable, '/content/bitlora_ipttcd_job.py'], stdout=open('/content/nohup.out','w'), stderr=subprocess.STDOUT)\n"
        "print(f'STARTED pid={p.pid}')\n",
        encoding="utf-8",
    )
    try:
        for lp, rp in [
            ("colab/bitlora_ipttcd_job.py", "/content/bitlora_ipttcd_job.py"),
            ("colab/start_bitlora_ipttcd.py", "/content/start_bitlora_ipttcd.py"),
            ("colab/poll_aether8b.py", "/content/poll_aether8b.py"),
        ]:
            rc, out = run_colab(["upload", "-s", SESSION, lp, rp], timeout_s=120)
            print(f"  upload {lp}: rc={rc}", flush=True)
            if rc != 0:
                print(out, flush=True)
                return 2

        rc, out = run_colab(["exec", "-s", SESSION, "-f", "colab/start_bitlora_ipttcd.py", "--timeout", "60"], timeout_s=90)
        print(out.strip(), flush=True)
        if rc != 0 or "STARTED pid=" not in out:
            return 3

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        deadline = time.perf_counter() + 18 * 60
        poll_fails = 0
        while time.perf_counter() < deadline:
            time.sleep(30)
            rc_p, out_p = run_colab(["exec", "-s", SESSION, "-f", "colab/poll_aether8b.py", "--timeout", "45"], timeout_s=75)
            if rc_p != 0:
                poll_fails += 1
                print(f"[{time.strftime('%H:%M:%S')}] Poll warn ({poll_fails}/6): rc={rc_p}", flush=True)
                if poll_fails >= 6:
                    break
                continue
            poll_fails = 0
            lines = [l for l in out_p.splitlines() if l.strip()]
            print(f"[{time.strftime('%H:%M:%S')}] " + " | ".join(lines[-3:]), flush=True)
            if "ALL DONE" in out_p or "Traceback" in out_p:
                break

        run_colab(["download", "-s", SESSION, "/content/run.log", str(OUT_DIR / "run.log")], timeout_s=120)
        run_colab(["download", "-s", SESSION, "/content/nohup.out", str(OUT_DIR / "nohup.out")], timeout_s=120)
        zip_local = OUT_DIR / "colab_discovery_report.zip"
        rc_z, _ = run_colab(["download", "-s", SESSION, "/content/colab_discovery_report.zip", str(zip_local)], timeout_s=180)
        print(f"  download zip rc={rc_z} | exists={zip_local.is_file()}", flush=True)
        if zip_local.is_file():
            with zipfile.ZipFile(zip_local, "r") as zf:
                zf.extractall(OUT_DIR)
            print(f"  extracted to {OUT_DIR}", flush=True)
        run_colab(["exec", "-s", SESSION, "-c", "open('/content/DOWNLOAD_ACK','w').write('ok'); print('ACK_SENT')"], timeout_s=30)
        return 0
    finally:
        stop_session()


if __name__ == "__main__":
    raise SystemExit(main())
