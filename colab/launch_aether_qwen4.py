"""Colab 80GB GPU (A100-80GB / G4) の空き枠取得 → Aether-Qwen4-35B-A3B GRPO 実行 → 結果回収 → 自動 stop まで全自動で行うランチャー."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "checkpoints" / "Aether-Qwen4-35B-A3B-v1"
SESSION = "aether_qwen4"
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


def probe_vram_gb() -> tuple[str, float]:
    code = (
        "import torch; "
        "print(f'GPU_PROBE|{torch.cuda.get_device_name(0)}|{torch.cuda.get_device_properties(0).total_memory/(1024**3):.1f}')"
    )
    proc = subprocess.run(
        COLAB_CMD + ["exec", "-s", SESSION, "--timeout", "60"],
        input=code,
        cwd=str(ROOT),
        env=ENV,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    for line in out.splitlines():
        if "GPU_PROBE|" in line:
            parts = line.split("GPU_PROBE|", 1)[1].strip().split("|")
            return parts[0], float(parts[1])
    return "unknown", 0.0


def stop_session() -> None:
    print(f"[{time.strftime('%H:%M:%S')}] Stopping Colab session '{SESSION}' to prevent CU waste...", flush=True)
    rc, out = run_colab(["stop", "-s", SESSION], timeout_s=60)
    print(f"  stop rc={rc} | {out.strip()}", flush=True)
    _, usage = run_colab(["usage"], timeout_s=30)
    print(usage.strip(), flush=True)


def main() -> int:
    # H100 はアカウント枠外と判明済みのため A100-highmem / A100 / G4 のみ試行
    candidates = [
        ("A100-highmem", ["new", "-s", SESSION, "--gpu", "A100", "--high-mem"]),
        ("A100", ["new", "-s", SESSION, "--gpu", "A100"]),
        ("G4", ["new", "-s", SESSION, "--gpu", "G4"]),
    ]

    acquired = None
    for round_idx in range(1, 21):
        for label, cmd in candidates:
            print(f"[{time.strftime('%H:%M:%S')}] Round {round_idx}/20 trying {label}...", flush=True)
            rc, out = run_colab(cmd, timeout_s=220)
            tail = " | ".join(l.strip() for l in out.splitlines()[-2:] if l.strip())
            print(f"  rc={rc} | {tail}", flush=True)
            if rc == 0 and "READY" in out:
                name, vram = probe_vram_gb()
                print(f"  Probed GPU: {name} ({vram:.1f} GiB)", flush=True)
                if vram >= 60.0:
                    acquired = f"{name} ({vram:.1f} GiB)"
                    break
                print(f"  VRAM {vram:.1f} GiB < 60 GiB (insufficient for 42.2 GiB Qwen4-35B-A3B). Stopping VM...", flush=True)
                stop_session()
                time.sleep(5)
        if acquired:
            break
        print(f"[{time.strftime('%H:%M:%S')}] Round {round_idx} all 503/unavailable; sleeping 60s before next round...", flush=True)
        time.sleep(60)

    if not acquired:
        print("FAILED: Could not acquire an 80GB Colab GPU after 20 rounds.", flush=True)
        return 1

    try:
        print(f"[{time.strftime('%H:%M:%S')}] Acquired {acquired}! Uploading job files...", flush=True)
        for lp, rp in [
            ("colab/aether_qwen4_job.py", "/content/aether_qwen4_job.py"),
            ("colab/start_aether_qwen4.py", "/content/start_aether_qwen4.py"),
            ("colab/poll_aether8b.py", "/content/poll_aether8b.py"),
        ]:
            rc, out = run_colab(["upload", "-s", SESSION, lp, rp], timeout_s=180)
            print(f"  upload {lp} -> {rp}: rc={rc}", flush=True)
            if rc != 0:
                print(out, flush=True)
                return 2

        rc, out = run_colab(["exec", "-s", SESSION, "-f", "colab/start_aether_qwen4.py", "--timeout", "90"], timeout_s=120)
        print(out.strip(), flush=True)
        if rc != 0 or "STARTED pid=" not in out:
            print("FAILED to launch remote job.", flush=True)
            return 3

        print(f"[{time.strftime('%H:%M:%S')}] LAUNCHED_OK gpu={acquired}. Monitoring every 90s...", flush=True)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        poll_fails = 0
        while True:
            time.sleep(90)
            rc_p, out_p = run_colab(["exec", "-s", SESSION, "-f", "colab/poll_aether8b.py", "--timeout", "60"], timeout_s=120)
            if rc_p != 0:
                poll_fails += 1
                print(f"[{time.strftime('%H:%M:%S')}] Poll warning ({poll_fails}/8): rc={rc_p}", flush=True)
                if poll_fails >= 8:
                    print("Too many poll failures; stopping.", flush=True)
                    return 4
                continue
            poll_fails = 0
            lines = [l for l in out_p.splitlines() if l.strip()]
            summary = " | ".join(lines[-4:]) if lines else "(empty)"
            print(f"[{time.strftime('%H:%M:%S')}] {summary}", flush=True)

            if "ALL DONE" in out_p:
                print(f"[{time.strftime('%H:%M:%S')}] Job finished! Downloading artifacts...", flush=True)
                run_colab(["download", "-s", SESSION, "/content/run.log", str(OUT_DIR / "run.log")], timeout_s=120)
                rc_z, out_z = run_colab(
                    ["download", "-s", SESSION, "/content/aether_qwen4_lora_report.zip", str(OUT_DIR / "aether_qwen4_lora_report.zip")],
                    timeout_s=300,
                )
                print(f"  download zip rc={rc_z} | {out_z.strip()}", flush=True)
                zip_local = OUT_DIR / "aether_qwen4_lora_report.zip"
                if zip_local.is_file():
                    with zipfile.ZipFile(zip_local, "r") as zf:
                        zf.extractall(OUT_DIR)
                    print(f"[{time.strftime('%H:%M:%S')}] Extracted artifacts to {OUT_DIR}", flush=True)
                return 0

            if "JOB FAILED" in out_p or "NEED_80GB_GPU" in out_p or "alive=False" in out_p:
                run_colab(["download", "-s", SESSION, "/content/run.log", str(OUT_DIR / "run.log")], timeout_s=120)
                print(f"[{time.strftime('%H:%M:%S')}] Remote job ended abnormally; log saved to {OUT_DIR / 'run.log'}", flush=True)
                return 5
    finally:
        # 成功・失敗にかかわらず必ず Colab VM を停止して CU 浪費を防止
        stop_session()


if __name__ == "__main__":
    raise SystemExit(main())
