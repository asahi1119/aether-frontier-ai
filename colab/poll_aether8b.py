"""Colab 上のジョブ生存状態を確認する軽量プローブ."""

import os
from pathlib import Path

pid_file = Path("/content/job.pid")
alive = False
pid = -1
if pid_file.is_file():
    pid = int(pid_file.read_text().strip())
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False
print(f"alive={alive} pid={pid}")
log_file = Path("/content/run.log")
if log_file.is_file():
    lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    print(f"--- tail run.log ({len(lines)} lines) ---")
    for line in lines[-20:]:
        print(line)
launcher = Path("/content/launcher.out")
if launcher.is_file():
    l_lines = launcher.read_text(encoding="utf-8", errors="replace").splitlines()
    if l_lines:
        print(f"--- tail launcher.out ({len(l_lines)} lines) ---")
        for line in l_lines[-10:]:
            print(line)
