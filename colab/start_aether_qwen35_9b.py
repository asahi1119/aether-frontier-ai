"""Colab L4 側で aether_qwen35_9b_job.py をバックグラウンド起動するランチャー."""

import subprocess
import sys

with open("/content/launcher.out", "w", encoding="utf-8") as out:
    proc = subprocess.Popen(
        [sys.executable, "-u", "/content/aether_qwen35_9b_job.py"],
        stdout=out,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
with open("/content/job.pid", "w", encoding="utf-8") as f:
    f.write(str(proc.pid))
print(f"STARTED pid={proc.pid}")
