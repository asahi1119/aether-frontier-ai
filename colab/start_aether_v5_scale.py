import subprocess, pathlib
pathlib.Path("/content/run.log").write_text("", encoding="utf-8")
p = subprocess.Popen(
    ["python3", "-u", "/content/aether_v5_scale_job.py"],
    stdout=open("/content/stdout.log", "w", encoding="utf-8"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
pathlib.Path("/content/job.pid").write_text(str(p.pid), encoding="utf-8")
print(f"STARTED pid={p.pid}")
