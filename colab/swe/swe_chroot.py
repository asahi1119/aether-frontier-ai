"""Docker の代わりに chroot でコマンドを動かす mini-swe-agent 用環境(Colab は名前空間を作れないため)."""
import json, os, shutil, signal, stat, subprocess, tempfile, uuid
from pathlib import Path

CRANE = "/content/bin/crane"
BASE_ENV = {"PATH": "/opt/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "TZ": "Etc/UTC", "HOME": "/root"}  # イメージの設定と同じ
WORK = Path("/content/rootfs")

def setup_crane():
    import hashlib, urllib.request
    if not shutil.which("bsdtar"): subprocess.run("apt-get install -qq -y libarchive-tools", shell=True, check=True, capture_output=True)  # GNU tar は overlay 上で "Directory renamed" になることがある
    if os.path.exists(CRANE): return
    os.makedirs("/content/bin", exist_ok=True)
    u = "https://github.com/google/go-containerregistry/releases/download/v0.20.6/"
    d = urllib.request.urlopen(u + "go-containerregistry_Linux_x86_64.tar.gz").read()
    sums = urllib.request.urlopen(u + "checksums.txt").read().decode()
    assert hashlib.sha256(d).hexdigest() in sums, "crane checksum mismatch"
    open("/content/bin/c.tgz", "wb").write(d)
    subprocess.run("tar -xzf c.tgz crane", shell=True, check=True, cwd="/content/bin")

def build_rootfs(image: str) -> Path:
    root = WORK / uuid.uuid4().hex[:10]; root.mkdir(parents=True)
    image = image.removeprefix("docker.io/")
    pull = WORK / f"pull_{root.name}"; pull.mkdir()
    for i in range(3):
        p = subprocess.run([CRANE, "pull", image, str(pull / "i.tar")], capture_output=True, text=True)
        if p.returncode == 0: break
    else: raise RuntimeError("pull: " + p.stderr[-500:])
    subprocess.run(["tar", "-xf", "i.tar"], cwd=pull, check=True); (pull / "i.tar").unlink()
    for layer in json.loads((pull / "manifest.json").read_text())[0]["Layers"]:  # Docker と同じ順に重ねる
        f = str(pull / layer)
        names = subprocess.run(["bsdtar", "-tf", f], capture_output=True, text=True, check=True).stdout.splitlines()
        for w in [n for n in names if os.path.basename(n).startswith(".wh.")]:
            d, n = root / os.path.dirname(w), os.path.basename(w)
            assert os.path.realpath(d).startswith(str(root))
            for t in (list(d.iterdir()) if d.is_dir() else []) if n == ".wh..wh..opq" else [d / n[4:]]:
                if t.is_dir() and not t.is_symlink(): shutil.rmtree(t)
                elif os.path.lexists(t): t.unlink()
        p = subprocess.run(["bsdtar", "-xpUf", f, "--numeric-owner", "--exclude", ".wh.*", "-C", str(root)], capture_output=True, text=True)
        if p.returncode: raise RuntimeError("layer: " + p.stderr[-500:])
    shutil.rmtree(pull)
    dev = root / "dev"; dev.mkdir(exist_ok=True)
    for n, a, b in [("null", 1, 3), ("zero", 1, 5), ("full", 1, 7), ("random", 1, 8), ("urandom", 1, 9), ("tty", 5, 0)]:
        q = dev / n
        if not q.exists(): os.mknod(q, 0o666 | stat.S_IFCHR, os.makedev(a, b)); os.chmod(q, 0o666)
    (dev / "shm").mkdir(exist_ok=True); os.chmod(dev / "shm", 0o1777)
    for f in ("resolv.conf", "hosts"): shutil.copy(f"/etc/{f}", root / "etc" / f)
    return root

def run_in(root, command, interpreter=("bash", "-c"), cwd="/testbed", env=None, timeout=60):
    e = {**BASE_ENV, **(env or {})}
    cmd = ["env", "-i", *[f"{k}={v}" for k, v in e.items()], "chroot", str(root), "bash", "-c", 'cd "$0" && exec "$@"', cwd, *interpreter, command]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", start_new_session=True)
    try:
        out, _ = p.communicate(timeout=timeout); return out, p.returncode
    except subprocess.TimeoutExpired as ex:
        os.killpg(p.pid, signal.SIGKILL); ex.output = p.communicate()[0]; raise
