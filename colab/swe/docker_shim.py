#!/usr/bin/env python3
"""mini-swe-agent が呼ぶ docker コマンドの代役(run / exec / stop / rm だけ)。本体は無改造のまま chroot で動かす."""
import json, os, shutil, signal, subprocess, sys, time
sys.path.insert(0, "/content"); from swe_chroot import BASE_ENV, build_rootfs, WORK
REG = "/content/shim"; os.makedirs(REG, exist_ok=True)
def path(n): return f"{REG}/{n}.json"
def procs(root):
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            if os.readlink(f"/proc/{p}/root") == root: yield int(p)
        except OSError: pass
def kill(name):
    if not os.path.exists(path(name)): return
    root = json.load(open(path(name)))["root"]
    assert root.startswith(str(WORK) + "/")
    for _ in range(5):
        ps = list(procs(root))
        if not ps: break
        for p in ps:
            try: os.kill(p, signal.SIGKILL)
            except OSError: pass
        time.sleep(.2)
    shutil.rmtree(root, ignore_errors=True); os.remove(path(name))
a = sys.argv[1:]; sub = a.pop(0)
if sub == "run":
    name = None; pos = []
    while a:
        x = a.pop(0)
        if x == "--name": name = a.pop(0)
        elif x == "-w": a.pop(0)
        elif x in ("-d", "--rm"): pass
        elif x.startswith("-"): sys.exit(f"shim: unsupported run option {x}")
        else: pos = [x, *a]; break
    img = pos[0].removeprefix("docker.io/"); pre = f"{REG}/pre_{img.replace('/', '_').replace(':', '_')}"
    root = os.readlink(pre) if os.path.islink(pre) else str(build_rootfs(img))  # 事前展開済みならそれを1回だけ使う
    if os.path.islink(pre): os.remove(pre)
    json.dump({"root": root}, open(path(name), "w")); print(name)
elif sub == "exec":
    cwd = "/"; env = dict(BASE_ENV)
    while a[0].startswith("-"):
        x = a.pop(0)
        if x == "-w": cwd = a.pop(0)
        elif x == "-e": k, v = a.pop(0).split("=", 1); env[k] = v
        else: sys.exit(f"shim: unsupported exec option {x}")
    root = json.load(open(path(a.pop(0))))["root"]
    p = subprocess.Popen(["env", "-i", *[f"{k}={v}" for k, v in env.items()], "chroot", root, "bash", "-c", 'cd "$0" && exec "$@"', cwd, *a],
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    # docker exec と同じく、前面コマンドが終われば背景プロセスがパイプを握っていても戻る
    import select
    fd = p.stdout.fileno(); os.set_blocking(fd, False); done = None
    while True:
        r, _, _ = select.select([fd], [], [], .05)
        if r:
            d = os.read(fd, 65536)
            if not d: break
            sys.stdout.buffer.write(d); sys.stdout.buffer.flush(); continue
        if p.poll() is not None:
            done = done or time.time()
            if time.time() - done > .3: break
    sys.exit(p.wait())
elif sub in ("stop", "rm"):
    for n in a:
        if not n.startswith("-"): kill(n)
else: sys.exit(f"shim: unsupported {sub}")
