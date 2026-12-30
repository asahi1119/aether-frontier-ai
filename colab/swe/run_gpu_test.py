"""GPU 確保 -> gpu_job.py 実行 -> 回収 -> 必ず stop."""
import os, re, subprocess, sys, time, tarfile
from pathlib import Path
H = Path(__file__).resolve().parent; S = 'swe_gpu'; OUT = H.parents[1] / 'checkpoints' / 'swe_colab' / time.strftime('%m%d_%H%M'); OUT.mkdir(parents=True)
ENV = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'}
def c(*a, t=100):
    try: p = subprocess.run(['uvx', '--offline', '--from', 'google-colab-cli', 'colab', *a], cwd=H, env=ENV, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=t); return p.returncode, re.sub(r'https://\S+', '<url>', p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired: return 124, 'TIMEOUT'
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def balance(): m = re.search(r'balance: ([\d.]+)', c('usage')[1]); return float(m[1]) if m else None
b0 = balance(); log('balance before', b0); got = None
try:
    t_end = time.time() + 4 * 3600; n = 0
    base = int(re.search(r'assignments: (\d+)', c('usage')[1])[1])
    while not got and time.time() < t_end:  # 503(空き不足)の間は 4 分おきに再挑戦。確保前は課金なし
        for g in (['--gpu', 'A100'], ['--gpu', 'G4']):
            rc, o = c('new', '-s', S, *g, t=300); n += 1; log(n, g, rc, o[-120:].replace('\n', ' '))
            if rc == 0: got = g; break
            m = re.search(r'assignments: (\d+)', c('usage')[1])
            if m and int(m[1]) > base: sys.exit('ORPHAN assignment: check manually')
        else: time.sleep(240)
    if not got: sys.exit('no GPU')
    log(c('usage')[1])
    for f in ('swe_chroot.py', 'docker_shim.py', 'gpu_job.py', 'local35b_colab.yaml'):
        rc, o = c('upload', '-s', S, f, '/content/' + f); log(f, rc)
        if rc: sys.exit(o[-400:])
    log(c('exec', '-s', S, '-f', 'start_gpu.py', '--timeout', '45')[1][-200:]); t = time.time(); bad = 0; last = ''
    while time.time() - t < 75 * 60:
        time.sleep(30); rc, o = c('exec', '-s', S, '-f', 'poll_gpu.py', '--timeout', '40')
        bad = bad + 1 if rc else 0
        if rc: log('poll failed', rc, o[-200:])
        elif o != last: log('\n' + o[-1800:]); last = o
        if bad >= 8 or 'ALL DONE' in o: break
    rc, o = c('download', '-s', S, '/content/out.tgz', str(OUT / 'out.tgz'), t=300); log('download', rc)
    if rc == 0: tarfile.open(OUT / 'out.tgz').extractall(OUT, filter='data')
finally:
    log('usage', c('usage')[1]); log('stop', c('stop', '-s', S)[1][-200:]); log('balance after', balance(), 'saved', OUT); log('FINISHED')
