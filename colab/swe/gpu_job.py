"""1問テスト: 準備(並列) -> vLLM 起動 -> 1問生成(最大50分) -> 1分の並列速度測定 -> まとめて tgz. 採点は自宅の Docker."""
import concurrent.futures as cf, glob, json, os, shutil, subprocess, sys, time, urllib.request
sys.path.insert(0, '/content'); T0 = time.time(); ids = sys.argv[1:]
MODEL = 'Qwen/Qwen4-35B-A3B-FP8'; OUT = '/content/out'; os.makedirs(OUT, exist_ok=True); info = {'model': MODEL}
def log(*a): print(f'[{time.time()-T0:6.0f}s]', *a, flush=True)
def sh(c, **k):
    p = subprocess.run(c, shell=True, capture_output=True, text=True, **k)
    if p.returncode: raise RuntimeError(f'{c[:150]} rc={p.returncode}\n{(p.stdout+p.stderr)[-1500:]}')
    return p.stdout
def step(name, f):
    t = time.time(); r = f(); info[f't_{name}'] = round(time.time()-t); log(name, info[f't_{name}'], 's'); return r
def vllm(): sh('uv venv -q --allow-existing --python 3.12 /content/v && uv pip install -q --python /content/v/bin/python vllm==0.36.0 --torch-backend=auto')
def agent(): sh('uv venv -q --allow-existing --python 3.12 /content/a && uv pip install -q --python /content/a/bin/python mini-swe-agent==2.1.0 datasets')
def weights(): sh(f'uvx --from huggingface_hub hf download {MODEL}')
def rootfs():
    from swe_chroot import setup_crane, build_rootfs
    setup_crane(); os.makedirs('/content/shim', exist_ok=True)
    for i in ids:
        img = f"swebench/sweb.eval.x86_64.{i.replace('__','_1776_')}:latest"
        os.symlink(build_rootfs(img), f"/content/shim/pre_{img.replace('/','_').replace(':','_')}")
def post(body, t=600):
    r = urllib.request.Request('http://127.0.0.1:8141/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=t))
try:
    log(sh('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p; df -h /content | tail -1'))
    sh('pip install -q uv')
    with cf.ThreadPoolExecutor(4) as ex:
        for f in [ex.submit(step, n, g) for n, g in [('vllm', vllm), ('agent', agent), ('weights', weights), ('rootfs', rootfs)]]: f.result()
    t = time.time()
    srv = subprocess.Popen(['/content/v/bin/vllm', 'serve', MODEL, '--port', '8141', '--host', '127.0.0.1', '--served-model-name', 'qwen35b',
        '--max-model-len', '131072', '--language-model-only', '--reasoning-parser', 'qwen4', '--trust-remote-code', '--enable-auto-tool-choice', '--tool-call-parser', 'qwen4',
        '--gpu-memory-utilization', '0.92', '--max-num-seqs', '16', '--enable-prefix-caching'], stdout=open(f'{OUT}/vllm.log', 'w'), stderr=subprocess.STDOUT)
    while True:
        if srv.poll() is not None: raise RuntimeError('vLLM exited: ' + open(f'{OUT}/vllm.log').read()[-3000:])
        if time.time() - t > 1200: raise RuntimeError('vLLM start timeout')
        try: urllib.request.urlopen('http://127.0.0.1:8141/health', timeout=3); break
        except Exception: time.sleep(3)
    info['t_server'] = round(time.time()-t); log('server up', info['t_server'], 's')
    env = {**os.environ, 'MSWEA_COST_TRACKING': 'ignore_errors', 'MSWEA_DOCKER_EXECUTABLE': '/content/docker_shim.py', 'MSWEA_CONFIGURED': 'true'}
    os.chmod('/content/docker_shim.py', 0o755); info['runs'] = []
    for i in ids:
        d = f'{OUT}/{i}'; t = time.time()
        r = subprocess.run(['timeout', '3000', '/content/a/bin/mini-extra', 'swebench', '--subset', 'SWE-bench/SWE-bench_Verified', '--split', 'test',
            '--filter', f'^{i}$', '-c', 'swebench.yaml', '-c', '/content/local35b_colab.yaml', '-o', d], env=env, capture_output=True, text=True)
        row = {'id': i, 'sec': round(time.time()-t), 'timeout': r.returncode == 124}; open(f'{OUT}/agent_{i}.log', 'w').write(r.stdout[-20000:]+r.stderr[-20000:])
        for f in glob.glob(f'{d}/**/*.traj.json', recursive=True):
            j = json.load(open(f)); u = [m['extra']['response']['usage'] for m in j['messages'] if m.get('extra', {}).get('response')]
            row.update(exit=j.get('info', {}).get('exit_status'), turns=len(u), out_tokens=sum(x['completion_tokens'] for x in u), sum_prompt=sum(x['prompt_tokens'] for x in u), max_prompt=max([x['prompt_tokens'] for x in u] or [0]))
        info['runs'].append(row); log(row)
    # 50問の見積もり用: 約3万トークンの文脈を持つ依頼を同時に流したときの合計速度
    base = ''.join(open(f).read() for f in sorted(glob.glob('/content/v/lib/python3.12/site-packages/vllm/config/*.py')))[:110000]
    for n in (1, 8):
        def one(k): return post({'model': 'qwen35b', 'messages': [{'role': 'user', 'content': f'[{n}-{k}]\n{base}\nReview this code in detail.'}], 'max_tokens': 600, 'temperature': 1.0, 'ignore_eos': True})['usage']
        t = time.time()
        with cf.ThreadPoolExecutor(n) as ex: us = list(ex.map(one, range(n)))
        s = time.time()-t; info[f'bench_{n}'] = {'sec': round(s, 1), 'out': sum(x['completion_tokens'] for x in us), 'in': sum(x['prompt_tokens'] for x in us)}; log(info[f'bench_{n}'])
    log(sh('nvidia-smi --query-gpu=memory.used --format=csv,noheader')); info['ok'] = True
except Exception as e:
    info['error'] = str(e)[-3500:]; log('FATAL', info['error'])
info['total'] = round(time.time()-T0); json.dump(info, open(f'{OUT}/info.json', 'w'), indent=1)
subprocess.run('tar -czf /content/out.tgz -C /content out', shell=True); log('ALL DONE')
