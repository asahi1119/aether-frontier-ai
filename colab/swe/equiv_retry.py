import json, shutil, sys, time, subprocess, concurrent.futures as cf
sys.path.insert(0, '/content'); from swe_chroot import *
from pathlib import Path
setup_crane(); S = {k: v for k, v in json.load(open('/content/equiv_specs.json')).items() if k in sys.argv[1:]}; L = Path('/content/equiv'); L.mkdir(exist_ok=True)
def one(i):
    t = time.time(); root = None
    try:
        root = build_rootfs(f"swebench/sweb.eval.x86_64.{i.replace('__','_1776_')}:latest"); a = time.time() - t
        (root/'tmp/g.diff').write_text(S[i]['gold']); (root/'eval.sh').write_text(S[i]['eval_script'])
        o, rc = run_in(root, 'git apply -v /tmp/g.diff'); assert rc == 0, o
        o, rc = run_in(root, 'bash /eval.sh', timeout=1500); (L/f'{i}.txt').write_text(o)
        print(f'{i} OK build={a:.0f}s total={time.time()-t:.0f}s rc={rc}', flush=True)
    except Exception as e: print(i, 'ERR', repr(e)[:500], flush=True)
    finally:
        if root: shutil.rmtree(root, ignore_errors=True)
with cf.ThreadPoolExecutor(3) as ex: list(ex.map(one, sorted(S, key=lambda x: x != 'psf__requests-1142')))
subprocess.run('tar -czf equiv2.tgz equiv', shell=True, cwd='/content'); print('ALL DONE', flush=True)
