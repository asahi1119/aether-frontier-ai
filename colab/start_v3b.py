import subprocess, sys
p = subprocess.Popen([sys.executable, '/content/v3b_sharded_job.py'], stdout=open('/content/nohup_v3b.out','w'), stderr=subprocess.STDOUT)
print(f'STARTED pid={p.pid}')
