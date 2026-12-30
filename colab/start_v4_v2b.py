import subprocess, sys
p = subprocess.Popen([sys.executable, '/content/v4_and_v2b_job.py'], stdout=open('/content/nohup_v4_v2b.out','w'), stderr=subprocess.STDOUT)
print(f'STARTED pid={p.pid}')
