import subprocess, sys
p = subprocess.Popen([sys.executable, '/content/v3_multicartridge_job.py'], stdout=open('/content/nohup.out','w'), stderr=subprocess.STDOUT)
print(f'STARTED pid={p.pid}')
