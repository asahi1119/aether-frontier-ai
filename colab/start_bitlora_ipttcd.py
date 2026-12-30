import subprocess, sys
p = subprocess.Popen([sys.executable, '/content/bitlora_ipttcd_job.py'], stdout=open('/content/nohup.out','w'), stderr=subprocess.STDOUT)
print(f'STARTED pid={p.pid}')
