import os, subprocess, sys, time
subprocess.run(['pkill', '-9', '-f', 'v4_and_v2b_job.py'], check=False)
time.sleep(1)
p = subprocess.Popen([sys.executable, '/content/v2b_bitlora_job.py'], stdout=open('/content/nohup_v2b.out','w'), stderr=subprocess.STDOUT)
print(f'STARTED pid={p.pid}')
