import subprocess, sys
p = subprocess.Popen([sys.executable, '/content/paper_part3_causal_scale_job.py'], stdout=open('/content/nohup_p3.out','w'), stderr=subprocess.STDOUT)
print(f'STARTED pid={p.pid}')
