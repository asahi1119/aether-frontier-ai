import subprocess, sys
p = subprocess.Popen([sys.executable, '/content/paper_sign_magnitude_job.py'], stdout=open('/content/nohup_paper.out','w'), stderr=subprocess.STDOUT)
print(f'STARTED pid={p.pid}')
