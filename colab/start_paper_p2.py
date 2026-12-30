import subprocess, sys
p = subprocess.Popen([sys.executable, '/content/paper_part2_s2ternary_job.py'], stdout=open('/content/nohup_p2.out','w'), stderr=subprocess.STDOUT)
print(f'STARTED pid={p.pid}')
