import subprocess,sys
subprocess.Popen([sys.executable,'/content/gpu_job.py','psf__requests-1142'],stdout=open('/content/gpu.log','w'),stderr=subprocess.STDOUT);print('STARTED')
