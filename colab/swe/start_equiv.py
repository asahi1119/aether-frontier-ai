import subprocess,sys
subprocess.Popen([sys.executable,'/content/equiv_job.py'],stdout=open('/content/equiv.log','w'),stderr=subprocess.STDOUT);print('STARTED')
