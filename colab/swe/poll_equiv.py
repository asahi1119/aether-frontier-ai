print(open('/content/equiv.log').read()[-2500:])
import subprocess;print(subprocess.run('df -h /content|tail -1;uptime',shell=True,capture_output=True,text=True).stdout)
