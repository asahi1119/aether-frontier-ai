import subprocess
print(open("/content/equiv.log").read()[-2500:]);print("RETRY",open("/content/equiv2.log").read()[-900:])
print(subprocess.run('du -sh /content/rootfs/*; ps -eo etime,args|grep -E "crane|eval.sh|pytest"|grep -v grep|cut -c1-120|head; timeout 60 /content/sb/bin/python /content/grade_equiv.py 2>&1|tail -16',shell=True,capture_output=True,text=True).stdout)
