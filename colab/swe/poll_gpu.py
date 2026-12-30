import subprocess
print(open('/content/gpu.log').read()[-3500:])
print(subprocess.run("tail -n 2 /content/out/vllm.log 2>/dev/null|cut -c1-250; du -sh /root/.cache/huggingface 2>/dev/null",shell=True,capture_output=True,text=True).stdout)
