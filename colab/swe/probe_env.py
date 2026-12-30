import subprocess, time
def sh(c, t=100):
    t0=time.time()
    try:
        p=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); o=(p.stdout+p.stderr).strip(); rc=p.returncode
    except subprocess.TimeoutExpired: o,rc='TIMEOUT',124
    print(f'$ {c[:110]}  [rc={rc} {time.time()-t0:.1f}s]\n{o[-900:]}\n',flush=True)
sh('. /etc/os-release; echo $PRETTY_NAME; uname -r; nproc; free -g|sed -n 2p; df -h /content|tail -1; id -u; grep Cap /proc/self/status')
sh('python3 --version; which docker apptainer singularity crane skopeo')
sh('unshare -m true && echo mountns ok; unshare -Ur true && echo userns ok')
sh('chroot / true && echo chroot ok')
sh('cat /proc/sys/kernel/unprivileged_userns_clone /proc/sys/user/max_user_namespaces')
sh('curl -sL https://api.github.com/repos/apptainer/apptainer/releases/latest | grep -E "browser_download_url.*(amd64.deb)|tag_name|digest" | head')
