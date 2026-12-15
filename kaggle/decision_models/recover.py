import fcntl,subprocess,sys
from pathlib import Path
with open('run.lock','a') as lock:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:sys.exit(0)
    from kg import api,ref,log
    jobs=sorted(Path('jobs').iterdir(),key=lambda p:p.stat().st_mtime)
    if Path('run.finished').exists():sys.exit(0)
    for job in reversed(jobs):
        name=job.name
        if name.startswith('build'):continue
        status=api.kernels_status(ref(name)).status.name
        if status in ('RUNNING','QUEUED','PENDING','STARTING','COMPLETE'):break
    else:sys.exit(0)
    log('Возобновление мониторинга',name,status)
with open('recovery.log','a') as output:
    subprocess.Popen([sys.executable,'run.py'],start_new_session=True,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT)
