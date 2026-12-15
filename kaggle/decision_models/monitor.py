from kg import *
import time
def wait(name):
    last=None
    while True:
        try:
            s=api.kernels_status(ref(name)); status=s.status.name
            if status!=last:
                log(name,status,s.failure_message,api.quota_view().gpu_quota);last=status
            if status not in ('RUNNING','QUEUED','PENDING','STARTING'):
                d=Path('downloads')/name;d.mkdir(exist_ok=True,parents=True)
                if status!='COMPLETE':
                    p=d/'failure.log'
                    if not p.exists():p.write_text(api.kernels_logs(ref(name)))
                    return status
                api.kernels_output(ref(name),str(d),page_size=100)
                log(name,'скачано',len(list(d.rglob('*'))));return status
        except Exception as e:log(name,type(e).__name__)
        time.sleep(45)
if __name__=='__main__': wait(sys.argv[1])
