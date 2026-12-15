import sys,os,json,datetime
from pathlib import Path
sys.path.insert(0,str(Path('deps').resolve()))
os.environ['REQUESTS_CA_BUNDLE']='/etc/ssl/certs/ca-certificates.crt'
from dotenv import load_dotenv
load_dotenv('.env')
from kaggle import api
assert api.get_config_value('username')=='odinodinodin'
stamp='2612131924'
dataset='odinodinodin/hs-hotpot-decision-inputs-'+stamp
def ref(name):return 'odinodinodin/hotpotqa-'+name+'-'+stamp
def log(*args):
    text=' '.join(map(str,[datetime.datetime.now(datetime.timezone.utc),*args]))
    print(text,flush=True)
    with open('progress.log','a') as f: print(text,file=f)
def push(name,code,build=None,gpu=True):
    d=Path('jobs')/name;d.mkdir(parents=True)
    meta=dict(id=ref(name),title=ref(name).split('/')[1].replace('-',' '),code_file='run.py',language='python',kernel_type='script',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,machine_shape='NvidiaTeslaT4',dataset_sources=[dataset] if build else [],competition_sources=[],kernel_sources=[ref(build)] if build else [])
    if not gpu:
        meta['enable_gpu']=False
        del meta['machine_shape']
    (d/'kernel-metadata.json').write_text(json.dumps(meta,indent=2));(d/'run.py').write_text(code)
    r=api.kernels_push(str(d),**({'acc':'NvidiaTeslaT4'} if gpu else {}));log(name,r.url,r.error)
    if r.error:
        if 'Maximum batch GPU session count' in r.error:
            saved=Path('rejected')/(name+'-'+str(datetime.datetime.now().timestamp()))
            saved.parent.mkdir(exist_ok=True);d.rename(saved)
        raise RuntimeError(r.error)
if __name__=='__main__':
    log('Приватный датасет ready',dataset,'Квота',api.quota_view().gpu_quota)
    push('build',Path('build.py').read_text())
