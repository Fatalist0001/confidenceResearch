key='td08'
spec=['t-tech/T-Decision-1-0.8B-GGUF', '03bbed48a65b0df9afcba4e767935ca888fa46e3', 'T-Decision-1-0.8B-Q4_K_M.gguf', 977704832, '728c15b52446c314fa93dd1af28d94ad6aefd163499afaf0749be8d7111f0e49']
groups=['gemma26b', 'gemmae2b', 'gemmae4b', 'gptoss20b', 'lfm12b', 'lfm12bthinking', 'lfm26b', 'nemotron4b', 'qwen08', 'qwen2b', 'qwen4b', 'qwen9b', 'yandex8b']
hashes={'decision_inputs.gemma12b.jsonl': '90ea6170ba5e9e0bb1aac053b7f947963adba8f16047478db76152efdbedff41', 'decision_inputs.gemma26b.jsonl': '9604031bfe8c5f5885ad67ba6ca838847b0da0b0b2dd1c71e8bda2e9eece1083', 'decision_inputs.gemmae2b.jsonl': '82dba426a80a907e48273846a0d1f633be3c339d7d6105e783132b4f7eb29cd6', 'decision_inputs.gemmae4b.jsonl': '709b413d78fcfa9655f9a247e6664e8abdc1e2612d5d3f8efb501c33c49448c5', 'decision_inputs.gptoss20b.jsonl': 'b2bf3ac84f0a49f149aa3dd0b992effa809f9960d3ec201a9cbed1430a976d9e', 'decision_inputs.lfm12b.jsonl': 'ca3ae189deade46b0ef2f69f8f7dbbe887c3625787e53a97aa8ce79a48255c43', 'decision_inputs.lfm12bthinking.jsonl': '24d0301a85f0d5fcc2168ff2fb52f3010c375956f9f6ecbca1954ecf99522220', 'decision_inputs.lfm26b.jsonl': 'ef399a3e53ed4b2b7cb43a1301a2fe4453f0a5adee11ec700ce228c632c397e4', 'decision_inputs.nemotron4b.jsonl': '2b0754a0f4662fca187c305b4dd3db33ed83e2388bf7b4b593356997de4afa24', 'decision_inputs.qwen08.jsonl': '08d7322ab0946567223d2fe8536635c471a844b20fc151f6a2b92b450a767e3f', 'decision_inputs.qwen2b.jsonl': '2d729506cd7818779029c5f2eb305533cc23c0ba64e27fd4634a3eb5f5c79f19', 'decision_inputs.qwen4b.jsonl': 'ffc79353263ed4b43ad17972cea42a9539ced42192b80afc87cffb7b0953aced', 'decision_inputs.qwen9b.jsonl': '0dcd864474f44d5ed4bf8037539164c68a1984848beaad42fd0d68b6c84dcab5', 'decision_inputs.yandex8b.jsonl': 'dc733cc530c689a29d839a4b3554b1b40e04e7992053bc21514a4c7a81ca56a8'}
archive_sha='f7d6d4b14d1d33e68fb2cb9d86a27861dd2174716ba7eba76d8a1890ae700310'
commit='4c92c5bfb7cab395af9fc0fe0939e34ae5083345'
build_number=12695
ctx='32768'
ngl='999'
import os,sys,time,json,hashlib,subprocess as sp,traceback
from pathlib import Path
import requests
start=time.monotonic()
source=Path('/kaggle/input');out=Path('/kaggle/working');tmp=Path('/tmp/decision');tmp.mkdir();os.chdir(tmp)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fetch(file):
    p=tmp/Path(file).name
    sp.run(['curl','-fsSL','--retry','5','--retry-all-errors','-o',str(p),f'https://huggingface.co/{repo}/resolve/{rev}/{file}?download=true'],check=True)
    return p
def serve():
    global client,proc
    sp.run(['nvidia-smi','-L'],check=True)
    archive=next(source.rglob('server.tgz'));assert sha(archive)==archive_sha
    sp.run(['tar','xzf',str(archive)],check=True)
    os.environ['LD_LIBRARY_PATH']=str(tmp/'bin')+':'+os.environ.get('LD_LIBRARY_PATH','')
    sp.run(['bin/llama-server','--version'],check=True)
    model=fetch(filename);assert model.stat().st_size==size and sha(model)==digest
    info['sha256']=digest
    if td:
        for f in ['src/tdecision_adapter.py']+['tokenizer/'+f for f in ['new256-profile.json','tokenizer.json','tokenizer_config.json','config.json','chat_template.jinja']]:fetch(f)
        sys.path.insert(0,str(tmp))
        from tdecision_adapter import TDecisionClient
    proc=sp.Popen(args,stdout=open(out/'server.log','w'),stderr=sp.STDOUT)
    for _ in range(360):
        if proc.poll() is not None:raise RuntimeError('server exited')
        try:
            if requests.get(url+'/health',timeout=3).ok:break
        except requests.RequestException:pass
        time.sleep(1)
    else:raise RuntimeError('server startup timeout')
    if td:client=TDecisionClient(url=url,model_path=str(tmp),backend='llama',timeout=300)
    info['setup_s']=time.monotonic()-start
def score(x):
    body={k:x[k] for k in ('state','questions')}
    if td:res=client.decide(body)
    else:
        r=requests.post(url+endpoint,json=body,timeout=300)
        if not r.ok:raise ValueError(r.text[:400])
        res=r.json()
    assert set(res['answers'])=={'answerable','declines','supported'}
    v={k:z['noul'] for k,z in res['answers'].items()}
    assert all(type(z) in (int,float) and 0<=z<=1 for z in v.values()),v
    v['accept']=1-v['answerable'] if v['declines']>=.5 else v['supported']
    assert 0<=v['accept']<=1
    return dict(**v,prompt_tokens=res.get('usage',{}).get('input_tokens'))
def collect(g):
    f=next(source.rglob('decision_inputs.'+g+'.jsonl'));assert sha(f)==hashes[f.name]
    d=out/g;d.mkdir(exist_ok=True);p=d/'scores.jsonl';a=list(map(json.loads,f.open()))
    done=list(map(json.loads,p.open())) if p.exists() else []
    assert [x['id'] for x in done]==[x['id'] for x in a[:len(done)]]
    with p.open('a',buffering=1) as stream,(d/'log.txt').open('a',buffering=1) as log:
        for j,x in enumerate(a[len(done):],len(done)):
            t=time.monotonic();row={k:x[k] for k in ('id','row','hotpot_em','request_sha256')}
            row.update(model=filename,endpoint=endpoint,answerable=None,declines=None,supported=None,accept=None,prompt_tokens=None,error=None)
            for pause in (0,5,15,45):
                if pause:time.sleep(pause)
                try:
                    row.update(score(x));break
                except Exception as exc:
                    err=repr(exc)[:500];print(j,pause,err,file=log);traceback.print_exc(file=log)
            else:row['error']=err;info['errors']+=1
            row['elapsed_s']=time.monotonic()-t;info['n']+=1
            print(json.dumps(row,allow_nan=False),file=stream);print(j,x['id'],row['elapsed_s'],row['error'],file=log)
            if row['error'] and (j<2 or info['errors']>=3 or proc.poll() is not None):raise RuntimeError('unresolved error')
            if j<2 or j%25==0:print(g,j,row['elapsed_s'],flush=True)
repo,rev,filename,size,digest=spec;td=key.startswith('td');port='30000' if td else '8080'
url='http://127.0.0.1:'+port;endpoint='/completion' if td else '/v1/systemone'
args=['bin/llama-server','-m',filename,'--host','127.0.0.1','--port',port,'-c',ctx,'-b',ctx,'-ub',ctx,'--n-gpu-layers',ngl,'--flash-attn','on','--no-cache-prompt','--parallel','1']
if td:args+=['--alias','T-Decision-1','--no-context-shift']
if key=='clef':args+=['--split-mode','layer','--tensor-split','1,1']
info=dict(model=filename,revision=rev,commit=commit,build=build_number,args=args,n=0,errors=0,groups=groups)
proc=None
try:
    serve()
    for g in groups:collect(g)
except Exception:
    info['failure']=traceback.format_exc();print(info['failure'])
finally:
    if proc:proc.terminate()
    info['elapsed_s']=time.monotonic()-start
    (out/'serving.json').write_text(json.dumps(info,indent=2));print(info)
