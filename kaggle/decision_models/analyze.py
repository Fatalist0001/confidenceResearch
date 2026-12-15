from pathlib import Path
import sys,json,csv,hashlib
sys.path[:0]=['deps','repo/pipeline']
import numpy as np
from jev_hotpot_pilot import measure,paired_deltas
from baseline import auroc
base=Path('repo/pipeline/out')
inputs=Path('repo/work/decision_inputs')
root=Path('results/decision-models-hotpotqa-2612131924')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return list(map(json.loads,p.open()))
def data(g):
    p=inputs/f'decision_inputs.{g}.jsonl'
    assert sha(p)==json.load((inputs/'manifest.json').open())[p.name]
    a=rows(p); assert len(set(x['id'] for x in a))==len(a)
    return a,np.array([x['hotpot_em'] for x in a]),np.array([x['row'] for x in a])
def baselines(g,a):
    kag=base/'jev_hotpot_kaggle_comparison_v1'/g
    if g=='qwen08':
        d=base/'main_qwen08_q4_hotpotqa_v2';p=d/'transfer_scores.csv'
        assert sha(p)==json.load((d/'transfer.json').open())['scores']['sha256']
        b=list(csv.DictReader(p.open()));keys={'frozen':'frozen_probe_logit'}
    elif kag.exists():
        b=json.load((kag/'paired_scores.json').open());keys={k[:-6]:k for k in b[0] if k.endswith('_score')}
    else:
        b=json.load((base/'jev_hotpot_series_v1'/g/'paired_scores.json').open());keys={'adapted':'adapted_probe_logit','frozen':'frozen_probe_logit','jev':'jev_accept_score','logprob':'lp','negative_entropy':'ne'}
        meta={r['id']:r for r in rows(base/f'main_{g}_hotpotqa_series_v1/meta.jsonl')}
        for r in b:
            m=meta[r['id']];assert m['row']==r['row'];r.update(lp=m['logprobs'][0],ne=-m['entropies'][0])
    idx={x['id']:x for x in b};assert len(idx)==len(b)
    ordered=[idx[x['id']] for x in a]
    assert all(int(r[k])==x[k] for x,r in zip(a,ordered) for k in ['row','hotpot_em'])
    return {k:np.array([float(x[v]) for x in ordered]) for k,v in keys.items()}
def compare(g,p):
    a,y,i=data(g); b=baselines(g,a);s=rows(p);assert len(s)==len(a)
    for x,r in zip(a,s):
        assert all(x[k]==r[k] for k in ('row','id','hotpot_em','request_sha256')) and r['error'] is None
        assert all(type(r[k]) in (float,int) and 0<=r[k]<=1 for k in ('answerable','declines','supported','accept'))
        assert r['accept']==(1-r['answerable'] if r['declines']>=.5 else r['supported'])
    z=np.array([r['accept'] for r in s]);out=dict(generator=g,n=len(s),em_correct=int(y.sum()),**measure(y,z,i),paired={})
    for k,v in b.items():
        d=paired_deltas(y,z,v,i)
        out['paired'][k]=dict(baseline=measure(y,v,i),auroc_delta=d['auroc_adapted_minus_jev'],auroc_ci95=d['auroc_delta_ci95'],risk_delta=-d['risk_jev_minus_adapted'],risk_ci95=[-x for x in reversed(d['risk_delta_ci95'])])
    return out
if __name__=='__main__':
    results={}
    for p in sorted(inputs.glob('*.jsonl')):
        g=p.name.split('.')[1];a,y,i=data(g);b=baselines(g,a);res={k:measure(y,v,i) for k,v in b.items()};results[g]=res
        f=base/'jev_hotpot_kaggle_comparison_v1'/g/'result.json'
        if f.exists():assert all(json.load(f.open())[k]==v for k,v in res.items()),g
        print(g,len(a),len(res),res['frozen'])
    root.mkdir(exist_ok=True,parents=True);json.dump(results,(root/'controls.json').open('x'),indent=2)
