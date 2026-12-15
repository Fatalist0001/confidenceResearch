from kg import *
from monitor import wait
from analyze import root,inputs,compare,sha,rows
import shutil,time,tarfile
models=json.load(open('models.json'));hashes=json.load((inputs/'manifest.json').open())
pilot=['gemma12b'];rest=sorted(set(p.split('.')[1] for p in hashes)-set(pilot))
def remaining():
    q=api.quota_view().gpu_quota
    return (q.total_time_allowed-q.time_used-q.time_reserved).total_seconds()
def submit(key,groups,name,build='build4',ctx=None,ngl=None,queue_only=False):
    if queue_only and groups!=pilot:
        if key not in models or name!=key+'full' or groups!=rest:raise ValueError('Неверное задание полного прогона')
        budgets=[json.loads((root/k/'budget.json').read_text()) for k in models]
        total=sum(b['remaining_s']+json.loads((Path('downloads')/b['job']/'serving.json').read_text())['elapsed_s'] for b in budgets)
        if total>14*3600:raise ValueError('Прогноз больше 14 GPU-ч')
        budget=json.loads((root/key/'budget.json').read_text())
        assert budget.get('build','build4')==build and budget['remaining_s']+90<=remaining()
    archive=Path('downloads')/build/'server.tgz'
    with tarfile.open(archive) as t:assert 'bin/llama-server' in t.getnames()
    if groups!=pilot:
        r=json.load((root/key/'gemma12b/result.json').open());assert r['n']==199 and r['em_correct']==132 and r['paired']
        assert (root/key/'budget.json').exists()
    commit,number=('785322d17',12033) if build=='build4' else ('4c92c5bfb7cab395af9fc0fe0939e34ae5083345',12695)
    cfg=dict(key=key,spec=models[key],groups=groups,hashes=hashes,archive_sha=sha(archive),commit=commit,build_number=number,ctx=str(ctx or {'d1':8192,'clef':4096}.get(key,32768)),ngl=str(ngl or (999 if key.startswith('td') else 99)))
    if not (Path('jobs')/name).exists():push(name,''.join(f'{k}={v!r}\n' for k,v in cfg.items())+Path('worker.py').read_text(),build)
    if queue_only:return api.kernels_status(ref(name)).status.name
    d=Path('downloads')/name
    if not (d/'serving.json').exists():
        if wait(name)!='COMPLETE':return False
    if not (d/'serving.json').exists():log(name,'нет serving.json');return False
    s=json.load((d/'serving.json').open());log(name,s['n'],s['errors'],s['elapsed_s'],s.get('failure','')[-400:]);assert s['groups']==groups
    if s.get('sha256')!=models[key][-1] or s.get('failure') or s['errors'] or s['n']!=(199 if groups==pilot else 2580):return False
    assert s['commit']==commit and s['build']==number
    dest=root/key;dest.mkdir(exist_ok=True)
    for g in groups:
        target=dest/g
        if (target/'result.json').exists():continue
        p=d/g/'scores.jsonl'
        if not p.exists() or any(x['error'] for x in rows(p)):return False
        result=compare(g,p)
        shutil.copytree(d/g,target);json.dump(result,(target/'result.json').open('x'),indent=2)
        log(name,g,'AUROC',result['auroc'],'risk',result['risk'])
    if groups==pilot and not (dest/'budget.json').exists():
        estimate=s['setup_s']+sum(x['elapsed_s'] for x in rows(d/groups[0]/'scores.jsonl'))*2580/199
        json.dump(dict(job=name,remaining_s=estimate,build=build), (dest/'budget.json').open('x'));log(key,'Оценка ещё 2580 строк, секунд',estimate)
    return True
alt='alt12695b'
def pilots():
    from report import report
    pending={k:k+'pilot' for k in models if not (root/k/'budget.json').exists()}
    last={};ready=False
    while pending:
        retry=any(k.startswith('td') for k in pending)
        names=[n for n in pending.values() if (Path('jobs')/n).exists()]
        if retry and not ready:names.append(alt)
        try:states={n:api.kernels_status(ref(n)).status.name for n in names}
        except Exception as exc:
            log('Проверка Kaggle',type(exc).__name__);time.sleep(45);continue
        for n,status in states.items():
            if last.get(n)!=status:log(n,status);last[n]=status
        if states.get(alt)=='COMPLETE':
            folder=Path('downloads')/alt
            if not (folder/'server.tgz').exists():assert wait(alt)=='COMPLETE'
            assert any('build 12695, commit 4c92c5bfb' in p.read_text() for p in folder.glob('*.log'))
            ready=True;report()
        elif states.get(alt) in ('ERROR','FAILED','CANCELLED'):
            if not (Path('downloads')/alt/'failure.log').exists():wait(alt)
        active=('RUNNING','PENDING','QUEUED','STARTING')
        slots=2-sum(s in active for n,s in states.items() if n!=alt)
        for k,n in list(pending.items()):
            build=alt if n.endswith('retry') else 'build4'
            if n not in states:
                if slots>0 and (build=='build4' or ready):
                    submit(k,pilot,n,build,queue_only=True);slots-=1
                continue
            if states[n] in active:continue
            if submit(k,pilot,n,build):del pending[k]
            elif k.startswith('td') and build=='build4':
                pending[k]=k+'retry';log(k,'Повтор на сборке',alt)
            else:
                log(k,'Пилот требует диагностики',n);del pending[k]
            report()
        if pending:time.sleep(45)
    return [k for k in models if (root/k/'budget.json').exists()]
def main():
    if not Path('downloads/build4/server.tgz').exists():
        if wait('build4')!='COMPLETE':raise RuntimeError('build4')
    passed=pilots()
    budgets={k:json.load((root/k/'budget.json').open()) for k in passed}
    costs={k:b['remaining_s'] for k,b in budgets.items()}
    free=remaining();log('Бюджет',costs,'доступно секунд',free)
    if len(passed)<4:log('Продолжаю с моделями, прошедшими пилот',passed)
    if sum(costs.values())+sum(json.load((Path('downloads')/b['job']/'serving.json').open())['elapsed_s'] for b in budgets.values())>14*3600:
        log('Прогноз больше 14 ч. По заданию решение об объёме оставлено до утра.');return
    for k in sorted(passed,key=costs.get):
        if all((root/k/g/'result.json').exists() for g in rest):continue
        if costs[k]+90>remaining():log(k,'не хватает квоты',remaining());continue
        submit(k,rest,k+'full',budgets[k].get('build','build4'))
if __name__=='__main__':
    import fcntl
    lock=open('run.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        main()
        Path('run.finished').touch()
    finally:
        from report import report
        report()
