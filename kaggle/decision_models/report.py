from analyze import *
from kg import api,log,datetime
import subprocess,platform,importlib.metadata
def read(p):return json.loads(p.read_text())
def write(p,data):
    tmp=p.with_suffix('.tmp');tmp.write_text(data if isinstance(data,str) else json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)
def verdict(ci,sign):
    if ci[0]<=0<=ci[1]:return 'включает 0'
    return 'лучше' if ci[0]*sign>0 else 'хуже'
def report():
    now=datetime.datetime.now(datetime.timezone.utc).isoformat();models=read(Path('models.json'));controls=read(root/'controls.json')
    q=api.quota_view().gpu_quota;hours=q.time_used.total_seconds()/3600
    results={};summary=[];pairs=[];timing=[];details=[]
    for key,(_,rev,filename,_,digest) in models.items():
        runs={p.parent.name:read(p) for p in Path('downloads').glob(key+'*/serving.json')}
        res={p.parent.name:read(p) for p in sorted((root/key).glob('*/result.json'))};results[key]=res
        n=sum(x['n'] for x in res.values());elapsed=sum(x['elapsed_s'] for x in runs.values());errors=sum(x['errors'] for x in runs.values())
        if runs:
            (root/key).mkdir(exist_ok=True);write(root/key/'serving.json',dict(runs=runs,n=n,errors=errors,elapsed_s=elapsed))
        timing.append(f'|{key}|{n}|{2779-n}|{errors if runs else "—"}|{round(elapsed,1) if runs else "—"}|')
        details.append(f'- **{key}** `{filename}` · SHA-256 `{digest}` · '+('сверен при загрузке' if any(s.get('sha256')==digest for s in runs.values()) else 'ожидаемый хеш Hugging Face'))
        for job,s in runs.items():
            details.append(f'  - {job} `{s["commit"]}` build {s["build"]} · `{" ".join(s["args"])}`')
            if s.get('failure'):details.append('  - Сбой `'+s['failure'].strip().splitlines()[-1][:250]+'`')
        for g,r in res.items():
            summary.append(f"|{key}|{g}|{r['n']}|{r['em_correct']}|{r['auroc']:.4f}|{r['wrong']}/{r['accepted']}|{r['risk']:.4f}|")
            for k,v in r['paired'].items():
                cells=[]
                for metric,sign in [('auroc',1),('risk',-1)]:
                    ci=v[metric+'_ci95'];cells.append(f"{v[metric+'_delta']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] {verdict(ci,sign)}")
                pairs.append('|'+ '|'.join([key,g,k]+cells)+'|')
    lines=['# HotpotQA · модели принятия решений','',f'Срез {now}. Проверено {len(summary)} из 56 пар. По счётчику Kaggle с начала работы списано {hours:.3f} GPU-ч. Бронирование активных сессий учитывается отдельно.','', 'Репозиторий `dac99ee`. Проверены SHA-256 parquet, восстановленного main.jsonl и 2580 запросов Jev. Для qwen08 использованы 199 строк transfer_scores.csv из transfer.json по тем же ID. Доступна только замороженная проба. Для четырёх серийных генераторов logprob и отрицательная энтропия получены из первых элементов logprobs и entropies в meta.jsonl.', '', '## Выполнение','', 'Пилоты и последующие прогоны разделены, чтобы до продолжения проверить метрики на сервере. Время включает подготовку в завершённых сессиях моделей. Ошибки суммируются по попыткам.','', '|Модель|Проверено|Осталось|Ошибки|Секунды|','|---|---:|---:|---:|---:|',*timing,'',*details,'','## Результаты','', '|Модель|Генератор|n|Верных|AUROC|Ошибки в верхней половине|Риск|','|---|---|---:|---:|---:|---:|---:|',*summary,'','## Контрольные методы','', 'В ячейках указаны AUROC и риск.','', '|Генератор|adapted|frozen|logprob|negative entropy|Jev|','|---|---:|---:|---:|---:|---:|']
    for g,b in controls.items():lines.append('|'+g+'|'+'|'.join(f"{b[k]['auroc']:.4f} / {b[k]['risk']:.4f}" if k in b else '—' for k in ['adapted','frozen','logprob','negative_entropy','jev'])+'|')
    lines+=['','## Выводы по парным сравнениям','', 'Разность рассчитана как оценка модели минус оценка контрольного метода. Выше AUROC и ниже риск означают лучший результат. Указаны парные 95% интервалы по вопросам, 1000 выборок, seed 42. Если интервал включает ноль, преимущество не установлено.' if pairs else 'Проверенных оценок новых моделей пока нет. Сравнение ещё невозможно.','', '|Модель|Генератор|Метод|Δ AUROC и 95% ДИ|Δ риска и 95% ДИ|','|---|---|---|---|---|',*pairs]
    lines[4:4]=['Сборка llama.cpp `785322d17`, build 12033, CUDA 13 для двух T4. В первой попытке CMake не нашёл CUDA::cuda_driver, во второй ldconfig не нашёл libcuda.so.1. С третьей попытки включён GGML_CUDA_NO_VMM=ON. Сборка остановилась при проверке неполного комплекта файлов веб-интерфейса. В четвёртой попытке отключены LLAMA_USE_PREBUILT_UI и LLAMA_BUILD_UI. Исходники llama.cpp не менялись.','']
    archive=Path('downloads/build4/server.tgz')
    build_files=[archive,*archive.parent.glob('*.log')]
    if archive.exists() and any('build 12033, commit 785322d17' in p.read_text() for p in build_files[1:]):
        lines[6:6]=[f'Четвёртая сборка завершена. В журнале `llama-server --version` подтверждены build 12033 и commit `785322d17`. SHA-256 архива `server.tgz` — `{sha(archive)}`.','']
    if Path('jobs/alt12695').exists():
        alt_dir=Path('downloads/alt12695')
        build_files.extend(alt_dir.glob('*'))
        retry_dir=Path('downloads/alt12695b')
        build_files.extend(retry_dir.glob('*'))
        retry_archive=retry_dir/'server.tgz'
        if retry_archive.is_file() and any('build 12695, commit 4c92c5bfb' in p.read_text() for p in retry_dir.glob('*.log')):
            lines[6:6]=[f'Резервная сборка `alt12695b` завершена. `llama-server --version` подтвердил build 12695 и commit `4c92c5bfb`. SHA-256 архива `server.tgz` — `{sha(retry_archive)}`.','']
        lines[6:6]=['Сборка `alt12695` остановилась на 24% из-за отсутствия `nvml.h`. Для повторной сборки `alt12695b` добавлен пакет NVIDIA `cuda_nvml_dev` с проверкой SHA-256.','']
        build_files.extend(Path('downloads').glob('td*/server.log'))
        lines[6:6]=['Первая попытка T-Decision-0.8B остановилась до обработки вопросов. SHA-256 весов совпал. Сервер ожидал `blk.0.ssm_beta.weight`, а в заголовках обеих моделей T-Decision обнаружен объединённый `blk.0.ssm_beta_alpha.weight`. Для повтора запущена сборка рекомендованной авторами версии `4c92c5bfb` (12695) с поддержкой этого формата на CPU с компиляцией CUDA для T4. Попытки без оценок не включены в метрики.','']
    budget={k:read(root/k/'budget.json')['remaining_s']/3600 for k in models if (root/k/'budget.json').exists() and 'gemma12b' in results[k]}
    if budget:
        lines[6:6]=['## Прогноз по пилотам','','Расчёт на 2580 дополнительных строк с учётом запуска сервера, в GPU-часах.','',*[f'- {k} — {v:.3f}' for k,v in budget.items()],'']
        total=sum(budget.values())+sum(read(Path('downloads')/read(root/k/'budget.json')['job']/'serving.json')['elapsed_s']/3600 for k in budget)
        lines[10:10]=[f'Для {len(budget)} из {len(models)} моделей с проверенным пилотом суммарный прогноз с учётом пилотов составляет {total:.3f} GPU-ч.','']
        if total>14:
            lines[10:10]=['**Прогноз превышает 14 GPU-часов.** Полные прогоны отложены до решения об объёме исследования.','']
    write(root/'SUMMARY.md','\n'.join(lines)+'\n');write(root/'comparison.json',dict(results=results,controls=controls,gpu_hours=hours,as_of=now,estimated_full_stage_hours=budget))
    files=[p for p in root.rglob('*') if p.is_file() and p.name!='manifest.json']+list(Path('jobs').glob('*/*.py'))+list(Path('.').glob('*.py'))+[inputs/'manifest.json',Path('repo/work/build_decision_inputs.py')]
    files.extend(p for p in build_files if p.is_file())
    write(root/'manifest.json',dict(as_of=now,repo=subprocess.check_output(['git','-C','repo','rev-parse','HEAD'],text=True).strip(),python=platform.python_version(),numpy=np.__version__,kaggle=importlib.metadata.version('kaggle'),models=models,sha256={str(p):sha(p) for p in files}))
    log('Обновлён SUMMARY.md, проверено пар',len(summary),'GPU-ч',hours)
if __name__=='__main__':report()
