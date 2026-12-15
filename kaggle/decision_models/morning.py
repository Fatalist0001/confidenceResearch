from report import report,root,Path,read,sha,write,log
from kg import api,ref
import shutil
from datetime import datetime, timezone, timedelta
d=root/datetime.now(timezone(timedelta(hours=3))).strftime('morning-%Y%m%d')
if d.exists():
    raise SystemExit(f'Срез уже существует: {d}')
report()
d.mkdir()
for name in ['SUMMARY.md','comparison.json','manifest.json']:
    shutil.copy2(root/name,d/name)
with (d/'SUMMARY.md').open('a') as f:
    print('\n## Состояние заданий Kaggle к 06:00 МСК\n',file=f)
    for p in sorted(Path('jobs').iterdir()):
        try:status=api.kernels_status(ref(p.name)).status.name
        except Exception as exc:status=type(exc).__name__
        print('-',p.name,status,file=f)
manifest=read(d/'manifest.json')
manifest['sha256']={str(d/n):sha(d/n) for n in ['SUMMARY.md','comparison.json']}
write(d/'manifest.json',manifest)
assert all(sha(Path(p))==v for p,v in read(d/'manifest.json')['sha256'].items())
log('Утренний срез сохранён и проверен',d)
