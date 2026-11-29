"""Finish reviewed series pilots one GPU at a time and send each ready readout to one Jev worker.

python scripts/finish_hotpotqa_series.py qwen4b gemmae2b gemmae4b
An already finished readout is reused. An existing incomplete run must be inspected.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / 'pipeline'
OUT = PIPELINE / 'out'
AVAILABLE = ('qwen2b', 'qwen4b', 'gemmae2b', 'gemmae4b')


def load(path):
    return json.loads(path.read_bytes())


def local(name, env):
    tag = name + '_hotpotqa_series_v1'
    main = OUT / ('main_' + tag)
    target = OUT / 'hotpotqa_readouts_v1' / name
    if (target / 'result.json').is_file():
        if load(target / 'result.json')['run'] != main.name:
            raise ValueError(f'{name}: existing readout belongs to a different generator')
        return
    if target.exists() or (main.exists() and not (main / 'transfer.json').is_file()):
        raise ValueError(f'{name}: found incomplete artifacts; inspect them before continuing')
    if not main.exists():
        prompt = load(OUT / f'prompt_{tag}.main.json')
        for stage in ('main', 'label', 'verify', 'transfer'):
            cmd = ['powershell', '-NoProfile', '-File', str(ROOT / 'scripts/run.ps1'), '-Stage', stage,
                   '-Profile', 'hotpot-' + name, '-Tag', tag, '-Model', prompt['model']]
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            text = proc.stdout.decode('utf-8', errors='replace')
            if proc.returncode:
                raise ValueError(f'{name}, {stage}, code {proc.returncode}: {text[-3000:]}')
            print(f"{name}: {stage} OK", flush=True)
    subprocess.run([sys.executable, str(PIPELINE / 'hotpotqa_readout.py'), '--run', str(main), '--out', str(target)],
                   cwd=ROOT, env=env, check=True)


def finish(names):
    if len(set(names)) != len(names):
        raise ValueError('duplicate generator in queue')
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', PYTHONIOENCODING='utf-8')
    failed = []
    # Only short generator names travel over this pipe. run.ps1 sends the binary's logs straight to disk.
    with subprocess.Popen([sys.executable, '-u', str(PIPELINE / 'jev_hotpot_series.py'), '-', 'run'],
                          cwd=ROOT, env=env, stdin=subprocess.PIPE, text=True) as judge:
        try:
            for name in names:
                try:
                    local(name, env)
                    judge.stdin.write(name + '\n')
                    judge.stdin.flush()
                    print(f'{name}: readout ready, queued for Jev', flush=True)
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    failed.append(name)
                    print(f'{name}: {exc}', file=sys.stderr, flush=True)
        finally:
            judge.stdin.close()
        code = judge.wait()
    if failed:
        print('Incomplete local stages:', ', '.join(failed), file=sys.stderr)
    return int(bool(failed or code))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='+', choices=AVAILABLE)
    sys.exit(finish(parser.parse_args().names))
