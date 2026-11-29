"""Run only the Qwen 9B pilot through run.ps1 with a bounded GPU time budget (Windows)."""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / 'pipeline'
sys.path.insert(0, str(PIPELINE))
from hotpotqa import assert_absent, read_json, require, write_json


def guarded_pilot(tag):
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', tag), 'invalid run tag')
    profile = read_json(ROOT / 'profiles.json')['profiles']['hotpot-qwen9b']
    e = profile['evaluation']
    source = read_json(PIPELINE / 'out' / e['source_run'] / 'config.json')
    pilot = PIPELINE / 'out' / f'pilot_{tag}'
    log = pilot.parent / (pilot.name + '.log')
    prompt = read_json(pilot.parent / f'prompt_{tag}.pilot.json')
    require(prompt['passed'] and prompt['profile'] == 'hotpot-qwen9b' and
            Path(prompt['model']).resolve() == Path(source['model']).resolve(), 'wrong 9B pilot prompt record')
    decision = PIPELINE / 'out' / f'{tag}.pilot_budget.json'
    assert_absent(pilot, log, decision)
    limit = profile['pilot_gate']['max_estimated_hours'] * 3600
    main = e['expected_rows']['main']
    threshold = main / limit
    cmd = ['powershell', '-NoProfile', '-File', str(ROOT / 'scripts/run.ps1'), '-Stage', 'pilot',
           '-Profile', 'hotpot-qwen9b', '-Tag', tag, '-Model', prompt['model']]
    checks = []
    start = time.monotonic()
    process = subprocess.Popen(cmd, cwd=ROOT)
    # Check actual binary progress at explicit deadlines; allow initialization overhead.
    for deadline in (180, 360, 540, 810):
        try:
            code = process.wait(timeout=max(0, deadline - (time.monotonic() - start)))
        except subprocess.TimeoutExpired:
            code = None
        data = log.read_bytes() if log.exists() else b''
        progress = re.findall(rb'\[(\d+)/200\] ok=\d+ skipped=\d+ truncated=\d+\s+([\d.]+) ex/s', data)
        rows, rate = (int(progress[-1][0]), float(progress[-1][1])) if progress else (0, 0.)
        checks.append({'elapsed_s': round(time.monotonic() - start, 1), 'rows': rows, 'ex_per_s': rate,
                       'projected_main_minutes': round(main / rate / 60, 2) if rate else None})
        if code is not None:
            reason = 'completed' if code == 0 else 'runner_failure'
            break
        if rows == 200:
            code = process.wait()  # GPU stage finished; let the runner complete its CPU verification
            reason = 'completed' if code == 0 else 'runner_failure'
            break
        stalled = len(checks) > 1 and rows == checks[-2]['rows']
        if rate < threshold or stalled or deadline == 810:
            reason = ('no_progress' if not rows else 'below_speed_budget' if rate < threshold
                      else 'stalled_progress' if stalled else 'wall_time_budget')
            # Terminate only this pilot runner and the binary it launched. Leave the partial directory intact.
            subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], check=True, capture_output=True)
            process.wait(timeout=30)
            code = 3
            break
    report = {'profile': 'hotpot-qwen9b', 'tag': tag, 'max_main_minutes': limit / 60,
              'min_ex_per_s': threshold, 'checks': checks, 'decision': reason, 'main_allowed': code == 0}
    write_json(decision, report)
    print(json.dumps(report), flush=True)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', required=True)
    sys.exit(guarded_pilot(parser.parse_args().tag))
