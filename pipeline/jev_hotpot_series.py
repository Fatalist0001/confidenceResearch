"""Paired Jev verification for completed HotpotQA generator/readout runs.

python pipeline/jev_hotpot_series.py qwen2b [offline|smoke|run]
One sequential gateway worker; generations and local readouts can run concurrently.
Only byte-identical judge requests may share a response between generators.
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time

import numpy as np

import jev_hotpot_pilot as j
from hotpotqa import read_json, read_jsonl, require, sha256

OUT = j.HERE / 'out'
SERIES = OUT / 'jev_hotpot_series_v1'
READOUTS = OUT / 'hotpotqa_readouts_v1'
NAMES = ('qwen2b', 'qwen4b', 'gemmae2b', 'gemmae4b')


def validate_recipe(proto):
    require((proto['endpoint'], proto['model'], proto['questions']) == (j.ENDPOINT, j.MODEL, j.QUESTIONS),
            'different judge service, model or questions')


def prepare(name):
    directory = READOUTS / name
    readout = read_json(directory / 'result.json')
    run = OUT / readout['run']
    src = read_json(readout['protocol']['path'])
    require(src['profile'] == 'hotpot-' + name and src['schema_version'] == 2 and
            read_json(run / 'verify.json')['fails'] == 0 and read_json(run / 'gate.json')['passed'],
            'no matching verified main run')
    hashes = {'readout': sha256(directory / 'result.json'), 'test_scores': sha256(directory / 'test_scores.csv'),
              'protocol': sha256(readout['protocol']['path']), 'input': sha256(j.INPUT),
              'meta': sha256(run / 'meta.jsonl'), 'transfer': sha256(run / 'transfer.json')}
    require(hashes['test_scores'] == readout['scores']['sha256'] and hashes['protocol'] == readout['protocol']['sha256'] and
            hashes['input'] == src['stages']['main']['input']['sha256'] and hashes['transfer'] == readout['transfer']['sha256'] and
            hashes['meta'] == read_json(run / 'transfer.json')['artifacts']['meta.jsonl']['sha256'], 'readout/input provenance changed')
    anchor = read_json(j.OUT / 'protocol.json')
    validate_recipe(anchor)
    with (directory / 'test_scores.csv').open(encoding='utf-8', newline='') as f:
        records = list(csv.DictReader(f))
    require([r['id'] for r in records] == src['readout_split']['test_ids'] == [r['id'] for r in anchor['test']] and
            set(readout['fit']['train_ids']).isdisjoint(r['id'] for r in records), 'holdout mismatch or train/test leakage')
    inputs, meta = read_jsonl(j.INPUT), read_jsonl(run / 'meta.jsonl')
    rows = []
    for r, frozen in zip(records, anchor['test']):
        i = int(r['row'])
        require(i == frozen['row'] == meta[i]['row'] and inputs[i]['id'] == r['id'] == meta[i]['id'], 'row/ID mismatch')
        if r['analysis_included'] == '0':
            continue
        require(r['analysis_included'] == '1' and meta[i]['status'] == 'ok' and meta[i]['generated'] and
                not meta[i]['truncated'], 'incomplete test answer')
        body = j.wire_body(inputs[i]['question'], meta[i]['answer'])
        rows.append({'id': r['id'], 'row': i, 'body': body, 'request_sha256': hashlib.sha256(body).hexdigest(),
                     'em': int(r['hotpot_em']), 'adapted': float(r['adapted_probe_logit']), 'frozen': float(r['frozen_probe_logit'])})
    require(len(set(r['id'] for r in rows)) == len(rows) == readout['test_n'] and
            sum(r['em'] for r in rows) == readout['test_correct'], 'mismatched readout sample')
    proto = {k: anchor[k] for k in ('endpoint', 'model', 'questions', 'recipe', 'jev_accept_score', 'primary', 'secondary', 'intervals')}
    proto.update(study='jev_hotpot_series_v1', generator=name, run=run.name, inputs_sha256=hashes,
                 planned=len(records), exclusions=readout['excluded_test_ids'],
                 fit={'lambda': readout['fit']['lambda'], 'train_n': readout['fit']['train_n'], 'feature': readout['feature']},
                 cache='match full HTTP body SHA-256 and question ID under the same endpoint and model',
                 test=[{k: r[k] for k in ('id', 'row', 'request_sha256')} for r in rows])
    return rows, proto


def indexed(directory):
    protocol = read_json(directory / 'protocol.json')
    validate_recipe(protocol)
    expected = {r['id']: r['request_sha256'] for r in protocol['test']}
    path = directory / 'jev_scores.jsonl'
    if (directory / 'result.json').is_file():
        report = read_json(directory / 'result.json')
        if 'raw_sha256' in report:
            require(sha256(path) == report['raw_sha256'] and sha256(directory / 'protocol.json') == report['protocol_sha256'],
                    f'{directory.name}: completed judge archive changed')
    records = read_jsonl(path) if path.exists() else []
    require(len(set(r['id'] for r in records)) == len(records), f'{directory.name}: duplicate cached ID')
    result = {}
    for r in records:
        require(expected.get(r['id']) == r['request_sha256'], f'{directory.name}: stale cached request')
        j.jev_score(r)
        result[r['id'], r['request_sha256']] = r
    return result


def seed_cache(rows, dest, additional_sources=()):
    existing = indexed(dest)
    missing = {(r['id'], r['request_sha256']) for r in rows} - set(existing)
    sources = [j.OUT] + sorted(d for d in SERIES.iterdir() if d != dest and d.is_dir() and (d / 'result.json').is_file())
    sources += [d for d in additional_sources if d != dest]
    for source in sources:
        if not missing:
            break
        available = indexed(source)
        hits = missing.intersection(available)
        if not hits:
            continue
        file = source / 'jev_scores.jsonl'
        origin = {'file': file.relative_to(OUT).as_posix(), 'sha256': sha256(file)}
        with (dest / 'jev_scores.jsonl').open('a', encoding='utf-8', newline='\n') as f:
            for key in sorted(hits):
                r = {k: available[key][k] for k in ('id', 'request_sha256', 'model', 'nouls', 'input_tokens')}
                f.write(json.dumps(dict(r, reused_from=origin), allow_nan=False) + '\n')
        missing -= hits
    return missing


def compare(rows, cache, dest, proto):
    y, idx, a, f = (np.array([r[k] for r in rows]) for k in ('em', 'row', 'adapted', 'frozen'))
    raw = [cache[r['id']] for r in rows]
    s = np.array([j.jev_score(r) for r in raw])
    paired = [{'id': r['id'], 'row': r['row'], 'hotpot_em': r['em'], 'adapted_probe_logit': r['adapted'],
               'frozen_probe_logit': r['frozen'], 'jev_accept_score': float(v)} for r, v in zip(rows, s)]
    measures = {name: j.measure(y, values, idx) for name, values in [('adapted', a), ('frozen', f), ('jev', s)]}
    local = read_json(READOUTS / proto['generator'] / 'result.json')
    for name in ('adapted', 'frozen'):
        r, other = measures[name], local['methods'][name]
        require(r['accepted'] == other['retained'] and r['wrong'] == other['wrong'] and
                abs(r['auroc'] - other['auroc']) < 1e-12, 'local comparator does not reproduce')
    live = [r for r in raw if 'reused_from' not in r]
    result = {'generator': proto['generator'], 'n': len(rows), 'em_correct': int(y.sum()), **measures,
              'paired': j.paired_deltas(y, a, s, idx), 'requested_model': j.MODEL,
              'reported_models': sorted({r['model'] for r in raw}), 'reused': len(raw)-len(live),
              'new_successful_requests': len(live), 'new_input_tokens': sum(r['input_tokens'] for r in live)
              if all(r['input_tokens'] is not None for r in live) else None,
              'protocol_sha256': sha256(dest / 'protocol.json'), 'raw_sha256': sha256(dest / 'jev_scores.jsonl')}
    j.save_once(dest / 'paired_scores.json', paired)
    j.save_once(dest / 'result.json', result)
    print(json.dumps(result, indent=2), flush=True)


def run(name, mode):
    rows, proto = prepare(name)
    dest = SERIES / name
    dest.mkdir(parents=True, exist_ok=True)
    j.save_once(dest / 'protocol.json', proto)
    missing = seed_cache(rows, dest)
    print(f'{name}: {len(rows)} held-out, {len(rows)-len(missing)} saved, {len(missing)} missing', flush=True)
    if missing and mode == 'smoke':  # smoke must actually test the first uncached request
        rows_for_api = sorted(rows, key=lambda r: (r['id'], r['request_sha256']) not in missing)
    else:
        rows_for_api = rows
    for attempt in range(3):
        try:
            cache = j.collect(rows_for_api, mode, dest)
            break
        except subprocess.CalledProcessError as exc:
            if exc.returncode not in (6, 7, 28, 52, 55, 56) or attempt == 2:
                raise
            print(f'curl transport error {exc.returncode}; resuming saved responses after backoff', flush=True)
            time.sleep(20 * (attempt + 1))
    if len(cache) == len(rows):
        compare(rows, cache, dest, proto)
    else:
        print(f'{name}: {len(cache)}/{len(rows)} saved', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('generator', choices=(*NAMES, '-'), help='generator, or - for ready names on stdin')
    ap.add_argument('mode', choices=('offline', 'smoke', 'run'), default='offline', nargs='?')
    args = ap.parse_args()
    if args.generator != '-':
        run(args.generator, args.mode)
    else:
        # The producer can keep generating the next model's answers while one API worker
        # drains this pipe. No directory polling and no concurrent gateway requests.
        failed = False
        finished = None
        for line in sys.stdin:
            name = line.strip().lstrip('\ufeff')
            if not name:
                continue
            require(name in NAMES, f'unexpected generator in ready queue: {name!r}')
            if finished is not None and args.mode != 'offline':
                time.sleep(max(0., 12.2 - (time.monotonic() - finished)))
            try:
                run(name, args.mode)
            except (OSError, ValueError, subprocess.SubprocessError, SystemExit) as exc:
                failed = True
                print(f'{name}: {exc}; already saved scores retained', file=sys.stderr, flush=True)
            finished = time.monotonic()
        sys.exit(int(failed))
