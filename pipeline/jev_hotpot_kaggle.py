"""Run the unchanged HotpotQA Jev recipe on verified, saved Kaggle answers.

python pipeline/jev_hotpot_kaggle.py qwen9b nemotron4b --mode run
No generation, readout fitting or changes to archived model outputs. One API worker.
"""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np

import hotpotqa as hp
import jev_hotpot_series as series

j = series.j
OUT = hp.PIPELINE / 'out/jev_hotpot_kaggle_v1'
STAMP = '20261203t061141z'
SOURCES = {'qwen9b': 'main_qwen35_9b_q4', 'nemotron4b': 'main_nemotron3nano4b_v2',
           'gemma12b': 'main_gemma4_12b_v3', 'yandex8b': 'main_yandexgpt5lite8b_q4'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_archive(archive, external_manifest):
    """Read an immutable saved-version archive; never extract or overwrite files."""
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        hp.require(len(names) == len(set(names)) and all(not n.startswith('/') and '..' not in Path(n).parts
                   and not Path(n).is_absolute() for n in names), 'duplicate or unsafe archive names')
        hp.require(z.read('output-manifest-final.json') == Path(external_manifest).read_bytes(), 'outer/inner manifest mismatch')
        manifest = json.loads(z.read('output-manifest-final.json'))
        hp.require(set(names) == set(manifest) | {'output-manifest-final.json'}, 'unexpected/missing archived files')
        files = {}
        for name, rec in manifest.items():
            blob = z.read(name)
            hp.require(len(blob) == rec['bytes'] and digest(blob) == rec['sha256'], 'archive hash mismatch: ' + name)
            files[name] = blob
    return files, manifest


def archive_paths(name):
    """Locate the immutable saved version shared by judge and readout checks."""
    hp.require(name in SOURCES, 'unsupported saved Kaggle model')
    directory = hp.ROOT / 'kaggle/hotpotqa_pair/out' / ('jev-import-' + name + '-v1')
    stamp = STAMP
    if name == 'gemma12b':
        stamp = '20261203t121026z'
        directory = hp.ROOT / 'kaggle/hotpotqa_pair/out/recovery-gemma12b-v1-20261204t053221z'
    elif name == 'yandex8b':
        stamp = '20261204t053221z'
        directory = hp.ROOT / 'kaggle/hotpotqa_pair/out/check-yandex8b-20261204T065855Z'
    archive = directory / ('hotpotqa-' + name + '_hotpotqa_kaggle_' + stamp + '-final.zip')
    return archive, directory / 'output-manifest-final.json', stamp


def prepare(name):
    archive, external_manifest, stamp = archive_paths(name)
    directory = archive.parent
    files, manifest = verify_archive(archive, directory / 'output-manifest-final.json')
    read = lambda path: json.loads(files[path])
    lines = lambda path: [json.loads(v) for v in files[path].splitlines() if v.strip()]
    config = read('execution-config.json')
    hp.require('FAILURE.json' not in files and 'SUCCESS.json' in files and config['name'] == name, 'not a successful matching run')
    plan_path = hp.ROOT / 'kaggle/hotpotqa_pair/submissions' / stamp.upper() / 'submission-plan.json'
    if not plan_path.exists():
        plan_path = hp.ROOT / 'kaggle/hotpotqa_pair/_build' / stamp.upper() / 'submission-plan.json'
    plan = hp.read_json(plan_path)
    planned = next(k['config'] for k in plan['kernels'] if k['name'] == name)
    hp.require(config == planned and read('source-manifest.json') == config['manifest'], 'runtime differs from submitted frozen configuration')
    source_dir = hp.PIPELINE / 'out' / SOURCES[name]
    source_cfg = hp.read_json(source_dir / 'config.json')
    registered = hp.read_json(hp.ROOT / 'RUNS.json')['main_runs'][SOURCES[name]]
    hp.require(registered['canonical'] and registered['status'] == 'valid', 'invalid source layer selection')
    model = config['model']
    hp.require((model['layer'], model['width'], model['n_layers']) ==
               (registered['probe']['layer_id'], source_cfg['n_embd'], source_cfg['n_layers']), 'wrong predetermined feature')
    for suffix, source in [('source-probe.npz', source_dir / 'probe_model.npz'),
                           ('source-config.json', source_dir / 'config.json')]:
        hp.require(config['manifest']['files'][name + '-' + suffix]['sha256'] == hp.sha256(source), 'canonical source fingerprint changed')
    anchor = hp.read_json(hp.PIPELINE / 'data/hotpotqa_qwen08_v2/protocol.json')
    summaries = {}
    for kind, n in [('pilot', 200), ('main', 500)]:
        path = 'out/' + kind + '_' + config['tag'] + '/'
        cfg, meta = read(path + 'config.json'), lines(path + 'meta.jsonl')
        inputs = hp.read_jsonl(hp.PIPELINE / 'data/hotpotqa_qwen08_v2' / (kind + '.jsonl'))
        questions = hp.read_jsonl(hp.PIPELINE / 'data/hotpotqa_qwen08_v2' / (kind + '.questions.jsonl'))
        for suffix, key in [('.jsonl', 'input'), ('.questions.jsonl', 'questions')]:
            fp = config['manifest']['files'][kind + suffix]
            hp.require(fp['sha256'] == anchor['stages'][kind][key]['sha256'] ==
                       hp.sha256(hp.PIPELINE / 'data/hotpotqa_qwen08_v2' / (kind + suffix)), 'question/evidence cohort changed')
        hp.require(len(meta) == cfg['n_examples'] == n and [r['id'] for r in meta] ==
                   [r['id'] for r in inputs] == anchor['stages'][kind]['ids'], 'incomplete/reordered generated rows')
        hp.require([r['row'] for r in meta] == list(range(n)) and all(r['split'] == 'test' and
                   r['dataset'] == 'hotpotqa' and r['status'] == 'ok' for r in meta), 'invalid rows/splits')
        hp.require(cfg['layers'] == [model['layer']] and cfg['n_layers_selected'] == 1 and
                   cfg['n_layers'] == model['n_layers'] and cfg['n_embd'] == model['width'] and
                   cfg['max_len'] == 8192 and cfg['max_new_tokens'] == 64 and cfg['generate'] and
                   cfg['template'] and not cfg['thinking'] and cfg['sampling']['type'] == 'raw_argmax' and
                   cfg['llama_cpp_commit'] == config['llama_short'] and cfg['llama_cpp_build'] == 12033,
                   'generation/runtime/layer drift')
        tokens = lines(kind + '.tokens.jsonl')
        hp.check_token_counts(tokens, inputs, add_bos=model['add_bos'], first_token=model['first_token'])
        hp.require(all(r['pos_a'] + 1 == t['n_prompt'] and r['pos_a'] <= r['pos_c'] == r['n_tokens'] - 1
                       and r['n_tokens'] <= 8192 for r, t in zip(meta, tokens)), 'state positions do not match rendered input')
        for point in ('a', 'c'):
            array = np.load(io.BytesIO(files[path + 'hidden_' + point + '.npy']), allow_pickle=False)
            hp.require(array.shape == (n, 1, model['width']) and array.dtype == np.float16 and
                       np.isfinite(array).all() and np.all(np.any(array != 0, axis=2)), 'invalid hidden states')
        labels = list(csv.DictReader(io.StringIO(files[path + 'labels.csv'].decode('utf-8'))))
        official = hp.label_rows(meta, questions)
        hp.require(len(labels) == n and all(r['id'] == g['id'] and int(r['hotpot_em']) == g['hotpot_em'] and
                   float(r['hotpot_f1']) == g['hotpot_f1'] and int(r['completed']) == g['completed']
                   for r, g in zip(labels, official)), 'official labels do not reproduce')
        hp.require(read(path + 'verify.json')['fails'] == 0 and read(path + 'gate.json')['passed'], 'failed verification or gate')
        summaries[kind] = {'n': n, 'em_correct': sum(r['hotpot_em'] for r in official),
                           'meta_sha256': manifest[path + 'meta.jsonl']['sha256']}
        if kind == 'main':
            main_meta, main_labels = meta, official
            valid_rows, _ = hp.primary_indices(main_meta, array, 0)
    reference = hp.read_json(j.OUT / 'protocol.json')
    series.validate_recipe(reference)
    lookup = {r['id']: r for r in main_meta}
    rows, candidates, excluded = [], [], []
    valid_rows = set(valid_rows)
    for r in reference['test']:
        rec = lookup[r['id']]
        hp.require(rec['row'] == r['row'], 'holdout row/ID mismatch')
        if rec['row'] not in valid_rows:
            excluded.append({'id': rec['id'], 'reason': hp.completion_reason(rec)})
            continue
        body = j.wire_body(inputs[rec['row']]['question'], rec['answer'])
        row = {'id': rec['id'], 'row': rec['row'], 'request_sha256': digest(body),
               'em': main_labels[rec['row']]['hotpot_em'], 'body': body}
        rows.append(row)
        candidates.append({k: v for k, v in row.items() if k != 'body'} | {'answer': rec['answer']})
    proto = {k: reference[k] for k in ('endpoint', 'model', 'questions', 'recipe', 'jev_accept_score', 'primary', 'secondary', 'intervals')}
    proto.update(study='jev_hotpot_kaggle_v1', generator=name,
                 kernel='odinodinodin/hotpotqa-' + name + '-' + stamp + '/1',
                 archive_sha256=hp.sha256(archive), output_manifest_sha256=hp.sha256(directory / 'output-manifest-final.json'),
                 source_manifest=config['manifest'], source_layer=model['layer'], summaries=summaries,
                 heldout_reference_sha256=hp.sha256(j.OUT / 'protocol.json'),
                 input_sha256=anchor['stages']['main']['input']['sha256'], planned=len(reference['test']),
                 exclusions=excluded, test=[{k: r[k] for k in ('id', 'row', 'request_sha256')} for r in rows],
                 caveat='Jev-only collection; fitted/frozen probe comparison is separate and not reported here.')
    return rows, candidates, proto


def run(name, mode):
    rows, candidates, proto = prepare(name)
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    j.save_once(dest / 'protocol.json', proto)
    j.save_once(dest / 'candidate_answers.json', candidates)
    extras = sorted(d for d in OUT.iterdir() if d.is_dir() and (d / 'result.json').exists())
    missing = series.seed_cache(rows, dest, additional_sources=extras)
    print(f'{name}: verified 200 pilot + 500 main states; {len(rows)} held-out; '
          f'{len(rows)-len(missing)} cached, {len(missing)} missing', flush=True)
    wanted = sorted(rows, key=lambda r: (r['id'], r['request_sha256']) not in missing) if mode == 'smoke' else rows
    for attempt in range(3):
        try:
            cache = j.collect(wanted, mode, dest)
            break
        except subprocess.CalledProcessError as exc:
            if exc.returncode not in (6, 7, 28, 52, 55, 56) or attempt == 2:
                raise
            print(f'{name}: transport error {exc.returncode}; will resume saved responses', flush=True)
            time.sleep(20 * (attempt + 1))
    if len(cache) != len(rows):
        print(f'{name}: {len(cache)}/{len(rows)} saved; collection pending', flush=True)
        return
    y, ix = (np.array([r[k] for r in rows]) for k in ('em', 'row'))
    scores = np.array([j.jev_score(cache[r['id']]) for r in rows])
    live = [r for r in cache.values() if 'reused_from' not in r]
    result = {'generator': name, 'n': len(rows), 'em_correct': int(y.sum()), 'jev': j.measure(y, scores, ix),
              'requested_model': j.MODEL, 'reported_models': sorted({r['model'] for r in cache.values()}),
              'new_successful_requests': len(live), 'reused': len(rows)-len(live),
              'new_input_tokens': sum(r['input_tokens'] for r in live) if all(r['input_tokens'] is not None for r in live) else None,
              'raw_sha256': hp.sha256(dest / 'jev_scores.jsonl'), 'protocol_sha256': hp.sha256(dest / 'protocol.json')}
    j.save_once(dest / 'result.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('names', nargs='+', choices=tuple(SOURCES))
    ap.add_argument('--mode', choices=('offline', 'smoke', 'run'), default='offline')
    args = ap.parse_args()
    hp.require(len(args.names) == len(set(args.names)), 'duplicate model')
    for i, name in enumerate(args.names):
        if i and args.mode != 'offline':
            time.sleep(12.2)
        run(name, args.mode)
