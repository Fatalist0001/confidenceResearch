"""Offline fixed-split readouts and paired Jev comparison of saved Kaggle runs.

python pipeline/hotpotqa_kaggle_readout.py qwen9b nemotron4b
Imports byte-identical artifacts create-only; never generates or calls Jev.
"""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

import hotpotqa as hp
import hotpotqa_readout as readout
import jev_hotpot_kaggle as saved
import jev_hotpot_series as series
from probe_refit import score

OUT = hp.PIPELINE / 'out'
READOUTS = OUT / 'hotpotqa_kaggle_readouts_v1'
COMPARISONS = OUT / 'jev_hotpot_kaggle_comparison_v1'


def validate_split(split, reference, anchor):
    """Require the exact pre-generation series recipe, including all inner IDs."""
    hp.require(split == reference, 'pre-generation readout split changed')
    hp.require(split['train_ids'] == anchor['fit']['train_ids'] and
               split['test_ids'] == [r['id'] for r in anchor['test']], 'reference holdout changed')
    for key in ('train_ids', 'test_ids', 'inner_train_ids', 'validation_ids'):
        hp.require(len(split[key]) == len(set(split[key])), 'duplicate split IDs')
    hp.require(len(split['train_ids']) == 300 and len(split['test_ids']) == 199 and
               set(split['train_ids']).isdisjoint(split['test_ids']) and
               set(split['inner_train_ids']).isdisjoint(split['validation_ids']) and
               set(split['inner_train_ids']) | set(split['validation_ids']) == set(split['train_ids']) and
               split['lambdas'] == [30., 300., 1000.], 'invalid frozen readout recipe')


def import_files(files, manifest, tag, provenance):
    """Preflight all targets before copying; existing identical files stay untouched."""
    targets = []
    for name, blob in files.items():
        if name.startswith('out/'):
            relative = Path(name).relative_to('out')
            hp.require(relative.parts[0] in ('main_' + tag, 'pilot_' + tag), 'unexpected run target')
            target = OUT / relative
        else:
            target = provenance / name
        if target.exists():
            hp.require(target.is_file() and hp.sha256(target) == manifest[name]['sha256'],
                       'refuse changed import target: ' + str(target))
        targets.append((target, blob))
    for target, blob in targets:
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as f:
                f.write(blob)


def validate_determinism(name):
    """Repeat fitting without changing saved weights, scores or the test cohort."""
    dest = READOUTS / name
    result = hp.read_json(dest / 'result.json')
    proto = hp.read_json(dest / 'protocol.json')
    directory = OUT / result['run']
    meta = hp.read_jsonl(directory / 'meta.jsonl')
    with (directory / 'labels.csv').open(encoding='utf-8', newline='') as f:
        labels = list(csv.DictReader(f))
    hidden = np.load(directory / 'hidden_c.npy', mmap_mode='r', allow_pickle=False)
    eligible, _ = hp.primary_indices(meta, hidden, 0)
    ids = [meta[i]['id'] for i in eligible]
    y = np.asarray([int(labels[i]['hotpot_em']) for i in eligible])
    x = np.asarray(hidden[eligible, 0, :], dtype=np.float64)
    fit, test, logits, arrays = readout.fit_readout(x, y, ids, proto['readout_split'])
    hp.require(fit == result['fit'], 'repeated fit differs')
    with np.load(dest / 'adapted_model.npz', allow_pickle=False) as model:
        hp.require(all(np.array_equal(value, model[key]) for key, value in zip(('w', 'mu', 'sd'), arrays)),
                   'repeated weights or standardization differ')
    with (dest / 'test_scores.csv').open(encoding='utf-8', newline='') as f:
        records = [r for r in csv.DictReader(f) if r['analysis_included'] == '1']
    hp.require(test == [r['id'] for r in records] and
               np.array_equal(logits, [float(r['adapted_probe_logit']) for r in records]), 'repeated test scores differ')
    hp.write_json(dest / 'determinism_validation.json', {
        'passed': True, 'repeated_fit_matches': True, 'weights_mu_sd_array_equal': True,
        'lambda': fit['lambda'], 'test_n': len(test), 'model_sha256': hp.sha256(dest / 'adapted_model.npz'),
        'scores_sha256': hp.sha256(dest / 'test_scores.csv'),
        'note': 'Повторное обучение точно воспроизвело веса, стандартизацию и тестовые оценки; исходные артефакты сохранены.'})


def run(name):
    dest, comparison = READOUTS / name, COMPARISONS / name
    hp.assert_absent(dest, comparison)
    judge_rows, _, judge_protocol = saved.prepare(name)
    judge_dir = saved.OUT / name
    hp.require(hp.read_json(judge_dir / 'protocol.json') == judge_protocol, 'judge protocol drift')
    cache = series.indexed(judge_dir)
    hp.require(set(cache) == {(r['id'], r['request_sha256']) for r in judge_rows}, 'incomplete judge archive')
    judge_result = hp.read_json(judge_dir / 'result.json')
    archive, external_manifest, _ = saved.archive_paths(name)
    files, manifest = saved.verify_archive(archive, external_manifest)
    config = json.loads(files['execution-config.json'])
    original_protocol = json.loads(files['reference-series-protocol.json'])
    reference = hp.read_json(hp.PIPELINE / 'data/hotpotqa_series_v1/qwen9b/protocol.json')
    anchor = hp.read_json(saved.j.OUT / 'protocol.json')
    hp.require(files['split-reference.json'] == (saved.j.OUT / 'protocol.json').read_bytes(), 'archived split reference changed')
    split = original_protocol['readout_split']
    validate_split(split, reference['readout_split'], anchor)
    provenance = OUT / 'kaggle_hotpotqa_provenance_v1' / name
    import_files(files, manifest, config['tag'], provenance)
    saved.j.save_once(provenance / 'output-manifest-final.json', manifest)
    directory = OUT / ('main_' + config['tag'])
    meta = hp.read_jsonl(directory / 'meta.jsonl')
    with (directory / 'labels.csv').open(encoding='utf-8', newline='') as f:
        labels = list(csv.DictReader(f))
    hidden = np.load(directory / 'hidden_c.npy', mmap_mode='r', allow_pickle=False)
    eligible, reasons = hp.primary_indices(meta, hidden, 0)
    ids = [meta[i]['id'] for i in eligible]
    y = np.asarray([int(labels[i]['hotpot_em']) for i in eligible])
    x = np.asarray(hidden[eligible, 0, :], dtype=np.float64)
    fit, test, logits, (w, mu, sd) = readout.fit_readout(x, y, ids, split)
    source = OUT / saved.SOURCES[name] / 'probe_model.npz'
    probe = hp.load_probe_model(source)
    hp.require(probe['info']['point'] == 'C', 'source probe must use C')
    frozen, _ = hp.score_hidden(probe, hidden, eligible, [config['model']['layer']])
    by_id = {qid: (i, label, value) for qid, i, label, value in zip(ids, eligible, y, frozen)}
    adapted = dict(zip(test, logits))
    hp.require(test == [r['id'] for r in judge_rows], 'probe and judge cohorts differ')
    test_indices = np.asarray([by_id[qid][0] for qid in test])
    test_y = np.asarray([by_id[qid][1] for qid in test])
    values = {'adapted': np.asarray([adapted[qid] for qid in test]),
              'frozen': np.asarray([by_id[qid][2] for qid in test]),
              'logprob': np.asarray([meta[i]['logprobs'][0] for i in test_indices]),
              'negative_entropy': -np.asarray([meta[i]['entropies'][0] for i in test_indices]),
              'jev': np.asarray([saved.j.jev_score(cache[r['id'], r['request_sha256']]) for r in judge_rows])}
    hp.require(np.array_equal(test_y, [r['em'] for r in judge_rows]), 'judge/probe labels differ')
    hp.require(all(np.isfinite(v).all() for v in values.values()), 'nonfinite held-out score')
    measures = {method: saved.j.measure(test_y, v, test_indices) for method, v in values.items()}
    hp.require(measures['jev'] == judge_result['jev'], 'completed Jev metrics do not reproduce')
    restored = score(w, np.asarray(hidden[test_indices, 0, :], dtype=np.float64), mu, sd)
    hp.require(np.allclose(restored, values['adapted'], rtol=1e-12, atol=1e-12), 'saved-weight scores do not reproduce')
    feature = {'point': 'C', 'layer_id': config['model']['layer'], 'width': config['model']['width'],
               'source_run': saved.SOURCES[name], 'selection': 'canonical TriviaQA source; no target layer search'}
    proto = {'kind': 'hotpotqa_saved_kaggle_readout', 'generator': name, 'run': directory.name,
             'kernel': judge_protocol['kernel'], 'feature': feature, 'readout_split': split,
             'archive_sha256': hp.sha256(archive), 'source_probe': hp.fingerprint(source),
             'execution_config': hp.fingerprint(provenance / 'execution-config.json'),
             'split_reference': hp.fingerprint(provenance / 'split-reference.json'),
             'reference_series_protocol': hp.fingerprint(provenance / 'reference-series-protocol.json'),
             'judge_protocol': hp.fingerprint(judge_dir / 'protocol.json'),
             'artifacts': {p: hp.fingerprint(directory / p) for p in
                           ('config.json', 'meta.jsonl', 'labels.csv', 'hidden_c.npy', 'verify.json', 'gate.json')},
             'standardization': 'same local-series recipe: all eligible 300 target train rows, including inner validation; no test rows',
             'caveat': 'Adaptation uses target labels; zero-shot Jev and frozen transfer do not. Bootstrap conditional on fitted weights; no multiplicity correction.'}
    dest.mkdir(parents=True)
    hp.write_json(dest / 'protocol.json', proto)
    kept = {method: {test[i] for i in np.lexsort((test_indices, -values[method]))[:measures[method]['accepted']]}
            for method in ('adapted', 'frozen')}
    export = []
    for qid in split['test_ids']:
        i = next(r['row'] for r in meta if r['id'] == qid)
        export.append({'row': i, 'id': qid, 'hotpot_em': int(labels[i]['hotpot_em']),
                       'analysis_included': int(qid in adapted), 'analysis_reason': reasons[i],
                       'adapted_probe_logit': format(adapted[qid], '.17g') if qid in adapted else '',
                       'frozen_probe_logit': format(by_id[qid][2], '.17g') if qid in by_id else '',
                       **{method + '_retained': int(qid in kept[method]) if qid in adapted else ''
                          for method in ('adapted', 'frozen')}})
    hp.write_csv(dest / 'test_scores.csv', export)
    model_meta = dict(feature, layer=0, point='C', **{'lambda': fit['lambda'], 'label_column': 'hotpot_em'})
    with (dest / 'adapted_model.npz').open('xb') as f:
        np.savez(f, w=w, mu=mu, sd=sd, meta=np.array(json.dumps(model_meta)))
    methods = {}
    for method in ('adapted', 'frozen'):
        m = measures[method]
        methods[method] = {**hp.metrics(test_y, values[method], n_boot=hp.N_BOOT, seed=hp.SEED),
                           'retained': m['accepted'], 'wrong': m['wrong'], 'risk': m['risk']}
    result = {'kind': 'hotpotqa_fixed_holdout_scratch', 'run': directory.name,
              'protocol': hp.fingerprint(dest / 'protocol.json'), 'feature': feature, 'fit': fit,
              'planned_test': len(export), 'test_n': len(test), 'test_correct': int(test_y.sum()),
              'eligible_main': len(eligible), 'main_correct': sum(int(r['hotpot_em']) for r in labels),
              'scores': hp.fingerprint(dest / 'test_scores.csv'), 'model': hp.fingerprint(dest / 'adapted_model.npz'),
              'methods': methods, 'excluded_test_ids': [r['id'] for r in export if not r['analysis_included']],
              'implementation': hp.fingerprint(__file__)}
    hp.write_json(dest / 'result.json', result)
    comparison.mkdir(parents=True)
    hp.write_json(comparison / 'protocol.json', {**proto, 'readout': hp.fingerprint(dest / 'result.json'),
                  'judge_result': hp.fingerprint(judge_dir / 'result.json'),
                  'test': [{k: r[k] for k in ('id', 'row', 'request_sha256')} for r in judge_rows]})
    paired = [{'id': qid, 'row': int(i), 'hotpot_em': int(label),
               **{method + '_score': float(v[k]) for method, v in values.items()}}
              for k, (qid, i, label) in enumerate(zip(test, test_indices, test_y))]
    hp.write_json(comparison / 'paired_scores.json', paired)
    report = {'generator': name, 'n': len(test), 'em_correct': int(test_y.sum()), **measures,
              'paired': saved.j.paired_deltas(test_y, values['adapted'], values['jev'], test_indices),
              **{k: judge_result[k] for k in ('requested_model', 'reported_models', 'reused',
                  'new_successful_requests', 'new_input_tokens', 'raw_sha256')},
              'protocol_sha256': hp.sha256(comparison / 'protocol.json'),
              'paired_scores_sha256': hp.sha256(comparison / 'paired_scores.json')}
    hp.write_json(comparison / 'result.json', report)
    validate_determinism(name)
    print(json.dumps({'name': name, 'train_n': fit['train_n'], 'lambda': fit['lambda'], **report}, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('names', nargs='+', choices=tuple(saved.SOURCES))
    args = ap.parse_args()
    hp.require(len(args.names) == len(set(args.names)), 'duplicate model')
    for name in args.names:
        run(name)
