"""Score a verified HotpotQA series run using the fixed 300/199 reference split, offline.

Usage: python pipeline/hotpotqa_readout.py --run pipeline/out/main_<tag> --out <new-dir>
The immutable frozen-transfer directory and the source weights are read-only.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import hotpotqa as hp
from probe_refit import score, sigmoid


def fit_l2_rows(x, y, lam, max_iter=40, max_step=2., tol=1e-6):
    """Same Newton/IRLS update as fit_l2; solve the weighted ridge system in n rows, not D features."""
    n, d = x.shape
    gram = x @ x.T
    diag = np.diag_indices(n)
    w = np.zeros(d + 1)
    for _ in range(max_iter):
        logits = w[0] + x @ w[1:]
        p = sigmoid(logits)
        weights = np.maximum(p * (1. - p), 1e-6)
        working_y = logits + (y - p) / weights
        # beta = X.T @ alpha; the unpenalized intercept imposes sum(alpha)=0.
        system = gram.copy()
        system[diag] += lam / weights
        u, v = np.linalg.solve(system, np.column_stack((working_y, np.ones(n)))).T
        intercept = u.sum() / v.sum()
        step = np.r_[intercept, x.T @ (u - intercept * v)] - w
        norm = np.linalg.norm(step)
        if norm > max_step:
            step *= max_step / norm
        w += step
        if min(norm, max_step) < tol:
            break
    return w


def fit_readout(x, y, ids, split):
    lookup = {qid: i for i, qid in enumerate(ids)}
    train = [qid for qid in split['train_ids'] if qid in lookup]
    test = [qid for qid in split['test_ids'] if qid in lookup]
    hp.require(len(lookup) == len(ids) and not set(train).intersection(test), 'duplicate IDs or train/test leakage')
    tr = [lookup[qid] for qid in train]
    local = {qid: i for i, qid in enumerate(train)}
    inner, val = ([local[qid] for qid in split[key] if qid in local]
                  for key in ('inner_train_ids', 'validation_ids'))
    hp.require(not set(inner).intersection(val) and sorted(inner + val) == list(range(len(tr))), 'bad inner split')
    xt, yt = x[tr], y[tr]
    hp.require(len(set(yt[inner])) == len(set(yt[val])) == 2, 'inner train and validation must contain both classes')
    mu, sd = xt.mean(axis=0), xt.std(axis=0) + 1e-8
    z = (xt - mu) / sd
    candidates = []
    for lam in split['lambdas']:
        w = fit_l2_rows(z[inner], yt[inner], lam)
        candidates.append({'lambda': lam, 'val_auroc': float(hp.auroc(yt[val], score(w, z[val], 0., 1.)))})
    lam = max(candidates, key=lambda r: r['val_auroc'])['lambda']  # first lambda in grid wins a tie
    w = fit_l2_rows(z, yt, lam)
    te = np.asarray([lookup[qid] for qid in test], dtype=int)
    logits = score(w, x[te], mu, sd)
    hp.require(np.isfinite(logits).all(), 'invalid adapted logits')
    fit = {'train_ids': train, 'validation_ids': [train[i] for i in val], 'train_n': len(train),
           'train_positive': int(yt.sum()), 'val_grid': candidates, 'lambda': lam,
           'excluded_train_ids': [qid for qid in split['train_ids'] if qid not in lookup]}
    return fit, test, logits, (w, mu, sd)


def run(directory, out):
    hp.assert_absent(out)
    runner = hp.read_json(directory / 'runner.json')
    protocol_path = Path(runner['evaluation']['protocol'])
    protocol = hp.read_json(protocol_path)
    transfer = hp.read_json(directory / 'transfer.json')
    hp.require(protocol['schema_version'] == 2 and hp.sha256(protocol_path) ==
               runner['evaluation']['protocol_sha256'].lower() == transfer['protocol']['sha256'], 'protocol mismatch')
    hp.require(hp.read_json(directory / 'verify.json')['fails'] == 0 and hp.read_json(directory / 'gate.json')['passed'],
               'failed verification or quality gate')
    for name, rec in transfer['artifacts'].items():
        hp.check_fingerprint(rec, directory / name)
    scores_path = hp.check_fingerprint(transfer['scores'], directory / 'transfer_scores.csv')
    with scores_path.open(encoding='utf-8', newline='') as f:
        all_rows = list(csv.DictReader(f))
    by_id = {r['id']: r for r in all_rows}
    hp.require(list(by_id) == protocol['stages']['main']['ids'] and len(by_id) == len(all_rows), 'wrong evaluation IDs')
    rows = [r for r in all_rows if r['analysis_included'] == '1']
    hidden = np.load(directory / 'hidden_c.npy', mmap_mode='r', allow_pickle=False)
    x = hidden[[int(r['row']) for r in rows], 0, :].astype(np.float64)
    y = np.array([int(r['hotpot_em']) for r in rows], dtype=float)
    ids = [r['id'] for r in rows]
    split = protocol['readout_split']
    fit, test, logits, (w, mu, sd) = fit_readout(x, y, ids, split)
    test_logits = dict(zip(test, logits))
    test_rows = sorted((by_id[qid] for qid in test), key=lambda r: int(r['row']))
    test_y = np.array([int(r['hotpot_em']) for r in test_rows])
    hp.require(len(set(test_y)) == 2, 'held-out set must have both classes')
    scores = {'adapted': np.array([test_logits[r['id']] for r in test_rows]),
              'frozen': np.array([float(r['frozen_probe_logit']) for r in test_rows])}
    measures, selected = {}, {}
    for name, values in scores.items():
        retained = hp.retained_accuracy(test_y, values)
        selected[name] = {test_rows[i]['id'] for i in np.argsort(-values, kind='stable')[:retained['retained']]}
        measures[name] = {**hp.metrics(test_y, values, n_boot=hp.N_BOOT, seed=hp.SEED), **retained,
                          'wrong': retained['retained'] - retained['correct'], 'risk': 1 - retained['accuracy']}
    export = []
    for qid in split['test_ids']:
        r = by_id[qid]
        export.append({'row': int(r['row']), 'id': qid, 'hotpot_em': int(r['hotpot_em']),
                       'analysis_included': int(r['analysis_included']), 'analysis_reason': r['analysis_reason'],
                       'adapted_probe_logit': format(test_logits[qid], '.17g') if qid in test_logits else '',
                       'frozen_probe_logit': r['frozen_probe_logit'],
                       **{name + '_retained': int(qid in kept) if qid in test_logits else '' for name, kept in selected.items()}})
    out.mkdir(parents=True)
    hp.write_csv(out / 'test_scores.csv', export)
    meta = {'point': 'C', 'layer': 0, 'layer_id': protocol['feature']['layer_id'], 'lambda': fit['lambda'],
            'label_column': 'hotpot_em', 'standardization': 'target train only', 'fit_on': directory.name}
    with (out / 'adapted_model.npz').open('xb') as f:
        np.savez(f, w=w, mu=mu, sd=sd, meta=np.array(json.dumps(meta)))
    result = {'kind': 'hotpotqa_fixed_holdout_scratch', 'run': directory.name, 'protocol': hp.fingerprint(protocol_path),
              'transfer': hp.fingerprint(directory / 'transfer.json'), 'implementation': hp.fingerprint(__file__),
              'feature': protocol['feature'], 'fit': fit, 'planned_test': len(export), 'test_n': len(test_y),
              'test_correct': int(test_y.sum()), 'scores': hp.fingerprint(out / 'test_scores.csv'),
              'model': hp.fingerprint(out / 'adapted_model.npz'), 'methods': measures,
              'excluded_test_ids': [r['id'] for r in export if not r['analysis_included']]}
    hp.write_json(out / 'result.json', result)
    print(f"{directory.name}: train {fit['train_n']}, test {len(test_y)}, lambda {fit['lambda']}; "
          + '; '.join(f"{k} AUROC {m['auroc']:.4f}, {m['wrong']}/{m['retained']} errors" for k, m in measures.items()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    run(args.run.resolve(), args.out.resolve())
