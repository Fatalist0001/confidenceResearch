"""Freeze model-specific HotpotQA transfers on the existing, audited 200+500 inputs.

python pipeline/hotpotqa_series.py hotpot-qwen2b
Generation, labeling, full verification and frozen scoring then use scripts/run.ps1.
"""

import argparse
import csv
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import hotpotqa as hp
from probe_refit import inner_val, stratified_split


ANCHOR = hp.PIPELINE / 'data/hotpotqa_qwen08_v2/protocol.json'
ANCHOR_SHA = 'f0f1f88cfc277247d97c37f2acf8ec8c0728a7b85a9121e8c9fcbf5d830d0657'
SPLIT = hp.PIPELINE / 'out/jev_hotpot_pilot_v1/protocol.json'
ANCHOR_SCORES = hp.PIPELINE / 'out/main_qwen08_q4_hotpotqa_v2/transfer_scores.csv'
MODELS = ('hotpot-qwen2b', 'hotpot-qwen4b', 'hotpot-qwen9b', 'hotpot-gemmae2b', 'hotpot-gemmae4b')


def reference_split():
    ref = hp.read_json(SPLIT)
    with ANCHOR_SCORES.open(encoding='utf-8', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['analysis_included'] == '1']
    ids = np.array([r['id'] for r in rows])
    y = np.array([int(r['hotpot_em']) for r in rows])
    rng = np.random.default_rng(1000)
    tr, te = stratified_split(y, 300, rng)
    hp.require(ids[tr].tolist() == ref['fit']['train_ids'] and ids[te].tolist() == [r['id'] for r in ref['test']],
               'reference train/test IDs changed')
    it, va = inner_val(y[tr], ref['fit']['val_fraction'], rng)
    return {'source': hp.fingerprint(SPLIT), 'train_ids': ids[tr].tolist(), 'test_ids': ids[te].tolist(),
            'inner_train_ids': ids[tr[it]].tolist(), 'validation_ids': ids[tr[va]].tolist(),
            'lambdas': ref['fit']['lambda_grid'], 'seed': 1000,
            'eligibility': 'intersect each fixed question set with completed rows of this generator; no replacements',
            'method': 'same scratch single-layer L2 readout, train-only scaling, validation AUROC, refit on train; top ceil(n_test/2), ties by row'}


def definition(profile):
    hp.require(profile in MODELS, 'not a local series profile')
    profiles = hp.read_json(hp.ROOT / 'profiles.json')
    p = profiles['profiles'][profile]
    evaluation = p['evaluation']
    source = evaluation['source_run']
    registered = hp.read_json(hp.ROOT / 'RUNS.json')['main_runs'][source]
    hp.require(registered['canonical'] and registered['status'] == 'valid' and registered['probe_status'] == 'complete',
               'source must be the canonical trained TriviaQA probe')
    src = hp.PIPELINE / 'out' / source
    cfg = hp.read_json(src / 'config.json')
    probe = hp.load_probe_model(src / 'probe_model.npz')
    info = probe['info']
    layer = cfg['layers'][info['layer']]
    hp.require(info['point'] == 'C' and info.get('layer_id', layer) == layer == registered['probe']['layer_id'] and
               len(probe['mu']) == cfg['n_embd'] and info['lambda'] == registered['probe']['lambda'], 'wrong source readout')
    flags = {'thinking': False, **profiles['defaults']['flags'], **p['flags']}
    hp.require(flags == {**hp.FLAGS, 'layers': str(layer)}, 'only the selected model layer varies')
    feature = {'model_name': cfg['model_name'], 'point': 'C', 'layer_id': layer, 'width': cfg['n_embd'],
               'n_layers': cfg['n_layers'], 'lambda': info['lambda']}
    return p, src, cfg, registered, flags, feature


def check_definition(protocol, path):
    p, src, cfg, _, flags, feature = definition(protocol['profile'])
    e = p['evaluation']
    hp.require(protocol['kind'] == hp.KIND and Path(path).resolve() == (hp.PIPELINE / e['protocol']).resolve() and
               protocol['feature'] == feature and protocol['flags'] == flags and
               protocol['prompt_expectation'] == p['prompt_expectation'], 'wrong series profile, flags, file or feature')
    hp.require(Path(protocol['source_probe']['path']).resolve() == src / 'probe_model.npz' and
               Path(protocol['source_config']['path']).resolve() == src / 'config.json' and
               Path(protocol['model']['path']).resolve() == Path(cfg['model']).resolve(), 'wrong series model or probe')
    hp.require(hp.sha256(ANCHOR) == protocol['anchor_sha256'] == ANCHOR_SHA and
               protocol['readout_split'] == reference_split(), 'source cohort or readout split changed')
    anchor = hp.read_json(ANCHOR)
    for stage in hp.COUNTS:
        frozen, original = protocol['stages'][stage], anchor['stages'][stage]
        hp.require(all(frozen[k] == original[k] for k in ('ids', 'input', 'questions')), 'questions/evidence differ from anchor')


def prepare(profile):
    p, src, cfg, registered, flags, feature = definition(profile)
    target = hp.PIPELINE / p['evaluation']['protocol']
    hp.assert_absent(target.parent)
    hp.require(hp.sha256(ANCHOR) == ANCHOR_SHA, 'original HotpotQA protocol changed')
    anchor = hp.read_json(ANCHOR)
    active = hp.read_json(hp.ROOT / 'PROJECT_STATE.json')['binaries']['active']
    exe, dump = (hp.ROOT / active[k] for k in ('exe', 'prompt_dump'))
    version = subprocess.run([str(exe), '--version'], capture_output=True, check=True, text=True)
    hp.require(f"build {active['build']}, commit {active['commit']}" in version.stdout + version.stderr,
               'active binary differs from the pinned build')
    for r in anchor['binary']['runtime']:
        hp.check_fingerprint(r)
    hp.require(anchor['binary']['commit'] == active['commit'] and anchor['binary']['build'] == active['build'],
               'different runtime from Qwen 0.8B anchor')
    stages = {}
    target.parent.mkdir(parents=True)
    for kind, orig in anchor['stages'].items():
        inp = hp.check_fingerprint(orig['input'], hp.PIPELINE / p['inputs'][kind]['source'])
        hp.check_fingerprint(orig['questions'], hp.PIPELINE / p['inputs'][kind]['questions'])
        tokens = target.parent / f'{kind}.tokens.jsonl'
        with tokens.open('xb') as out, tokens.with_suffix('.stderr.txt').open('xb') as err:
            subprocess.run([str(dump), cfg['model'], '--batch', str(inp)], stdout=out, stderr=err, check=True)
        counts = hp.check_token_counts(hp.read_jsonl(tokens), hp.read_jsonl(inp), **p['prompt_expectation'])
        stages[kind] = {**orig, 'tokens': hp.fingerprint(tokens), 'prompt_lengths': counts}
        print(f"{profile} {kind}: {counts['rows']} prompts, {counts['min']}..{counts['max']} tokens; first={counts['first_token']}")
    source_bin = {'commit': cfg['llama_cpp_commit'], 'build': cfg['llama_cpp_build']}
    caveat = (f"Source {source_bin['commit']}/{source_bin['build']}, {registered['prompt_regime']}; "
              f"HotpotQA {active['commit']}/{active['build']}, stock template with tokenizer BOS policy.")
    implementation = [hp.fingerprint(r['path']) for r in anchor['implementation']]
    implementation += [hp.fingerprint(__file__), hp.fingerprint(hp.PIPELINE / 'probe_refit.py')]
    protocol = {**anchor, 'schema_version': 2, 'profile': profile, 'anchor_sha256': ANCHOR_SHA,
                'frozen_at_utc': datetime.now(timezone.utc).isoformat(), 'flags': flags, 'feature': feature,
                'prompt_expectation': p['prompt_expectation'], 'source_probe': hp.fingerprint(src / 'probe_model.npz'),
                'source_probe_meta': hp.load_probe_model(src / 'probe_model.npz')['info'], 'source_config': hp.fingerprint(src / 'config.json'),
                'model': hp.fingerprint(cfg['model']), 'source_binary': source_bin, 'binary_caveat': caveat,
                'stages': stages, 'implementation': implementation, 'readout_split': reference_split(),
                'pilot_gate': p.get('pilot_gate', {})}
    check_definition(protocol, target)
    hp.write_json(target, protocol)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=MODELS)
    prepare(parser.parse_args().profile)
