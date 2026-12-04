"""Split immutability and reproducible paired metrics, without network or arrays."""

import copy
import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hotpotqa_kaggle_readout as target


class KaggleReadoutTests(unittest.TestCase):
    def recipe(self):
        split = {'train_ids': [str(i) for i in range(300)],
                 'test_ids': [str(i) for i in range(300, 499)],
                 'inner_train_ids': [str(i) for i in range(240)],
                 'validation_ids': [str(i) for i in range(240, 300)],
                 'lambdas': [30., 300., 1000.]}
        anchor = {'fit': {'train_ids': split['train_ids']},
                  'test': [{'id': qid} for qid in split['test_ids']]}
        return split, copy.deepcopy(split), anchor

    def test_exact_recipe_is_accepted(self):
        target.validate_split(*self.recipe())

    def test_changed_lambda_is_rejected(self):
        split, reference, anchor = self.recipe()
        split['lambdas'] = [100., 300., 1000.]
        with self.assertRaisesRegex(ValueError, 'split changed'):
            target.validate_split(split, reference, anchor)

    def test_test_id_in_train_is_rejected_even_if_reference_also_changed(self):
        split, _, anchor = self.recipe()
        split['test_ids'][0] = split['train_ids'][0]
        anchor['test'] = [{'id': qid} for qid in split['test_ids']]
        with self.assertRaisesRegex(ValueError, 'invalid frozen'):
            target.validate_split(split, copy.deepcopy(split), anchor)

    def test_duplicate_validation_id_is_rejected(self):
        split, _, anchor = self.recipe()
        split['validation_ids'][1] = split['validation_ids'][0]
        with self.assertRaisesRegex(ValueError, 'duplicate split'):
            target.validate_split(split, copy.deepcopy(split), anchor)

    def test_committed_pairing_reproduces_all_methods_and_bootstrap(self):
        for name in ('qwen9b', 'nemotron4b', 'gemma12b', 'yandex8b'):
            with self.subTest(generator=name):
                directory = target.COMPARISONS / name
                report = target.hp.read_json(directory / 'result.json')
                proto = target.hp.read_json(directory / 'protocol.json')
                rows = target.hp.read_json(directory / 'paired_scores.json')
                self.assertEqual(target.hp.sha256(directory / 'protocol.json'), report['protocol_sha256'])
                self.assertEqual(target.hp.sha256(directory / 'paired_scores.json'), report['paired_scores_sha256'])
                self.assertEqual([r['id'] for r in rows], proto['readout_split']['test_ids'])
                self.assertTrue(set(proto['readout_split']['train_ids']).isdisjoint(r['id'] for r in rows))
                raw = target.series.indexed(target.saved.OUT / name)
                y = np.array([r['hotpot_em'] for r in rows])
                ix = np.array([r['row'] for r in rows])
                for method in ('adapted', 'frozen', 'logprob', 'negative_entropy', 'jev'):
                    values = np.array([r[method + '_score'] for r in rows])
                    self.assertEqual(target.saved.j.measure(y, values, ix), report[method])
                for row, request in zip(rows, proto['test']):
                    self.assertEqual(row['jev_score'], target.saved.j.jev_score(raw[row['id'], request['request_sha256']]))
                delta = target.saved.j.paired_deltas(y, np.array([r['adapted_score'] for r in rows]),
                                                    np.array([r['jev_score'] for r in rows]), ix)
                self.assertEqual(delta, report['paired'])
                readout_dir = target.READOUTS / name
                result = target.hp.read_json(readout_dir / 'result.json')
                with (readout_dir / 'test_scores.csv').open(encoding='utf-8', newline='') as f:
                    scores = list(csv.DictReader(f))
                self.assertEqual(target.hp.sha256(readout_dir / 'test_scores.csv'), result['scores']['sha256'])
                lookup = {r['id']: r for r in scores}
                for row in rows:
                    self.assertEqual(float(lookup[row['id']]['adapted_probe_logit']), row['adapted_score'])
                    self.assertEqual(float(lookup[row['id']]['frozen_probe_logit']), row['frozen_score'])


if __name__ == '__main__':
    unittest.main()
