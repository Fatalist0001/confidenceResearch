"""The series holdout uses the same questions for every generator, including missing answers."""

import sys
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hotpotqa as hp
from hotpotqa_readout import fit_l2_rows, fit_readout
from probe_refit import fit_l2
from hotpotqa_series import reference_split
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import hotpotqa_9b_pilot as budget


class SeriesTests(unittest.TestCase):
    def test_row_space_newton_reproduces_dense_steps_and_weights(self):
        rng = np.random.default_rng(324)
        x = rng.normal(size=(29, 86)) + .71
        x[:, -5:] = x[:, :5]  # intentionally rank deficient, with a nonzero intercept
        y = (x[:, 0] + .4*x[:, 2] > 1.4).astype(float)
        for lam in (30., 300., 1000.):
            for iters in (1, 3, 40):
                kwargs = dict(max_iter=iters, max_step=.18)
                np.testing.assert_allclose(fit_l2_rows(x, y, lam, **kwargs),
                                           fit_l2(x, y, lam, **kwargs), atol=1e-11, rtol=1e-11)

    def test_fixed_split_keeps_missing_ids_out_and_test_labels_cannot_change_fit(self):
        ids = list('abcdefghijklm')
        x = np.random.default_rng(12).normal(size=(len(ids), 5))
        y = np.array([i % 2 for i in range(len(ids))], dtype=float)
        split = {'train_ids': list('abcdefgXh'), 'test_ids': list('ikYm'),
                 'inner_train_ids': list('abcdeXf'), 'validation_ids': list('gh'), 'lambdas': [30., 300., 1000.]}
        fit, te, logits, params = fit_readout(x, y, ids, split)
        self.assertEqual(te, list('ikm'))
        self.assertEqual(fit['excluded_train_ids'], ['X'])
        y[8:] = 1 - y[8:]
        x[9] = 1e9  # ID j belongs to neither split
        again, _, z2, params2 = fit_readout(x, y, ids, split)
        self.assertEqual(fit, again)
        np.testing.assert_array_equal(logits, z2)
        for a, b in zip(params, params2):
            np.testing.assert_array_equal(a, b)

    def test_anchor_split_partitions_only_the_499_original_eligible_ids(self):
        split = reference_split()
        a, b, tr, va = (set(split[k]) for k in ('train_ids', 'test_ids', 'inner_train_ids', 'validation_ids'))
        self.assertEqual((len(a), len(b), len(va)), (300, 199, 60))
        self.assertTrue(a.isdisjoint(b) and tr.isdisjoint(va))
        self.assertEqual(tr | va, a)

    def test_gemma_bos_must_match_on_every_row(self):
        inputs = [{'id': 'a', 'question': 'q'}, {'id': 'b', 'question': 'r'}]
        tok = [{'row': i, 'id': r['id'], 'add_bos': True, 'bos_id': 2, 'first_token': 2,
                'n_prompt': 10, 'rendered_prompt': r['question']} for i, r in enumerate(inputs)]
        self.assertTrue(hp.check_token_counts(tok, inputs, add_bos=True, first_token=2)['add_bos'])
        tok[-1]['first_token'] = 0
        with self.assertRaisesRegex(ValueError, 'BOS'):
            hp.check_token_counts(tok, inputs, add_bos=True, first_token=2)

    def test_slow_9b_pilot_stops_only_its_own_tree_and_preserves_partial_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipeline = root / 'pipeline'
            out = pipeline / 'out'
            (out / 'source').mkdir(parents=True)
            model = str(root / 'model.gguf')
            hp.write_json(root / 'profiles.json', {'profiles': {'hotpot-qwen9b': {
                'pilot_gate': {'max_estimated_hours': .5}, 'evaluation': {'source_run': 'source', 'expected_rows': {'main': 500}}}}})
            hp.write_json(out / 'source/config.json', {'model': model})
            hp.write_json(out / 'prompt_example.pilot.json', {'passed': True, 'profile': 'hotpot-qwen9b', 'model': model})
            with patch.object(budget, 'ROOT', root), patch.object(budget, 'PIPELINE', pipeline), \
                 patch.object(subprocess, 'Popen') as popen, patch.object(subprocess, 'run') as kill:
                proc = popen.return_value
                proc.pid = 1234

                def wait(timeout):
                    if timeout == 30:
                        return 1
                    (out / 'pilot_example').mkdir()
                    (out / 'pilot_example/meta.jsonl').write_bytes(b'partial evidence\n')
                    (out / 'pilot_example.log').write_bytes(b'\r[30/200] ok=30 skipped=0 truncated=0  0.18 ex/s  ')
                    raise subprocess.TimeoutExpired('pilot', timeout)

                proc.wait.side_effect = wait
                with patch('builtins.print'):
                    self.assertEqual(budget.guarded_pilot('example'), 3)
                self.assertEqual(kill.call_args.args[0], ['taskkill', '/PID', '1234', '/T', '/F'])
                self.assertEqual((out / 'pilot_example/meta.jsonl').read_bytes(), b'partial evidence\n')
                report = hp.read_json(out / 'example.pilot_budget.json')
                self.assertEqual(report['decision'], 'below_speed_budget')
                self.assertFalse(report['main_allowed'])
                self.assertEqual(report['checks'][0]['rows'], 30)
