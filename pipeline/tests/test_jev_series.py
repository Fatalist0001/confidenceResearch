"""Cross-generator cache: only identical HTTP bodies may share a judgment."""

import hashlib
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hotpotqa as hp
import jev_hotpot_series as series
from jev_hotpot_series import j


class SeriesJevCacheTests(unittest.TestCase):
    def test_same_id_is_insufficient_and_second_pass_does_not_append_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            anchor = root / 'anchor'
            dest = root / 'series' / 'generator'
            anchor.mkdir()
            dest.mkdir(parents=True)

            def row(qid, text, ans):
                prompt = hp.PROMPT_PREFIX + '[1] Evidence\n' + text + '\n\nQuestion: Q?\n' + hp.INSTRUCTION
                body = j.wire_body(prompt, ans)
                return {'id': qid, 'request_sha256': hashlib.sha256(body).hexdigest()}

            old = [row('exact', 'Evidence.', 'Yes'), row('answer', 'Evidence.', 'Yes'), row('context', 'Old.', 'No')]
            new = [old[0], row('answer', 'Evidence.', 'yes'), row('context', 'New.', 'No')]
            proto = {'endpoint': j.ENDPOINT, 'model': j.MODEL, 'questions': j.QUESTIONS}
            hp.write_json(anchor / 'protocol.json', dict(proto, test=old))
            hp.write_json(dest / 'protocol.json', dict(proto, test=new))
            hp.write_jsonl(anchor / 'jev_scores.jsonl', [dict(r, model=j.MODEL, input_tokens=20,
                nouls={'answerable': .8, 'declines': .1, 'supported': .7}) for r in old])
            with patch.object(j, 'OUT', anchor), patch.object(series, 'OUT', root), patch.object(series, 'SERIES', dest.parent):
                missing = series.seed_cache(new, dest)
                self.assertEqual(missing, {(r['id'], r['request_sha256']) for r in new[1:]})
                cache = dest / 'jev_scores.jsonl'
                before = cache.read_bytes()
                records = hp.read_jsonl(cache)
                self.assertEqual([r['id'] for r in records], ['exact'])
                self.assertEqual(records[0]['reused_from']['sha256'], hp.sha256(anchor / cache.name))
                self.assertEqual(series.seed_cache(new, dest), missing)
                self.assertEqual(cache.read_bytes(), before)

    def test_different_service_or_recipe_cannot_supply_cached_scores(self):
        good = {'endpoint': j.ENDPOINT, 'model': j.MODEL, 'questions': j.QUESTIONS}
        for key in good:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'different judge'):
                series.validate_recipe(dict(good, **{key: 'changed'}))

    def test_archived_reports_replay_from_local_labels_and_original_api_rows(self):
        reports = sorted(series.SERIES.glob('*/result.json'))
        self.assertTrue(reports, 'expected completed series comparisons')
        live_keys = set(series.indexed(j.OUT))
        originals = {}
        for file in reports:
            with self.subTest(model=file.parent.name):
                dest = file.parent
                result = hp.read_json(file)
                proto = hp.read_json(dest / 'protocol.json')
                paired = hp.read_json(dest / 'paired_scores.json')
                raw = series.indexed(dest)
                exact = [(r['id'], r['request_sha256']) for r in proto['test']]
                self.assertEqual(set(exact), set(raw))
                self.assertEqual(hp.sha256(dest / 'jev_scores.jsonl'), result['raw_sha256'])
                self.assertEqual(hp.sha256(dest / 'protocol.json'), result['protocol_sha256'])
                local_file = series.READOUTS / dest.name / 'test_scores.csv'
                self.assertEqual(hp.sha256(local_file), proto['inputs_sha256']['test_scores'])
                with local_file.open(encoding='utf-8', newline='') as f:
                    local = [r for r in csv.DictReader(f) if r['analysis_included'] == '1']
                self.assertEqual([r['id'] for r in local], [r['id'] for r in paired])
                self.assertEqual([r['id'] for r in paired], [qid for qid, _ in exact])
                new_usage = []
                for key, r, source in zip(exact, paired, local):
                    rec = raw[key]
                    self.assertEqual((r['hotpot_em'], r['row']), (int(source['hotpot_em']), int(source['row'])))
                    for name in ('adapted_probe_logit', 'frozen_probe_logit'):
                        self.assertEqual(r[name], float(source[name]))
                    self.assertEqual(r['jev_accept_score'], j.jev_score(rec))
                    if 'reused_from' in rec:
                        origin = rec['reused_from']
                        path = series.OUT / origin['file']
                        if path not in originals:
                            originals[path] = hp.sha256(path), series.indexed(path.parent)
                        digest, archived = originals[path]
                        self.assertEqual(digest, origin['sha256'])
                        for field in ('model', 'nouls', 'input_tokens'):
                            self.assertEqual(rec[field], archived[key][field])
                    else:
                        self.assertNotIn(key, live_keys, 'duplicated live request for an identical full body')
                        live_keys.add(key)
                        new_usage.append(rec['input_tokens'])
                new_count = len(new_usage)
                new_tokens = sum(new_usage) if all(t is not None for t in new_usage) else None
                self.assertEqual((new_count, len(raw)-new_count, new_tokens),
                                 (result['new_successful_requests'], result['reused'], result['new_input_tokens']))
                y, idx, a, f, s = (np.array([r[k] for r in paired]) for k in
                    ('hotpot_em', 'row', 'adapted_probe_logit', 'frozen_probe_logit', 'jev_accept_score'))
                self.assertEqual((len(y), int(y.sum())), (result['n'], result['em_correct']))
                for method, values in [('adapted', a), ('frozen', f), ('jev', s)]:
                    diff = values[y == 1][:, None] - values[y == 0][None, :]
                    self.assertAlmostEqual(np.mean((diff > 0) + .5*(diff == 0)), result[method]['auroc'])
                    accepted = (len(y)+1)//2
                    keep = np.lexsort((idx, -values))[:accepted]
                    self.assertEqual((accepted, int((y[keep] == 0).sum())),
                                     (result[method]['accepted'], result[method]['wrong']))
                for key, value in j.paired_deltas(y, a, s, idx).items():
                    np.testing.assert_allclose(value, result['paired'][key], atol=1e-12, rtol=0)
