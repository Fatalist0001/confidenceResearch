"""Check the remote pilot-to-main guard without using Kaggle or a GPU."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]


class KaggleHotpotPairTests(unittest.TestCase):
    def runtime(self, directory):
        config = {'tag': 'unit-test', 'name': 'unit', 'model': {'file': 'unused.gguf'},
                  'budget': {'max_main_hours': 2., 'kernel_timeout_s': 14400,
                             'quota_before_hours': 30.}}
        env = runpy.run_path(str(ROOT / 'kaggle/hotpotqa_pair/runtime.py'),
                             init_globals={'CONFIG': config})
        # runpy returns a copy; use the functions' actual globals for replacements.
        g = env['run'].__globals__
        g['WORK'] = Path(directory)
        g['setup'] = Mock(return_value=Path(directory))
        g['prompts'] = Mock()
        g['archive'] = Mock()
        for f in ('series-protocol.json', 'anchor-protocol.json', 'split-reference.json'):
            (Path(directory) / f).write_text('{}')
        # Separate mounted input root to exercise the real copies.
        src = Path(directory) / 'input'
        src.mkdir()
        for f in ('series-protocol.json', 'anchor-protocol.json', 'split-reference.json'):
            (Path(directory) / f).replace(src / f)
        g['setup'].return_value = src
        return g

    def test_failed_pilot_never_starts_main(self):
        with tempfile.TemporaryDirectory() as d:
            g = self.runtime(d)
            g['stage'] = Mock(side_effect=RuntimeError('bad states'))
            with self.assertRaisesRegex(RuntimeError, 'bad states'):
                g['run']()
            self.assertEqual([c.args[1] for c in g['stage'].call_args_list], ['pilot'])
            self.assertFalse((Path(d) / 'main-authorization.json').exists())

    def test_slow_pilot_is_archived_but_does_not_start_main(self):
        with tempfile.TemporaryDirectory() as d:
            g = self.runtime(d)
            g['stage'] = Mock(return_value={'projected_main_hours': 2.1})
            with self.assertRaisesRegex(RuntimeError, 'too slow'):
                g['run']()
            self.assertEqual([c.args[1] for c in g['stage'].call_args_list], ['pilot'])
            g['archive'].assert_called_once_with('pilot')

    def test_good_pilot_starts_main_and_records_authorization(self):
        with tempfile.TemporaryDirectory() as d:
            g = self.runtime(d)
            g['stage'] = Mock(side_effect=[{'projected_main_hours': .25}, {'rows': 500}])
            g['run']()
            self.assertEqual([c.args[1] for c in g['stage'].call_args_list], ['pilot', 'main'])
            auth = json.loads((Path(d) / 'main-authorization.json').read_bytes())
            self.assertTrue(auth['pilot_passed'])
            self.assertFalse(auth['jev_called'])
            self.assertTrue((Path(d) / 'SUCCESS.json').is_file())

    def test_archive_contains_arrays_and_hashes_but_no_recursive_zip(self):
        with tempfile.TemporaryDirectory() as d:
            g = self.runtime(d)
            (Path(d) / 'hidden_c.npy').write_bytes(b'test-states')
            (Path(d) / 'old.zip').write_bytes(b'old')
            env = runpy.run_path(str(ROOT / 'kaggle/hotpotqa_pair/runtime.py'),
                                init_globals={'CONFIG': g['CONFIG']})
            env['archive'].__globals__['WORK'] = Path(d)
            env['archive']('test')
            import zipfile
            with zipfile.ZipFile(Path(d) / 'hotpotqa-unit-test-test.zip') as z:
                self.assertEqual(z.read('hidden_c.npy'), b'test-states')
                self.assertNotIn('old.zip', z.namelist())
                self.assertIn('output-manifest-test.json', z.namelist())
