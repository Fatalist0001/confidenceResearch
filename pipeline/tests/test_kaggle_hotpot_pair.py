"""Check the remote pilot-to-main guard without using Kaggle or a GPU."""

import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pipeline'))


class KaggleHotpotPairTests(unittest.TestCase):
    def test_thinking_preparation_preserves_reasoning_final_and_extracted_replay(self):
        import hotpotqa as hp
        with tempfile.TemporaryDirectory() as d:
            g = self.runtime(d)
            g['CONFIG']['model'].update(layer=9, first_token=1, thinking_protocol=True)
            src = Path(d) / 'input'
            hp.write_jsonl(src / 'pilot.jsonl', [{'id': 'q1', 'question': 'Evidence. ' + hp.INSTRUCTION}])
            calls = []
            def command(args, log, timeout):
                calls.append(args)
                dest = Path(args[args.index('--out') + 1]);dest.mkdir()
                answer = '<think>\nA little reasoning' if dest.name == 'reasoning' else 'Correct answer\nExtra text'
                hp.write_jsonl(dest / 'meta.jsonl', [{'id': 'q1', 'row': 0, 'status': 'ok', 'generated': True,
                    'answer': answer, 'truncated': True, 'pos_a': 20, 'pos_c': 52,
                    'logprobs': [-.5], 'entropies': [.8]}])
            def diagnostic(args, **kwargs):
                rows = hp.read_jsonl(args[-1])
                for i, row in enumerate(rows):
                    kwargs['stdout'].write(json.dumps(dict(row=i, id=row['id'], add_bos=True,
                        bos_id=1, first_token=1, n_prompt=100, rendered_prompt=row['question'])) + '\n')
                return Mock(returncode=0)
            g['command'] = command
            with patch.object(g['subprocess'], 'run', side_effect=diagnostic):
                state = g['thinking_input'](src, 'pilot', 1000)
            rows = hp.read_jsonl(state)
            self.assertEqual(rows[0]['answer'], 'Correct answer')
            self.assertTrue(rows[0]['question'].endswith('</think>\nFinal answer:'))
            self.assertIn('Evidence.', rows[0]['question'])
            self.assertEqual([a[a.index('--max-new-tokens') + 1] for a in calls], ['32', '64'])
            self.assertNotIn('--no-template', calls[0])
            self.assertIn('--no-template', calls[1])
            self.assertEqual(rows[0]['final_logprobs'], [-.5])
            self.assertEqual(rows[0]['final_entropies'], [.8])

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

    def test_offload_run_over_two_hours_fits_session_budget(self):
        with tempfile.TemporaryDirectory() as d:
            g = self.runtime(d)
            g['CONFIG']['budget'].update(max_main_hours=None, kernel_timeout_s=32400)
            g['CONFIG']['model']['gpu_layers'] = 18
            g['stage'] = Mock(side_effect=[{'projected_main_hours': 5.0}, {'rows': 500}])
            with patch.object(g['time'], 'monotonic', return_value=g['START'] + 8000):
                g['run']()
            self.assertEqual([c.args[1] for c in g['stage'].call_args_list], ['pilot', 'main'])
            auth = json.loads((Path(d) / 'main-authorization.json').read_bytes())
            self.assertIsNone(auth['max_main_hours'])
            self.assertEqual(auth['gpu_layers'], 18)

    def test_no_main_limit_still_preserves_session_save_budget(self):
        with tempfile.TemporaryDirectory() as d:
            g = self.runtime(d)
            g['CONFIG']['budget'].update(max_main_hours=None, kernel_timeout_s=32400)
            g['stage'] = Mock(return_value={'projected_main_hours': 7.0})
            with patch.object(g['time'], 'monotonic', return_value=g['START'] + 8000):
                with self.assertRaisesRegex(RuntimeError, 'not enough session time'):
                    g['run']()
            self.assertEqual([c.args[1] for c in g['stage'].call_args_list], ['pilot'])
            g['archive'].assert_called_once_with('pilot')
            self.assertFalse((Path(d) / 'main-authorization.json').exists())

    def test_offload_changes_gpu_layers_but_keeps_single_ubatch_protocol(self):
        with tempfile.TemporaryDirectory() as d:
            g = self.runtime(d)
            g['CONFIG']['model'].update(layer=16, gpu_layers=18)
            g['CONFIG']['budget'].update(pilot_timeout_s=10800, kernel_timeout_s=32400)
            g['command'] = Mock(side_effect=RuntimeError('captured command'))
            with patch.object(g['time'], 'monotonic', return_value=g['START'] + 1000):
                with self.assertRaisesRegex(RuntimeError, 'captured command'):
                    g['stage'](Path(d) / 'input', 'pilot')
            args, _, timeout = g['command'].call_args.args
            self.assertEqual(args[args.index('-ngl') + 1], '18')
            self.assertEqual(args[args.index('--max-len') + 1], '8192')
            self.assertNotIn('-b', args)
            self.assertNotIn('-ub', args)
            self.assertEqual(timeout, 10800)

    def test_extended_pair_budget_requires_twenty_four_gpu_hours(self):
        prepare = runpy.run_path(str(ROOT / 'kaggle/hotpotqa_pair/prepare.py'))['prepare']
        with self.assertRaisesRegex(ValueError, '24 GPU-hour'):
            prepare(('gemma26b', 'yandex8b'), quota_hours=23.99)

    def test_existing_session_reserve_is_required_for_single_kernel(self):
        prepare = runpy.run_path(str(ROOT / 'kaggle/hotpotqa_pair/prepare.py'))['prepare']
        with self.assertRaisesRegex(ValueError, '23 GPU-hour'):
            prepare(('gptoss20b',), quota_hours=22.99, reserved_gpu_hours=18)

    def test_harmony_uses_raw_input_and_required_generation_flags(self):
        with tempfile.TemporaryDirectory() as d:
            g = self.runtime(d)
            g['CONFIG']['model'].update(layer=16, gpu_layers=11, no_template=True, batch_rows=8, context_size=65536)
            g['CONFIG']['budget'].update(pilot_timeout_s=3000, kernel_timeout_s=9000)
            g['command'] = Mock(side_effect=RuntimeError('captured command'))
            with self.assertRaisesRegex(RuntimeError, 'captured command'):
                g['stage'](Path(d) / 'input', 'pilot')
            args = g['command'].call_args.args[0]
            self.assertEqual(args[args.index('--batch') + 1], Path(d) / 'pilot.harmony.jsonl')
            self.assertIn('--no-template', args)
            self.assertEqual(args[args.index('--batch-rows') + 1], '8')
            self.assertEqual(args[args.index('-ngl') + 1], '11')
            self.assertEqual(args[args.index('-c') + 1], '65536')

    def test_multirow_context_too_small_fails_before_generation(self):
        with tempfile.TemporaryDirectory() as d:
            g = self.runtime(d)
            g['CONFIG']['model'].update(layer=16, batch_rows=8, context_size=8192)
            g['command'] = Mock()
            with self.assertRaisesRegex(RuntimeError, 'context per sequence'):
                g['stage'](Path(d) / 'input', 'pilot')
            g['command'].assert_not_called()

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

    def test_lfm_final_preserves_context_and_uses_raw_prompt_without_batch_override(self):
        import make_lfm_final_prompt as builder
        with tempfile.TemporaryDirectory() as d:
            g = self.runtime(d)
            g['CONFIG']['model'].update(layer=17, gpu_layers=99, no_template=True, prompt_builder='lfm_final')
            question = 'Paragraph [1]: content.\nQuestion: who?\nAnswer with just the answer, no explanation.'
            rendered = g['render_prompt'](question)
            self.assertEqual(rendered, builder.PREFIX + question + builder.SUFFIX)
            self.assertEqual(g['render_prompt'](rendered), rendered)
            self.assertEqual(rendered.count(question), 1)
            self.assertTrue(rendered.endswith('<think></think>\nFinal answer:'))
            g['CONFIG']['budget'].update(pilot_timeout_s=2400, kernel_timeout_s=7200)
            g['command'] = Mock(side_effect=RuntimeError('captured command'))
            with self.assertRaisesRegex(RuntimeError, 'captured command'):
                g['stage'](Path(d) / 'input', 'pilot')
            args = g['command'].call_args.args[0]
            self.assertEqual(args[args.index('--batch') + 1], Path(d) / 'pilot.lfm-final.jsonl')
            self.assertIn('--no-template', args)
            self.assertNotIn('--batch-rows', args)
            self.assertNotIn('-b', args)
            self.assertNotIn('-ub', args)
