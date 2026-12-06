"""Saved Kaggle artifacts must be checked before any paid/external judgment."""

import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jev_hotpot_kaggle as target


class KaggleJudgeArchiveTests(unittest.TestCase):
    def harmony_packet(self):
        import make_gptoss_prompt as builder
        inputs = [{'id': 'q1', 'question': 'Evidence paragraph.\nQuestion: who?\n' + target.hp.INSTRUCTION}]
        model = {'no_template': True, 'gpu_layers': 11, 'batch_rows': 8, 'context_size': 65536,
                 'prompt_date': '2026-10-21'}
        config = {'model': model, 'manifest': {'files': {
            'make_gptoss_prompt.py': {'sha256': target.hp.sha256(builder.__file__)}}}}
        prefix = builder.PREFIX.format(system=builder.SYSTEM_TEMPLATE.format(date=model['prompt_date']))
        rendered = [dict(inputs[0], question=prefix + builder.strip_instruction(inputs[0]['question']) + builder.SUFFIX)]
        return inputs, config, rendered

    def test_harmony_verified_separately_from_original_judge_evidence(self):
        inputs, config, rendered = self.harmony_packet()
        files = {'main.harmony.jsonl': json.dumps(rendered[0]).encode()}
        self.assertEqual(target.generation_inputs('gptoss20b', 'main', files, inputs, config), rendered)
        self.assertTrue(inputs[0]['question'].startswith('Evidence paragraph.'))

    def test_harmony_changed_evidence_is_rejected(self):
        inputs, config, rendered = self.harmony_packet()
        rendered[0]['question'] = rendered[0]['question'].replace('Evidence paragraph.', 'Changed evidence.')
        files = {'main.harmony.jsonl': json.dumps(rendered[0]).encode()}
        with self.assertRaisesRegex(ValueError, 'Harmony input differs'):
            target.generation_inputs('gptoss20b', 'main', files, inputs, config)

    def lfm_final_packet(self):
        import make_lfm_final_prompt as builder
        inputs = [{'id': 'q1', 'question': 'Evidence paragraph. ' + target.hp.INSTRUCTION}]
        config = {'model': {'no_template': True, 'prompt_builder': 'lfm_final'},
                  'manifest': {'files': {'make_lfm_final_prompt.py':
                                         {'sha256': target.hp.sha256(builder.__file__)}}}}
        rendered = [dict(inputs[0], question=builder.render(inputs[0]['question']))]
        return inputs, config, rendered

    def test_lfm_final_prompt_is_verified_separately_from_judge_evidence(self):
        inputs, config, rendered = self.lfm_final_packet()
        files = {'main.lfm-final.jsonl': json.dumps(rendered[0]).encode()}
        self.assertEqual(target.generation_inputs('lfm26b', 'main', files, inputs, config), rendered)
        self.assertEqual(inputs[0]['question'].count('<|im_start|>'), 0)

    def test_changed_lfm_final_evidence_is_rejected(self):
        inputs, config, rendered = self.lfm_final_packet()
        rendered[0]['question'] = rendered[0]['question'].replace('Evidence paragraph.', 'Changed evidence.')
        files = {'main.lfm-final.jsonl': json.dumps(rendered[0]).encode()}
        with self.assertRaisesRegex(ValueError, 'LFM final prompt differs'):
            target.generation_inputs('lfm26b', 'main', files, inputs, config)

    def thinking_packet(self):
        import lfm_reasoning as lr
        inputs = [{'id': 'q1', 'question': 'Evidence paragraph. ' + target.hp.INSTRUCTION}]
        reasoning = [{'id': 'q1', 'row': 0, 'status': 'ok', 'generated': True, 'truncated': True,
                      'answer': '<think>\nA little reasoning', 'pos_a': 1, 'pos_c': 9}]
        config = {'model': {'thinking_protocol': True},
                  'manifest': {'files': {'lfm_reasoning.py':
                                         {'sha256': target.hp.sha256(lr.__file__)}}}}
        prompts = target.final_prompt_rows(inputs, reasoning, 32)
        files = {
            'main.reasoning-prompt.jsonl':
                json.dumps(dict(inputs[0], question=lr.render_lfm_prompt(inputs[0]['question']))).encode(),
            'main-thinking/reasoning/meta.jsonl': json.dumps(reasoning[0]).encode(),
            'main-thinking/final-prompts.jsonl': json.dumps(prompts[0]).encode(),
        }
        return inputs, reasoning, config, files, prompts

    def test_thinking_final_prompts_are_rebuilt_from_saved_reasoning(self):
        inputs, reasoning, config, files, prompts = self.thinking_packet()
        self.assertEqual(target.generation_inputs('lfm12bthinking', 'main', files, inputs, config), prompts)
        self.assertTrue(prompts[0]['question'].endswith('</think>\nFinal answer:'))
        self.assertIn('A little reasoning', prompts[0]['question'])

    def test_changed_thinking_prompt_is_rejected(self):
        inputs, reasoning, config, files, prompts = self.thinking_packet()
        files['main.reasoning-prompt.jsonl'] = json.dumps(
            dict(inputs[0], question='changed evidence ' + target.hp.INSTRUCTION)).encode()
        with self.assertRaisesRegex(ValueError, 'reasoning prompt differs'):
            target.generation_inputs('lfm12bthinking', 'main', files, inputs, config)

    def packet(self, root, *, corrupt=False, extra=False, mismatch=False):
        data = b'original answer and states'
        manifest = {'out/main/meta.jsonl': {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}}
        serialized = json.dumps(manifest).encode()
        outside = root / 'manifest.json'
        outside.write_bytes(b'{}' if mismatch else serialized)
        packet = root / 'saved.zip'
        with zipfile.ZipFile(packet, 'x') as z:
            z.writestr('output-manifest-final.json', serialized)
            z.writestr('out/main/meta.jsonl', b'tampered answer' if corrupt else data)
            if extra:
                z.writestr('unlisted.json', '{}')
        return packet, outside

    def test_valid_packet_reads_without_extracting(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            packet, manifest = self.packet(root)
            files, records = target.verify_archive(packet, manifest)
            self.assertEqual(files['out/main/meta.jsonl'], b'original answer and states')
            self.assertEqual(set(files), set(records))
            self.assertFalse((root / 'out').exists())

    def test_corrupted_answer_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            packet, manifest = self.packet(Path(d), corrupt=True)
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                target.verify_archive(packet, manifest)

    def test_outer_manifest_must_match_saved_inner_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            packet, manifest = self.packet(Path(d), mismatch=True)
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                target.verify_archive(packet, manifest)

    def test_unlisted_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            packet, manifest = self.packet(Path(d), extra=True)
            with self.assertRaisesRegex(ValueError, 'unexpected/missing'):
                target.verify_archive(packet, manifest)
