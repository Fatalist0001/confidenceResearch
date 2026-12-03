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
