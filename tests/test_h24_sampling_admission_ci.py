"""Exact reviewed successor identities; no Core/GPU dependency or blanket admission."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import audit_modular_new_sampling as gate  # noqa: E402


class H24ReviewedSource(unittest.TestCase):
    def setUp(self):
        self.baseline = json.loads(gate.BASELINE.read_text(encoding='utf8'))
        self.path = 'tests/fixtures/h24_reviewed_sampling_source.json'
        self.review = json.loads((ROOT / self.path).read_text(encoding='utf8'))

    def copy_root(self, root):
        h27_path = 'tests/fixtures/h27_reviewed_sampling_source.json'
        h27 = json.loads((ROOT / h27_path).read_text(encoding='utf8'))
        pika_path = 'tests/fixtures/pika_flex_source.json'
        pika = json.loads((ROOT / pika_path).read_text(encoding='utf8'))
        dual_path = 'tests/fixtures/pika_two_pass_source.json'
        dual = json.loads((ROOT / dual_path).read_text(encoding='utf8'))
        compat_path = 'tests/fixtures/core_compat_20261031_source.json'
        compat = json.loads((ROOT / compat_path).read_text(encoding='utf8'))
        november_path = 'tests/fixtures/nov05_reviewed_sampling_source.json'
        november = json.loads((ROOT / november_path).read_text(encoding='utf8'))
        nov12_path = 'tests/fixtures/nov12_sampling_source.json'
        nov12 = json.loads((ROOT / nov12_path).read_text(encoding='utf8'))
        audio_path = 'tests/fixtures/nov16_audio_handoff_source.json'
        audio = json.loads((ROOT / audio_path).read_text(encoding='utf8'))
        clock_path = 'tests/fixtures/nov17_audio_clock_source.json'
        clock = json.loads((ROOT / clock_path).read_text(encoding='utf8'))
        release_path = 'tests/fixtures/release_1_106_sampling_source.json'
        release = json.loads((ROOT / release_path).read_text(encoding='utf8'))
        sulphur_path = 'tests/fixtures/sulphur_corrector_source.json'
        sulphur = json.loads((ROOT / sulphur_path).read_text(encoding='utf8'))
        for name in [gate.community.RECORD, *self.review['files'], self.path, 'tests/fixtures/h21_reviewed_sampling_1_102.json',
                     *h27['files'], h27_path, *pika['files'], pika_path, *dual['files'], dual_path,
                     *compat['files'], compat_path, *november['files'], november_path,
                     *nov12['files'], nov12_path, *audio['files'], audio_path,
                     *clock['files'], clock_path, *sulphur['files'], sulphur_path, 'tests/fixtures/sulphur_corrector_paths_source.json', 'tests/fixtures/qnorm_motion_source.json',
                         'h3_t8/qnorm_motion.py', 'h3_t8/nodes_motion_qnorm.py', *release['files'], release_path]:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)

    def test_exact_current_delta_passes_and_unknown_or_mutated_calls_fail(self):
        self.assertEqual(gate.guard(ROOT, self.baseline)['status'], 'pass')
        live = gate.discover(ROOT)
        changed = deepcopy(live)
        selected = next(row for row in changed if row['path'] == self.review['reviewed_sites'][0]['path'])
        selected['call_sha256'] = '0' * 64
        with patch.object(gate, 'discover', return_value=changed):
            self.assertEqual(gate.guard(ROOT, self.baseline)['status'], 'fail')
        unknown = dict(live[-1], path='h3_t8/unreviewed_future.py', symbol='Future.sample')
        with patch.object(gate, 'discover', return_value=live + [unknown]):
            self.assertEqual(gate.guard(ROOT, self.baseline)['new_sites'], 1)

    def test_changed_and_missing_sources_fail_without_reusing_human_acceptance(self):
        with tempfile.TemporaryDirectory(prefix='h24-source-review-') as directory:
            root = Path(directory)
            self.copy_root(root)
            self.assertIsNotNone(gate._h24_review(root))
            target = root / 'h3_t8/director_generation.py'
            original = target.read_bytes()
            target.write_bytes(original + b'\n# unreviewed change\n')
            with self.assertRaisesRegex(ValueError, 'source/workflow changed'):
                gate._h24_review(root)
            target.write_bytes(original)
            target.unlink()
            with self.assertRaisesRegex(ValueError, 'source/workflow changed'):
                gate._h24_review(root)

    def test_previous_hash_cannot_relabel_a_different_release(self):
        with tempfile.TemporaryDirectory(prefix='h24-parent-review-') as directory:
            root = Path(directory)
            self.copy_root(root)
            changed = deepcopy(self.review)
            changed['previous_files']['h3_t8/director_generation.py'] = '0' * 64
            (root / self.path).write_text(json.dumps(changed), encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'different H21 source binding'):
                gate._h24_review(root)

    def test_reviewed_bytes_cannot_be_applied_to_an_unrelated_call_baseline(self):
        with self.assertRaisesRegex(ValueError, 'different baseline'):
            gate.reviewed_h24_sites(ROOT, [])


if __name__ == '__main__':
    unittest.main()
