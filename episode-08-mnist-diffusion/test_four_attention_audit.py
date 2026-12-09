"""Audit guards and ordering; preflight NEVER draws the reserved real bank."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import diffusion as d
import pilot_fours as p
import four_attention_audit as a


class AttentionAuditPreflightTests(unittest.TestCase):
    def test_scope_and_existing_output_guards_before_loading(self):
        with patch.object(a.candidate, 'load_generator', side_effect=AssertionError('No load')):
            with patch.object(a.q, 'audit_noise', side_effect=AssertionError('Bank remains reserved')):
                for state, reason, output in [('unknown', 'test', a.OUTPUT), ('raw', '', a.OUTPUT),
                                               ('raw', 'test', a.OUTPUT.parent / 'other')]:
                    with self.assertRaises(ValueError):
                        a.run(state, reason, output)
                with patch.object(Path, 'exists', return_value=True):
                    with self.assertRaises(FileExistsError):
                        a.run('raw', 'test')

    def test_persisted_decision_precedes_mock_draw_without_actual_reserved_seed(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'unseen200'
            def fake_draw(seed):
                saved = json.loads((output / 'selection_before_audit.json').read_text())
                self.assertEqual((seed, saved['audit_seed'], saved['state_kind']), (730043, 730043, 'raw'))
                self.assertFalse(saved['training_or_retuning_permitted'])
                return torch.zeros(200, 1, 28, 28)
            empty = torch.nn.Identity().eval()
            with patch.object(a, 'OUTPUT', output), \
                 patch.object(a.candidate, 'load_generator', return_value=empty), \
                 patch.object(a.q, 'load_generator', return_value=empty), \
                 patch.object(p, 'file_sha256', return_value='mock_hash'), \
                 patch.object(a.q, 'audit_noise', side_effect=fake_draw), \
                 patch.object(p, 'generate', return_value=torch.zeros(200, 1, 28, 28)), \
                 patch.object(d, 'load_mnist', return_value=(torch.zeros(6, 1, 28, 28), torch.zeros(6, dtype=torch.long))), \
                 patch.object(p, 'four_split_ids', return_value=(torch.tensor([0, 1, 2]), torch.tensor([3, 4, 5]))), \
                 patch.object(p, 'nearest_training', return_value={'mock_only': True}), \
                 patch.object(a.q, 'save_page'):
                report = a.run('raw', 'mock ordering test only', output)
            self.assertEqual(report['audit_count'], 200)
            self.assertTrue((output / 'audit.pt').is_file())


CACHE = a.OUTPUT / 'audit.pt'


@unittest.skipUnless(CACHE.is_file(), 'Only after development-bank quality gate and frozen state selection')
class RecordedAttentionAuditTests(unittest.TestCase):
    def test_all200_paired_samples_regenerate_without_optimizer(self):
        torch.set_num_threads(4)
        recorded = torch.load(CACHE, map_location='cpu', weights_only=True)
        self.assertTrue(torch.equal(recorded['generation_noise'], a.q.audit_noise(730043)))
        with patch.object(torch.optim, 'Adam', side_effect=AssertionError('No audit training')):
            model = a.candidate.load_generator(recorded['report']['state_kind'])
            baseline = a.q.load_generator('residual', 'raw')
            self.assertTrue(torch.equal(p.generate(model, recorded['generation_noise']), recorded['selected_samples']))
            self.assertTrue(torch.equal(p.generate(baseline, recorded['generation_noise']), recorded['baseline_samples']))

    def test_protected_inputs_and_fragmentation_records_match(self):
        recorded = torch.load(CACHE, map_location='cpu', weights_only=True)
        report = recorded['report']
        self.assertTrue(all(p.file_sha256(Path(path)) == value
                            for path, value in report['protected_inputs_sha256'].items()))
        self.assertEqual(a.metrics.fragmentation(recorded['selected_samples']), report['fragmentation']['selected'])
        self.assertEqual(a.metrics.fragmentation(recorded['baseline_samples']), report['fragmentation']['baseline'])
        self.assertFalse(report['official_test_loaded'])
        self.assertFalse(report['training_or_retuning_permitted'])


if __name__ == '__main__':
    unittest.main()
