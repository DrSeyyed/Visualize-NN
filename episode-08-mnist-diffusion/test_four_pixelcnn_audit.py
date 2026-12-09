"""Mock ordering checks never draw the real reserved bank."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import pilot_fours as p
import four_pixelcnn_audit as a


class PixelCNNAuditGuardTests(unittest.TestCase):
    def test_scope_existing_output_and_selection_required_before_loading(self):
        with patch.object(a.candidate, 'load_generator', side_effect=AssertionError('No load')), \
             patch.object(a.q, 'audit_noise', side_effect=AssertionError('No reserved bank')):
            for kind, reason, output in [('best', 'test', a.OUTPUT), ('raw', '', a.OUTPUT),
                                          ('raw', 'test', a.OUTPUT.parent / 'other')]:
                with self.assertRaises(ValueError):
                    a.run(kind, reason, output)
            with patch.object(Path, 'exists', return_value=True):
                with self.assertRaises(FileExistsError):
                    a.run('raw', 'test')

    def test_persisted_choice_before_mock_bank(self):
        class FakeGenerator(torch.nn.Module):
            def forward(self, images):
                return torch.full_like(images, -1.)

            def generate(self, noise):
                return {'samples': torch.zeros_like(noise), 'uniforms': torch.full_like(noise, .5, dtype=torch.float64)}

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'unseen200'

            def fake_draw(seed):
                saved = json.loads((output / 'selection_before_audit.json').read_text())
                self.assertEqual((seed, saved['audit_seed'], saved['state_kind']), (730043, 730043, 'raw'))
                self.assertFalse(saved['training_or_retuning_permitted'])
                return torch.zeros(200, 1, 28, 28)

            ready = {'training_clean': torch.zeros(3, 1, 28, 28),
                     'inputs': {'training_binary': torch.zeros(3, 1, 28, 28), 'validation_binary': torch.zeros(3, 1, 28, 28)}}
            with patch.object(a, 'OUTPUT', output), \
                 patch.object(a.candidate, 'load_generator', return_value=FakeGenerator().eval()), \
                 patch.object(a.q, 'load_generator', return_value=torch.nn.Identity().eval()), \
                 patch.object(a.candidate, 'prepare', return_value=ready), \
                 patch.object(p, 'file_sha256', return_value='mock_hash'), \
                 patch.object(a.q, 'audit_noise', side_effect=fake_draw), \
                 patch.object(p, 'generate', return_value=torch.zeros(200, 1, 28, 28)), \
                 patch.object(a.q, 'save_page'):
                report = a.run('raw', 'Mock ordering only', output)
            self.assertEqual(report['audit_count'], 200)
            self.assertEqual(report['full_teacher_decision_replay']['differing_decisions'], 0)


@unittest.skipUnless((a.OUTPUT / 'audit.pt').is_file(), 'Only after whole100 quality gate and persisted state selection')
class RecordedPixelCNNAuditTests(unittest.TestCase):
    def test_all200_regenerate_and_full_teacher_decisions_replay(self):
        torch.set_num_threads(4)
        cache = torch.load(a.OUTPUT / 'audit.pt', map_location='cpu', weights_only=True)
        self.assertEqual(cache['report']['full_teacher_decision_replay']['differing_decisions'], 0)
        self.assertTrue(torch.equal(cache['generation_noise'], a.q.audit_noise(730043)))
        with patch.object(torch.optim, 'Adam', side_effect=AssertionError('No audit training')):
            model = a.candidate.load_generator(cache['report']['state_kind'])
            actual = model.generate(cache['generation_noise'])
            self.assertTrue(torch.equal(actual['samples'], cache['selected_samples']))
            self.assertTrue(torch.equal(actual['uniforms'], cache['generation_uniforms']))
            self.assertEqual(a.verify_full_decisions(model, actual['samples'], actual['uniforms']), cache['report']['full_teacher_decision_replay'])
            baseline = a.q.load_generator('residual', 'raw')
            self.assertTrue(torch.equal(p.generate(baseline, cache['generation_noise']), cache['baseline_samples']))
            self.assertTrue(torch.equal(cache['baseline_samples'].ge(.5).float(), cache['baseline_binary']))

    def test_copying_masks_metrics_and_inputs_unchanged(self):
        cache = torch.load(a.OUTPUT / 'audit.pt', map_location='cpu', weights_only=True)
        report = cache['report']
        self.assertFalse(report['official_test_loaded'])
        self.assertFalse(report['training_or_retuning_permitted'])
        self.assertTrue(all(p.file_sha256(Path(path)) == value for path, value in report['protected_inputs_sha256'].items()))
        ready = a.candidate.prepare()
        self.assertEqual(a.binary_copying(cache['selected_samples'], ready['inputs']['training_binary']), report['selected_binary_copying'])
        self.assertEqual(a.metrics.fragmentation(cache['selected_samples']), report['fragmentation']['selected'])


if __name__ == '__main__':
    unittest.main()
