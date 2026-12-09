"""Ordering guards use mocks only; real bank remains unused until selection."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import diffusion as d
import pilot_fours as p
import four_code_prior_audit as a


class CodePriorAuditPreflightTests(unittest.TestCase):
    def test_guards_precede_loading_or_drawing(self):
        with patch.object(a.candidate, 'load_generator', side_effect=AssertionError('No load')), \
             patch.object(a.q, 'audit_noise', side_effect=AssertionError('No real bank')):
            for state, reason, output in [('best', 'test', a.OUTPUT), ('raw', '', a.OUTPUT),
                                           ('raw', 'test', a.OUTPUT.parent / 'other')]:
                with self.assertRaises(ValueError):
                    a.run(state, reason, output)
            with patch.object(Path, 'exists', return_value=True):
                with self.assertRaises(FileExistsError):
                    a.run('raw', 'test')

    def test_choice_is_persisted_before_mock_draw(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'unseen200'
            class FakeGenerator:
                prior, codec = torch.nn.Identity().eval(), torch.nn.Identity().eval()

                def generate(self, noise):
                    return {'samples': noise, 'codes': torch.zeros(200, 49, dtype=torch.long),
                            'uniforms': torch.full((200, 49), .5, dtype=torch.float64)}

            def fake_draw(seed):
                saved = json.loads((output / 'selection_before_audit.json').read_text())
                self.assertEqual((seed, saved['audit_seed'], saved['state_kind']), (730043, 730043, 'raw'))
                self.assertFalse(saved['training_or_retuning_permitted'])
                return torch.zeros(200, 1, 28, 28)

            with patch.object(a, 'OUTPUT', output), \
                 patch.object(a.candidate, 'load_generator', return_value=FakeGenerator()), \
                 patch.object(a.q, 'load_generator', return_value=torch.nn.Identity().eval()), \
                 patch.object(a.candidate, 'prepare', return_value={'inputs': {'training_codes': torch.zeros(3, 49, dtype=torch.long)}}), \
                 patch.object(p, 'file_sha256', return_value='mock_hash'), \
                 patch.object(a.q, 'audit_noise', side_effect=fake_draw), \
                 patch.object(p, 'generate', return_value=torch.zeros(200, 1, 28, 28)), \
                 patch.object(d, 'load_mnist', return_value=(torch.zeros(6, 1, 28, 28), torch.zeros(6, dtype=torch.long))), \
                 patch.object(p, 'four_split_ids', return_value=(torch.tensor([0, 1, 2]), torch.tensor([3, 4, 5]))), \
                 patch.object(p, 'nearest_training', return_value={'mock_only': True}), \
                 patch.object(a.q, 'save_page'):
                report = a.run('raw', 'mock ordering only', output)
            self.assertEqual(report['audit_count'], 200)
            self.assertTrue((output / 'audit.pt').is_file())


@unittest.skipUnless((a.OUTPUT / 'audit.pt').is_file(), 'Only after quality gate and persisted state selection')
class RecordedCodePriorAuditTests(unittest.TestCase):
    def test_all200_images_and_codes_regenerate_without_optimizer(self):
        torch.set_num_threads(4)
        cache = torch.load(a.OUTPUT / 'audit.pt', map_location='cpu', weights_only=True)
        self.assertTrue(torch.equal(cache['generation_noise'], a.q.audit_noise(730043)))
        with patch.object(torch.optim, 'Adam', side_effect=AssertionError('No audit fitting')):
            generator = a.candidate.load_generator(cache['report']['state_kind'])
            actual = generator.generate(cache['generation_noise'])
            baseline = a.q.load_generator('residual', 'raw')
            self.assertTrue(torch.equal(actual['samples'], cache['selected_samples']))
            self.assertTrue(torch.equal(actual['codes'], cache['selected_codes']))
            self.assertTrue(torch.equal(actual['uniforms'], cache['generation_uniforms']))
            self.assertTrue(torch.equal(p.generate(baseline, cache['generation_noise']), cache['baseline_samples']))

    def test_protected_inputs_and_metrics_recompute(self):
        cache = torch.load(a.OUTPUT / 'audit.pt', map_location='cpu', weights_only=True)
        report = cache['report']
        self.assertFalse(report['official_test_images_loaded'])
        self.assertFalse(report['training_or_retuning_permitted'])
        self.assertTrue(all(p.file_sha256(Path(path)) == value for path, value in report['protected_inputs_sha256'].items()))
        self.assertEqual(a.metrics.fragmentation(cache['selected_samples']), report['fragmentation']['selected'])
        self.assertEqual(a.metrics.fragmentation(cache['baseline_samples']), report['fragmentation']['baseline'])
        ready = a.candidate.prepare()
        self.assertEqual(a.candidate.code_copying(cache['selected_codes'], ready['inputs']['training_codes'],
                                               ready['inputs']['training_ids']), report['selected_code_copying'])


if __name__ == '__main__':
    unittest.main()
