"""Audit guards/geometry; preflight never draws the reserved blind bank."""
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import diffusion as d
import pilot_fours as p
import four_long_audit as a


class AuditPreflightTests(unittest.TestCase):
    def test_eight_connected_parts_size_cutoff_and_no_input_mutation(self):
        samples = torch.zeros(3, 1, 28, 28)
        samples[0, 0, 2:7, 2] = 1
        samples[0, 0, 12:17, 12] = 1  # two parts of five
        samples[1, 0, 2:7, 2] = 1
        samples[1, 0, 12:16, 12] = 1  # second part is only four
        for i in range(10):
            samples[2, 0, i, i] = 1  # diagonals form one component
        before = samples.clone()
        result = a.fragmentation(samples)
        self.assertTrue(torch.equal(samples, before))
        for value in result.values():
            self.assertEqual(value['one_based_indices'], [1])
            self.assertEqual(value['large_components_per_image'], [2, 1, 1])

    def test_pixel_thresholds_and_validation(self):
        samples = torch.zeros(1, 1, 28, 28)
        samples[0, 0, 2:7, 2] = .5
        samples[0, 0, 12:17, 12] = .5
        result = a.fragmentation(samples)
        self.assertEqual([result[str(x)]['flagged_count'] for x in (.25, .5, .75)], [1, 1, 0])
        for invalid in (torch.zeros(1, 28, 28), torch.full_like(samples, float('nan')),
                        torch.full_like(samples, 1.01)):
            with self.assertRaises(ValueError):
                a.fragmentation(invalid)

    def test_guards_precede_model_load_and_blind_draw(self):
        with patch.object(a.extended, 'load_generator', side_effect=AssertionError('No model load')):
            with patch.object(a.q, 'audit_noise', side_effect=AssertionError('Blind bank is reserved')):
                for state, reason, output in [('unknown', 'test', a.OUTPUT), ('raw', '', a.OUTPUT),
                                               ('raw', 'test', a.OUTPUT.parent / 'not-authorized')]:
                    with self.assertRaises(ValueError):
                        a.run(state, reason, output)
                with patch.object(Path, 'exists', return_value=True):
                    with self.assertRaises(FileExistsError):
                        a.run('raw', 'test')


CACHE = a.OUTPUT / 'audit.pt'


@unittest.skipUnless(CACHE.is_file(), 'Blind audit not run until development-only selection is frozen')
class RecordedAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.recorded = torch.load(CACHE, map_location='cpu', weights_only=True)

    def test_all200_regenerate_without_optimizer(self):
        saved = self.recorded
        self.assertEqual(saved['report']['audit_seed'], 730043)
        self.assertTrue(torch.equal(saved['generation_noise'], a.q.audit_noise(730043)))
        with patch.object(torch.optim, 'Adam', side_effect=AssertionError('No optimizer')):
            model = a.extended.load_generator(saved['report']['state_kind'])
            self.assertEqual(d._state_sha256(model.state_dict()), saved['report']['selected_state_sha256'])
            self.assertTrue(torch.equal(p.generate(model, saved['generation_noise']), saved['selected_samples']))

    def test_all_protected_inputs_and_fragmentation_match(self):
        report = self.recorded['report']
        self.assertTrue(all(p.file_sha256(Path(path)) == expected
                            for path, expected in report['protected_inputs_sha256'].items()))
        self.assertEqual(a.fragmentation(self.recorded['selected_samples']), report['fragmentation']['selected'])
        self.assertEqual(a.fragmentation(self.recorded['baseline_samples']), report['fragmentation']['baseline'])
        self.assertFalse(report['training_or_retuning_permitted'])
        self.assertFalse(report['official_test_loaded'])


if __name__ == '__main__':
    unittest.main()
