"""Small synthetic producer checks; no real data, GPU or generation banks."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch
from torch import nn
import four_spline_experiment as experiment


class Density(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.))

    def log_prob(self, x):
        return -784 * self.weight.double() * x[:, 0, 0, 0].double()


class BadGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight):
        return weight.clone()

    @staticmethod
    def backward(ctx, gradient):
        return torch.full_like(gradient, float('nan'))


class RunnerTests(unittest.TestCase):
    def test_dequantization_private_stream_byte_grid_and_occurrences(self):
        gray = torch.zeros(3, 1, 28, 28)
        gray[2].fill_(128 / 255)
        before = torch.get_rng_state().clone()
        first = experiment.dequantize(gray, torch.Generator().manual_seed(43))
        second = experiment.dequantize(gray, torch.Generator().manual_seed(43))
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first[0], first[1]))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        u = torch.rand(gray.shape, generator=torch.Generator().manual_seed(43))
        self.assertTrue(torch.equal(first, ((gray * 255).round() + u) / 256 - .5))
        self.assertTrue(torch.equal(gray[:2], torch.zeros_like(gray[:2])))
        with self.assertRaises(ValueError):
            experiment.dequantize(torch.full_like(gray, .123), torch.Generator().manual_seed(43))

    def test_initialization_stream_does_not_advance_training_stream(self):
        gray = torch.zeros(100, 1, 28, 28)
        rng = torch.Generator().manual_seed(43)
        before = rng.get_state().clone()
        experiment.dequantize(gray, torch.Generator().manual_seed(45))
        self.assertTrue(torch.equal(before, rng.get_state()))
        value = experiment.dequantize(gray, rng)
        self.assertTrue(torch.equal(value, experiment.dequantize(gray, torch.Generator().manual_seed(43))))

    def test_fixed_density_weighted565_tail_and_units(self):
        model = Density()
        x = torch.arange(565, dtype=torch.float32).reshape(565, 1, 1, 1).expand(565, 1, 28, 28) / 565
        result = experiment.evaluate(model, x, chunk_size=100)
        expected = float(x[:, 0, 0, 0].double().mean()) + math.log(256)
        self.assertAlmostEqual(result['dequantized_nll_upper_bound_nats_per_dim'], expected, places=13)
        self.assertAlmostEqual(result['bits_per_dim_bound'], expected / math.log(2), places=13)
        other = experiment.evaluate(model, x, chunk_size=37)
        self.assertAlmostEqual(result['bits_per_dim_bound'], other['bits_per_dim_bound'], places=13)
        self.assertTrue(model.training)
        with self.assertRaises(ValueError):
            experiment.evaluate(model, x[:0])
        with self.assertRaises(ValueError):
            experiment.evaluate(model, x, chunk_size=0)

    def test_gradient_guard_before_adam_and_no_parameter_change(self):
        model = Density()
        optimizer = experiment.new_optimizer(model)
        before = model.weight.detach().clone()
        gray = torch.zeros(2, 1, 28, 28)
        with mock.patch.object(experiment.spline, 'log_prob',
             side_effect=lambda value, x: BadGradient.apply(value.weight).expand(len(x))), \
             mock.patch.object(optimizer, 'step') as step:
            with self.assertRaises(FloatingPointError):
                experiment.train_update(model, optimizer, gray, torch.Generator().manual_seed(43))
            step.assert_not_called()
        self.assertTrue(torch.equal(before, model.weight))
        self.assertEqual(len(optimizer.state), 0)

    def test_loss_finite_guard_before_backward(self):
        model = Density()
        optimizer = experiment.new_optimizer(model)
        with mock.patch.object(experiment.spline, 'log_prob',
                               return_value=torch.full((2,), float('nan'))), \
             mock.patch.object(optimizer, 'step') as step:
            with self.assertRaises(FloatingPointError):
                experiment.train_update(model, optimizer, torch.zeros(2, 1, 28, 28), torch.Generator().manual_seed(43))
            step.assert_not_called()

    def test_plan_source_pins_authorization_and_exclusive_output_guards(self):
        names = experiment.SOURCE_NAMES
        pins = {name: 'a' * 64 for name in names}
        source = {'sources_sha256': pins}
        with tempfile.TemporaryDirectory() as directory:
            plan_path, output = Path(directory) / 'plan.json', Path(directory) / 'out'
            body = {'config': experiment.CONFIG, 'model_config': experiment.spline.CONFIG, 'source_pins': pins}
            plan_path.write_text(json.dumps(body))
            digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
            with mock.patch.object(experiment, 'PLAN', plan_path), \
                 mock.patch.object(experiment, 'OUTPUT', output), \
                 mock.patch.object(experiment, 'fingerprint', return_value=source), \
                 mock.patch.object(experiment.runtime, '_require_cuda_release', side_effect=RuntimeError('GPU blocked')) as gpu:
                self.assertEqual(experiment.verify_plan(digest, pins), source)
                with self.assertRaises(PermissionError):
                    experiment.run()
                gpu.assert_not_called()
                with self.assertRaises(ValueError):
                    experiment.run(authorized=True, plan_sha='0' * 64, source_pins=pins)
                gpu.assert_not_called()
                wrong = dict(pins)
                wrong[names[0]] = 'b' * 64
                with self.assertRaises(ValueError):
                    experiment.verify_plan(digest, wrong)
                output.mkdir()
                with self.assertRaises(FileExistsError):
                    experiment.run(authorized=True, plan_sha=digest, source_pins=pins)
                gpu.assert_not_called()

    def test_native_cpu_scalar_and_plain_metadata_restricted_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pt'
            value = {'scalar': torch.tensor(3.), 'flag': torch.tensor(True),
                     'metadata': {'float': 1.25, 'count': 100, 'history': [0, 120], 'none': None}}
            experiment.write_pt(path, value)
            restored = torch.load(path, map_location=experiment.cpu_storage, weights_only=True)
            self.assertTrue(torch.equal(restored['scalar'], value['scalar']))
            self.assertEqual(restored['metadata'], value['metadata'])
            with self.assertRaises(ValueError):
                experiment.cpu_storage(torch.zeros(1).untyped_storage(), 'cuda:0')


if __name__ == '__main__':
    unittest.main()
