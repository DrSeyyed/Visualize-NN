"""Numerical and provenance checks; no test retrains the 2,400-batch schedule.

Run: .venv/Scripts/python.exe -m unittest discover -s episode-06-mnist-autoencoder -v
The full-cache tests require the actual verified_run.pt produced by --train.
"""

from __future__ import annotations

import copy
import inspect
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

import autoencoder as ae


class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(4)

    def setUp(self) -> None:
        self.model = ae._new_model()
        self.clean = torch.linspace(0, 1, 4 * 784).reshape(4, 784)

    def test_parameter_count_and_torch_weight_orientation(self) -> None:
        self.assertIsInstance(self.model.layers, nn.ModuleList)
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 52_064)
        self.assertEqual(sum(p.numel() for name, p in self.model.named_parameters() if name.endswith('weight')), 51_200)
        self.assertEqual(sum(p.numel() for name, p in self.model.named_parameters() if name.endswith('bias')), 864)
        self.assertEqual(list(self.model.state_dict()), [
            f'layers.{index}.{kind}' for index in range(4) for kind in ('weight', 'bias')
        ])
        self.assertEqual([tuple(layer.weight.shape) for layer in self.model.layers],
                         [(32, 784), (16, 32), (32, 16), (784, 32)])

    def test_features_match_linear_relu_sigmoid_algebra(self) -> None:
        features = self.model.forward_features(self.clean.reshape(4, 1, 28, 28))
        self.assertEqual([tuple(value.shape) for value in features],
                         [(4, 784), (4, 32), (4, 16), (4, 32), (4, 784)])
        for index, layer in enumerate(self.model.layers):
            affine = features[index] @ layer.weight.T + layer.bias
            expected = torch.sigmoid(affine) if index == 3 else torch.relu(affine)
            torch.testing.assert_close(features[index + 1], expected)
        torch.testing.assert_close(self.model(self.clean), features[-1])
        self.assertTrue(bool(((features[-1] >= 0) & (features[-1] <= 1)).all()))

    def test_model_and_noise_do_not_mutate_inputs(self) -> None:
        original = self.clean.clone()
        self.model.forward_features(self.clean)
        noisy = ae.add_noise(self.clean, torch.Generator().manual_seed(43))
        self.assertTrue(torch.equal(self.clean, original))
        self.assertNotEqual(noisy.untyped_storage().data_ptr(), self.clean.untyped_storage().data_ptr())
        self.assertTrue(bool(((noisy >= 0) & (noisy <= 1)).all()))

    def test_noise_is_gaussian_with_requested_scale_and_clipping(self) -> None:
        generator = torch.Generator().manual_seed(43)
        expected = (self.clean + .35 * torch.randn(self.clean.shape, generator=generator)).clamp(0, 1)
        actual = ae.add_noise(self.clean, torch.Generator().manual_seed(43))
        self.assertTrue(torch.equal(actual, expected))

    def test_fresh_corruption_and_separate_streams(self) -> None:
        train_rng = torch.Generator().manual_seed(43)
        val_rng = torch.Generator().manual_seed(44)
        fixed = ae.add_noise(self.clean, val_rng)
        first = ae.add_noise(self.clean, train_rng)
        second = ae.add_noise(self.clean, train_rng)
        self.assertFalse(torch.equal(first, second))
        self.assertFalse(torch.equal(first, fixed))
        self.assertTrue(torch.equal(fixed, ae.add_noise(self.clean, torch.Generator().manual_seed(44))))

    def test_training_uses_clean_pixels_as_mse_targets_and_no_labels(self) -> None:
        self.assertNotIn('labels', inspect.signature(ae.train_batch).parameters)
        self.assertNotIn('y', inspect.signature(ae.train_batch).parameters)
        criterion = nn.MSELoss()
        observed: list[tuple[torch.Tensor, torch.Tensor]] = []
        handle = criterion.register_forward_pre_hook(lambda module, args: observed.append(args))
        before = ae.clone_state(self.model)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=.001)
        original = self.clean.clone()
        with patch.object(ae.nn, 'MSELoss', return_value=criterion):
            loss = ae.train_batch(self.model, optimizer, self.clean, torch.Generator().manual_seed(43))
        handle.remove()
        self.assertIs(observed[0][1], self.clean)
        self.assertEqual(tuple(observed[0][0].shape), (4, 784))
        self.assertAlmostEqual(loss, ((observed[0][0].detach() - self.clean) ** 2).mean().item())
        self.assertTrue(torch.equal(self.clean, original))
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
            self.assertFalse(torch.equal(parameter, before[name]))

    def test_evaluation_is_fixed_and_restores_mode(self) -> None:
        noisy = ae.add_noise(self.clean, torch.Generator().manual_seed(44))
        original = noisy.clone()
        rng_state = torch.random.get_rng_state().clone()
        self.model.train()
        first = ae.evaluate(self.model, noisy, self.clean)
        second = ae.evaluate(self.model, noisy, self.clean)
        self.assertEqual(first, second)
        self.assertTrue(self.model.training)
        self.assertTrue(torch.equal(noisy, original))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_state))
        with torch.no_grad():
            expected = nn.functional.mse_loss(self.model(noisy), self.clean).item()
        self.assertAlmostEqual(first, expected, places=7)

    def test_checkpoint_clones_are_independent_from_model_and_each_other(self) -> None:
        first, second = ae.clone_state(self.model), ae.clone_state(self.model)
        with torch.no_grad():
            self.model.layers[0].weight.add_(1)
        self.assertTrue(torch.equal(first['layers.0.weight'], second['layers.0.weight']))
        first['layers.0.weight'].fill_(0)
        self.assertFalse(torch.equal(first['layers.0.weight'], second['layers.0.weight']))
        self.assertFalse(torch.equal(second['layers.0.weight'], self.model.layers[0].weight))

    def test_shuffle_is_reproducible_full_batches_and_complete_passes(self) -> None:
        first, second = ae.training_batches(), ae.training_batches()
        self.assertEqual(tuple(first.shape), (2400, 100))
        self.assertTrue(torch.equal(first, second))
        stream = first.flatten()
        for offset in range(0, 4 * 54_000, 54_000):
            self.assertTrue(torch.equal(stream[offset:offset + 54_000].sort().values, torch.arange(54_000)))
        self.assertFalse(torch.equal(stream[:54_000], stream[54_000:108_000]))


class VerifiedRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(4)
        cls.path = ae.ROOT / ae.EPISODE / 'code' / 'verified_run.pt'
        if not cls.path.is_file():
            raise RuntimeError('Run autoencoder.py --train to produce the actual complete cache first.')
        cls.cached_run = ae.load_run(cls.path)

    def test_complete_training_ledger(self) -> None:
        checkpoints = self.cached_run['checkpoints']
        self.assertEqual([item['step'] for item in checkpoints], list(range(2401)))
        self.assertEqual(checkpoints[-1]['images_seen'], 240_000)
        self.assertEqual([item['step'] for item in self.cached_run['history']], list(range(0, 2401, 120)))
        self.assertGreater(self.cached_run['history'][0]['validation_mse'], self.cached_run['history'][-1]['validation_mse'])
        self.assertIsNone(checkpoints[0]['training_loss'])

    def test_actual_holdouts_and_fixed_noise_match_dataset(self) -> None:
        # Re-reading verifies the official training archive checksums too.
        data = ae.prepare_training_data()
        train_ids, val_ids = data['training_ids'], data['validation_ids']
        self.assertEqual(len(train_ids), 54_000)
        self.assertEqual(len(val_ids), 6_000)
        self.assertEqual(len(torch.cat((train_ids, val_ids)).unique()), 60_000)
        self.assertTrue(bool((data['probe_ids'] >= 256).all()))
        self.assertTrue(torch.equal(self.cached_run['monitor_clean'], data['validation_clean'][:256]))
        self.assertTrue(torch.equal(self.cached_run['monitor_noisy'], data['validation_noisy'][:256]))
        self.assertTrue(torch.equal(self.cached_run['probe_clean'], data['validation_clean'][data['probe_ids']]))
        self.assertTrue(torch.equal(self.cached_run['probe_noisy'], data['validation_noisy'][data['probe_ids']]))
        self.assertTrue(torch.equal(self.cached_run['probe_y'], torch.arange(10).repeat_interleave(2)))

    def test_initial_and_final_states_reproduce_monitor_scores(self) -> None:
        model = ae._new_model()
        for index in (0, 2400):
            checkpoint = self.cached_run['checkpoints'][index]
            model.load_state_dict(checkpoint['state'], strict=True)
            self.assertAlmostEqual(ae.evaluate(model, self.cached_run['monitor_noisy'], self.cached_run['monitor_clean']),
                                   checkpoint['monitor_mse'], places=12)

    def test_official_test_metrics_and_measured_examples(self) -> None:
        # The test archives are loaded for evaluation only; no optimizer exists.
        clean, labels = ae.load_mnist(ae.ROOT, 'test')
        self.assertEqual(tuple(clean.shape), (10_000, 784))
        noisy = ae.add_noise(clean, torch.Generator().manual_seed(45))
        model = ae._new_model()
        model.load_state_dict(self.cached_run['checkpoints'][-1]['state'], strict=True)
        metrics = self.cached_run['test_metrics']
        self.assertAlmostEqual(ae.evaluate(model, noisy, clean), metrics['mse'], places=12)
        self.assertEqual(nn.functional.mse_loss(noisy, clean).item(), metrics['noisy_mse'])
        self.assertAlmostEqual(-10 * math.log10(metrics['mse']), metrics['psnr_db'], places=12)
        self.assertLess(metrics['mse'], metrics['noisy_mse'])
        examples = self.cached_run['test_examples']
        self.assertTrue(torch.equal(examples['clean'], clean[examples['indices']]))
        self.assertTrue(torch.equal(examples['noisy'], noisy[examples['indices']]))
        self.assertTrue(torch.equal(examples['y'], labels[examples['indices']]))
        with torch.no_grad():
            torch.testing.assert_close(examples['reconstruction'], model(examples['noisy']))

    def test_weights_only_loading_is_explicit(self) -> None:
        with patch.object(ae.torch, 'load', return_value=self.cached_run) as loader:
            ae.load_run(self.path)
        loader.assert_called_once_with(self.path.resolve(), map_location='cpu', weights_only=True)

    def test_valid_cache_reuse_never_trains(self) -> None:
        with patch.object(ae, '_train', side_effect=AssertionError('Must not retrain')):
            with patch.object(ae, 'load_run', return_value=self.cached_run) as loader:
                self.assertIs(ae.train_or_load(), self.cached_run)
        loader.assert_called_once_with(self.path)

    def test_invalid_cache_is_not_overwritten_or_retrained(self) -> None:
        before = self.path.stat()
        with patch.object(ae, 'load_run', side_effect=ae.InvalidCacheError('stale source')):
            with patch.object(ae, '_train') as trainer:
                with self.assertRaises(ae.InvalidCacheError):
                    ae.train_or_load()
                trainer.assert_not_called()
        after = self.path.stat()
        self.assertEqual((before.st_size, before.st_mtime_ns), (after.st_size, after.st_mtime_ns))

    def assert_invalid(self, run: dict, message: str) -> None:
        with self.assertRaisesRegex(ae.InvalidCacheError, message):
            ae._validate_run(run, ae.ROOT)

    def test_cache_rejects_changed_source_config_or_missing_steps(self) -> None:
        run = self.cached_run.copy()
        run['source_fingerprint'] = '0' * 64
        self.assert_invalid(run, 'source fingerprint')
        run = self.cached_run.copy()
        run['config'] = {**run['config'], 'noise_std': .34}
        self.assert_invalid(run, 'configuration')
        run = self.cached_run.copy()
        run['checkpoints'] = run['checkpoints'][:-1]
        self.assert_invalid(run, '2,401')

    def test_cache_rejects_shared_states_bad_weights_and_wrong_ema(self) -> None:
        run = self.cached_run.copy()
        run['checkpoints'] = list(run['checkpoints'])
        checkpoint = copy.copy(run['checkpoints'][1])
        run['checkpoints'][1] = checkpoint
        checkpoint['state'] = run['checkpoints'][0]['state']
        self.assert_invalid(run, 'shares mutable tensor storage')
        checkpoint['state'] = dict(self.cached_run['checkpoints'][1]['state'])
        checkpoint['state']['layers.0.weight'] = torch.full((32, 784), float('nan'))
        self.assert_invalid(run, 'Invalid state')
        checkpoint['state'] = self.cached_run['checkpoints'][1]['state']
        checkpoint['training_loss'] += .001
        self.assert_invalid(run, 'Invalid training EMA')

    def test_cache_rejects_changed_fixed_noise(self) -> None:
        run = self.cached_run.copy()
        run['monitor_noisy'] = run['monitor_noisy'].clone()
        run['monitor_noisy'][0, 0] = 1 - run['monitor_noisy'][0, 0]
        self.assert_invalid(run, 'fixed monitor noise')

    def test_corrupt_cache_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'corrupt.pt'
            path.write_bytes(b'not a torch cache')
            with self.assertRaisesRegex(ae.InvalidCacheError, 'refusing overwrite'):
                ae.load_run(path)
            self.assertEqual(path.read_bytes(), b'not a torch cache')


if __name__ == '__main__':
    unittest.main()
