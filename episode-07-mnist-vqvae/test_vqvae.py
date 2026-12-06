"""Numerical, gradient-routing and cache-provenance checks; never retrain a run.

Before training, cache tests are skipped. After --train, the same command checks
the actual complete run: python -m unittest discover -s episode-07-mnist-vqvae -v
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
from torch.nn import functional as F

import vqvae as vq


class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(4)

    def setUp(self) -> None:
        self.model = vq._new_model()
        self.clean = torch.linspace(0, 1, 4 * 784).reshape(4, 1, 28, 28)

    def test_parameter_count_state_contract_and_initialization(self) -> None:
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 11_337)
        self.assertEqual(list(self.model.state_dict()), [
            'conv1.weight', 'conv1.bias', 'conv2.weight', 'conv2.bias',
            'project.weight', 'project.bias', 'codebook.weight',
            'deconv1.weight', 'deconv1.bias', 'deconv2.weight', 'deconv2.bias',
        ])
        self.assertEqual([tuple(v.shape) for v in self.model.state_dict().values()], [
            (16, 1, 4, 4), (16,), (32, 16, 4, 4), (32,), (8, 32, 1, 1), (8,),
            (32, 8), (8, 16, 4, 4), (16,), (16, 1, 4, 4), (1,),
        ])
        self.assertIsInstance(self.model.codebook, nn.Embedding)
        self.assertTrue(bool((self.model.codebook.weight.abs() <= 1 / 32).all()))

    def test_seeded_model_does_not_consume_global_rng(self) -> None:
        state = torch.random.get_rng_state().clone()
        other = vq._new_model()
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, other.state_dict()[name]))

    def test_feature_shapes_algebra_flat_input_and_unchanged_pixels(self) -> None:
        before = self.clean.clone()
        f = self.model.forward_features(self.clean)
        self.assertEqual(list(f), ['input', 'encoder1', 'encoder2', 'encoded', 'quantized',
                                   'indices', 'decoder1', 'reconstruction'])
        self.assertEqual([tuple(value.shape) for value in f.values()], [
            (4, 1, 28, 28), (4, 16, 14, 14), (4, 32, 7, 7), (4, 8, 7, 7),
            (4, 8, 7, 7), (4, 7, 7), (4, 16, 14, 14), (4, 1, 28, 28),
        ])
        self.assertIs(f['input'], self.clean)
        self.assertEqual(f['indices'].dtype, torch.long)
        torch.testing.assert_close(f['encoder1'], F.relu(self.model.conv1(self.clean)))
        torch.testing.assert_close(f['encoder2'], F.relu(self.model.conv2(f['encoder1'])))
        torch.testing.assert_close(f['encoded'], self.model.project(f['encoder2']))
        torch.testing.assert_close(f['decoder1'], F.relu(self.model.deconv1(f['quantized'])))
        torch.testing.assert_close(f['reconstruction'], torch.sigmoid(self.model.deconv2(f['decoder1'])))
        torch.testing.assert_close(self.model(self.clean.flatten(1)), f['reconstruction'])
        self.assertTrue(torch.equal(self.clean, before))
        self.assertTrue(bool(((f['reconstruction'] >= 0) & (f['reconstruction'] <= 1)).all()))

    def test_input_contract_rejects_wrong_shape_dtype_and_empty_batch(self) -> None:
        for value in (torch.zeros(2, 783), torch.zeros(2, 28, 28),
                      torch.zeros(0, 784), torch.zeros(2, 784, dtype=torch.float64)):
            with self.subTest(shape=tuple(value.shape), dtype=value.dtype):
                with self.assertRaises(ValueError):
                    self.model(value)
        with self.assertRaises(ValueError):
            self.model.quantize(torch.zeros(2, 8, 6, 7))

    def test_nearest_lookup_matches_explicit_squared_distances_and_first_tie(self) -> None:
        encoded = torch.linspace(-1, 1, 2 * 8 * 49).reshape(2, 8, 7, 7)
        quantized, indices = self.model.quantize(encoded)
        vectors = encoded.permute(0, 2, 3, 1).reshape(-1, 8)
        explicit = ((vectors[:, None, :] - self.model.codebook.weight[None, :, :]) ** 2).sum(-1)
        expected = explicit.argmin(1).reshape(2, 7, 7)
        self.assertTrue(torch.equal(indices, expected))
        self.assertTrue(torch.equal(quantized, self.model.codebook(expected).permute(0, 3, 1, 2)))
        with torch.no_grad():
            self.model.codebook.weight.zero_()
        _, ties = self.model.quantize(encoded)
        self.assertTrue(torch.equal(ties, torch.zeros_like(ties)))

    def test_argmin_has_no_gradient_and_lookup_updates_only_selected_rows(self) -> None:
        encoded = torch.zeros(1, 8, 7, 7, requires_grad=True)
        with torch.no_grad():
            self.model.codebook.weight.fill_(1)
            self.model.codebook.weight[3].fill_(0.1)
        quantized, indices = self.model.quantize(encoded)
        self.assertFalse(indices.requires_grad)
        self.assertIsNone(indices.grad_fn)
        self.assertTrue(bool((indices == 3).all()))
        encoder_grad, codebook_grad = torch.autograd.grad(
            quantized.sum(), (encoded, self.model.codebook.weight), allow_unused=True)
        self.assertIsNone(encoder_grad)
        self.assertIsNotNone(codebook_grad)
        expected = torch.zeros_like(self.model.codebook.weight)
        expected[3].fill_(49)
        torch.testing.assert_close(codebook_grad, expected)

    def test_reconstruction_ste_identity_gradient_and_no_codebook_gradient(self) -> None:
        captured: list[torch.Tensor] = []
        handle = self.model.deconv1.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
        f = self.model.forward_features(self.clean)
        handle.remove()
        decoder_input = captured[0]
        torch.testing.assert_close(decoder_input, f['quantized'], atol=1e-7, rtol=1e-6)
        reconstruction = self.model.loss_terms(f)['reconstruction_mse']
        encoded_grad, ste_grad, codebook_grad = torch.autograd.grad(
            reconstruction, (f['encoded'], decoder_input, self.model.codebook.weight),
            allow_unused=True, retain_graph=True)
        self.assertIsNone(codebook_grad)
        torch.testing.assert_close(encoded_grad, ste_grad, atol=0, rtol=0)
        self.assertGreater(encoded_grad.abs().sum().item(), 0)
        encoder_grad, decoder_grad = torch.autograd.grad(
            reconstruction, (self.model.conv1.weight, self.model.deconv2.weight))
        self.assertGreater(encoder_grad.abs().sum().item(), 0)
        self.assertGreater(decoder_grad.abs().sum().item(), 0)

    def test_equation_three_loss_values_and_detached_gradient_routes(self) -> None:
        f = self.model.forward_features(self.clean)
        terms = self.model.loss_terms(f)
        self.assertEqual(tuple(terms), vq.LOSS_KEYS)
        torch.testing.assert_close(terms['reconstruction_mse'], (f['reconstruction'] - self.clean).square().mean())
        expected = (f['quantized'] - f['encoded']).square().mean()
        torch.testing.assert_close(terms['codebook_loss'], expected)
        torch.testing.assert_close(terms['commitment_loss'], expected)
        torch.testing.assert_close(terms['total'], terms['reconstruction_mse'] + 1.25 * expected)
        parameters = (self.model.conv1.weight, self.model.codebook.weight, self.model.deconv2.weight)
        codebook_grads = torch.autograd.grad(terms['codebook_loss'], parameters, allow_unused=True, retain_graph=True)
        self.assertIsNone(codebook_grads[0])
        self.assertGreater(codebook_grads[1].abs().sum().item(), 0)
        self.assertIsNone(codebook_grads[2])
        commitment_grads = torch.autograd.grad(terms['commitment_loss'], parameters,
                                               allow_unused=True, retain_graph=True)
        self.assertGreater(commitment_grads[0].abs().sum().item(), 0)
        self.assertIsNone(commitment_grads[1])
        self.assertIsNone(commitment_grads[2])
        total_grads = torch.autograd.grad(terms['total'], parameters, retain_graph=True)
        rec_grads = torch.autograd.grad(terms['reconstruction_mse'], parameters, allow_unused=True)
        for index, total in enumerate(total_grads):
            expected_grad = sum((g[index] if g[index] is not None else torch.zeros_like(total)) * weight
                                for g, weight in ((rec_grads, 1), (codebook_grads, 1), (commitment_grads, .25)))
            torch.testing.assert_close(total, expected_grad, atol=1e-7, rtol=1e-5)

    def test_training_is_clean_to_clean_total_objective_and_has_no_labels(self) -> None:
        self.assertEqual(list(inspect.signature(vq.train_batch).parameters), ['model', 'optimizer', 'clean'])
        before = vq.clone_state(self.model)
        original = self.clean.clone()
        observed: list[dict[str, torch.Tensor]] = []
        original_loss_terms = self.model.loss_terms

        def observe(features):
            observed.append(features)
            return original_loss_terms(features)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=.001)
        with patch.object(self.model, 'loss_terms', side_effect=observe):
            losses = vq.train_batch(self.model, optimizer, self.clean)
        self.assertIs(observed[0]['input'], self.clean)
        self.assertTrue(torch.equal(self.clean, original))
        self.assertAlmostEqual(losses['total'], losses['reconstruction_mse'] + losses['codebook_loss']
                               + .25 * losses['commitment_loss'], places=7)
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
            self.assertFalse(torch.equal(parameter, before[name]), name)

    def test_usage_is_global_entropy_not_mean_of_batch_perplexities(self) -> None:
        counts = torch.zeros(32, dtype=torch.long)
        counts[0] = 100
        self.assertEqual(vq.code_usage(counts), (1., 1))
        counts[1] = 100
        self.assertEqual(vq.code_usage(counts), (2., 2))
        counts.fill_(49 * 256)
        perplexity, used = vq.code_usage(counts)
        self.assertAlmostEqual(perplexity, 32., places=12)
        self.assertEqual(used, 32)
        for bad in (torch.zeros(32, dtype=torch.long), torch.ones(31, dtype=torch.long),
                    torch.ones(32), torch.full((32,), -1, dtype=torch.long)):
            with self.assertRaises(ValueError):
                vq.code_usage(bad)

    def test_evaluation_is_fixed_global_counts_and_restores_mode(self) -> None:
        original = self.clean.clone()
        rng = torch.random.get_rng_state().clone()
        state = vq.clone_state(self.model)
        first, second = vq.evaluate(self.model, self.clean), vq.evaluate(self.model, self.clean, batch_size=2)
        self.assertTrue(self.model.training)
        self.assertAlmostEqual(first['mse'], second['mse'], places=7)
        self.assertTrue(torch.equal(first['code_counts'], second['code_counts']))
        self.assertEqual(first['perplexity'], second['perplexity'])
        self.assertEqual(first['code_counts'].sum().item(), 4 * 49)
        self.assertAlmostEqual(first['psnr_db'], -10 * math.log10(first['mse']))
        with torch.inference_mode():
            f = self.model.forward_features(self.clean)
        torch.testing.assert_close(first['code_counts'], torch.bincount(f['indices'].flatten(), minlength=32))
        self.assertAlmostEqual(first['mse'], F.mse_loss(f['reconstruction'], self.clean).item(), places=7)
        self.assertTrue(torch.equal(self.clean, original))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue(all(torch.equal(value, self.model.state_dict()[key]) for key, value in state.items()))
        self.model.eval()
        vq.evaluate(self.model, self.clean)
        self.assertFalse(self.model.training)
        with self.assertRaises(ValueError):
            vq.evaluate(self.model, self.clean, batch_size=0)

    def test_state_clones_are_independent(self) -> None:
        first, second = vq.clone_state(self.model), vq.clone_state(self.model)
        with torch.no_grad():
            self.model.codebook.weight.add_(1)
        self.assertTrue(torch.equal(first['codebook.weight'], second['codebook.weight']))
        first['codebook.weight'].zero_()
        self.assertFalse(torch.equal(first['codebook.weight'], second['codebook.weight']))
        self.assertFalse(torch.equal(second['codebook.weight'], self.model.codebook.weight))

    def test_full_deterministic_batch_schedule(self) -> None:
        first, second = vq.training_batches(), vq.training_batches()
        self.assertEqual(tuple(first.shape), (2400, 100))
        self.assertEqual(first.dtype, torch.long)
        self.assertTrue(torch.equal(first, second))
        stream = first.flatten()
        for offset in range(0, 4 * 54_000, 54_000):
            self.assertTrue(torch.equal(stream[offset:offset + 54_000].sort().values, torch.arange(54_000)))
        self.assertFalse(torch.equal(stream[:54_000], stream[54_000:108_000]))
        self.assertEqual(stream[216_000:].unique().numel(), 24_000)


class DataAndSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(4)
        cls.data = vq.prepare_training_data()

    def test_standard_holdouts_and_disjoint_monitor_probes(self) -> None:
        data = self.data
        self.assertEqual(tuple(data['train_clean'].shape), (54000, 1, 28, 28))
        self.assertEqual(tuple(data['validation_clean'].shape), (6000, 1, 28, 28))
        self.assertEqual(torch.cat((data['training_ids'], data['validation_ids'])).unique().numel(), 60000)
        self.assertTrue(bool((data['probe_ids'] >= 256).all()))
        self.assertEqual(data['probe_ids'].unique().numel(), 20)
        self.assertTrue(torch.equal(data['validation_y'][data['probe_ids']], torch.arange(10).repeat_interleave(2)))
        for key in ('train_clean', 'validation_clean'):
            self.assertEqual(data[key].dtype, torch.float32)
            self.assertTrue(bool(((0 <= data[key]) & (data[key] <= 1)).all()))

    def test_official_archive_checksum_and_idx_guards(self) -> None:
        code = vq.ROOT / vq.EPISODE / 'code'
        code.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=code) as directory:
            path = Path(directory) / 'train-labels-idx1-ubyte.gz'
            path.write_bytes(b'incorrect archive')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                vq._read_idx(path, (60000,))
            import gzip
            path.write_bytes(gzip.compress(b'bad IDX'))
            checksum = __import__('hashlib').md5(path.read_bytes()).hexdigest()
            with patch.dict(vq.ARCHIVE_MD5, {path.name: checksum}):
                with self.assertRaisesRegex(ValueError, 'IDX header'):
                    vq._read_idx(path, (60000,))

    def test_fingerprint_binds_settings_and_source_bytes(self) -> None:
        before = vq.source_fingerprint()
        self.assertEqual(before, vq.source_fingerprint())
        with patch.dict(vq.CONFIG, {'learning_rate': .002}):
            self.assertNotEqual(before, vq.source_fingerprint())
        with patch.object(vq.Path, 'read_bytes', return_value=b'different source'):
            self.assertNotEqual(before, vq.source_fingerprint())

    def test_corrupt_cache_is_refused_without_writing(self) -> None:
        code = vq.ROOT / vq.EPISODE / 'code'
        code.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=code) as directory:
            path = Path(directory) / 'corrupt.pt'
            path.write_bytes(b'not a torch cache')
            with self.assertRaisesRegex(vq.InvalidCacheError, 'refusing overwrite'):
                vq.load_run(path)
            self.assertEqual(path.read_bytes(), b'not a torch cache')


class VerifiedRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(4)
        cls.path = vq.ROOT / vq.EPISODE / 'code' / 'verified_run.pt'
        if not cls.path.is_file():
            raise unittest.SkipTest('Actual complete run not yet trained; run vqvae.py --train.')
        cls.cached_run = vq.load_run(cls.path)

    def test_complete_ledger_and_all_fresh_states(self) -> None:
        checkpoints = self.cached_run['checkpoints']
        self.assertEqual([c['step'] for c in checkpoints], list(range(2401)))
        self.assertEqual(len({c['state_sha256'] for c in checkpoints}), 2401)
        self.assertEqual(checkpoints[-1]['images_seen'], 240000)
        self.assertEqual([h['step'] for h in self.cached_run['history']], list(range(0, 2401, 120)))
        self.assertLess(checkpoints[-1]['full_val_mse'], checkpoints[0]['full_val_mse'])
        self.assertIsNone(checkpoints[0]['training_loss'])
        ema = None
        for c in checkpoints[1:]:
            ema = c['batch_loss'] if ema is None else .95 * ema + .05 * c['batch_loss']
            self.assertEqual(ema, c['training_loss'])

    def test_actual_holdout_pixels_match_checksum_verified_dataset(self) -> None:
        data = vq.prepare_training_data()
        torch.testing.assert_close(self.cached_run['monitor_clean'], data['validation_clean'][:256], atol=0, rtol=0)
        torch.testing.assert_close(self.cached_run['probe_clean'], data['validation_clean'][data['probe_ids']], atol=0, rtol=0)
        for key in ('training_ids', 'validation_ids', 'probe_ids'):
            self.assertTrue(torch.equal(self.cached_run['data_split'][key], data[key]))

    def test_sampled_states_reproduce_monitor_mse_and_usage(self) -> None:
        model = vq._new_model()
        for step in (0, 1, 120, 1200, 2399, 2400):
            c = self.cached_run['checkpoints'][step]
            model.load_state_dict(c['state'], strict=True)
            metrics = vq.evaluate(model, self.cached_run['monitor_clean'])
            self.assertEqual(metrics['mse'], c['monitor_mse'])
            self.assertEqual(metrics['perplexity'], c['monitor_perplexity'])
            self.assertEqual(metrics['codes_used'], c['monitor_codes_used'])
            self.assertTrue(torch.equal(metrics['code_counts'], c['monitor_code_counts']))

    def test_every_full_validation_score_is_recomputed(self) -> None:
        data = vq.prepare_training_data()
        model = vq._new_model()
        for entry in self.cached_run['history']:
            model.load_state_dict(self.cached_run['checkpoints'][entry['step']]['state'], strict=True)
            self.assertEqual(vq.evaluate(model, data['validation_clean'])['mse'], entry['validation_mse'])

    def test_official_test_metrics_are_independently_recomputed(self) -> None:
        clean, _ = vq.load_mnist(vq.ROOT, 'test')
        self.assertEqual(tuple(clean.shape), (10000, 1, 28, 28))
        model = vq._new_model()
        model.load_state_dict(self.cached_run['checkpoints'][-1]['state'], strict=True)
        actual, recorded = vq.evaluate(model, clean), self.cached_run['test_metrics']
        for key in ('mse', 'psnr_db', 'perplexity', 'codes_used'):
            self.assertEqual(actual[key], recorded[key])
        self.assertTrue(torch.equal(actual['code_counts'], recorded['code_counts']))

    def test_weights_only_loading_is_explicit(self) -> None:
        with patch.object(vq.torch, 'load', return_value=self.cached_run) as loader:
            self.assertIs(vq.load_run(self.path), self.cached_run)
        loader.assert_called_once_with(self.path.resolve(), map_location='cpu', weights_only=True)

    def test_valid_reuse_and_stale_refusal_never_train(self) -> None:
        before = self.path.stat()
        with patch.object(vq, '_train', side_effect=AssertionError('Must not retrain')) as trainer:
            with patch.object(vq, 'load_run', return_value=self.cached_run):
                self.assertIs(vq.train_or_load(), self.cached_run)
            with patch.object(vq, 'load_run', side_effect=vq.InvalidCacheError('stale source')):
                with self.assertRaises(vq.InvalidCacheError):
                    vq.train_or_load()
            trainer.assert_not_called()
        after = self.path.stat()
        self.assertEqual((before.st_size, before.st_mtime_ns), (after.st_size, after.st_mtime_ns))

    def assert_invalid(self, run: dict, message: str) -> None:
        with self.assertRaisesRegex(vq.InvalidCacheError, message):
            vq._validate_run(run, vq.ROOT)

    def changed_checkpoint(self, step: int = 1) -> tuple[dict, dict]:
        run = self.cached_run.copy()
        run['checkpoints'] = list(run['checkpoints'])
        c = copy.copy(run['checkpoints'][step])
        run['checkpoints'][step] = c
        return run, c

    def test_rejects_source_config_schedule_split_and_pixel_changes(self) -> None:
        self.assert_invalid({**self.cached_run, 'source_fingerprint': '0' * 64}, 'source fingerprint')
        self.assert_invalid({**self.cached_run, 'config': {**self.cached_run['config'], 'commitment_cost': .5}}, 'configuration')
        self.assert_invalid({**self.cached_run, 'film_standard': {**vq.FILM_STANDARD, 'updates': 2399}}, 'film standard')
        self.assert_invalid({**self.cached_run, 'checkpoints': self.cached_run['checkpoints'][:-1]}, '2,401')
        self.assert_invalid({**self.cached_run, 'data_split': {**self.cached_run['data_split'], 'batch_schedule_sha256': '0'}},
                            'batch schedule')
        self.assert_invalid({**self.cached_run, 'data_split': {**self.cached_run['data_split'], 'probe_ids': torch.arange(20)}},
                            'probe_ids')
        monitor = self.cached_run['monitor_clean'].clone()
        monitor[0, 0, 0, 0] = 1 - monitor[0, 0, 0, 0]
        self.assert_invalid({**self.cached_run, 'monitor_clean': monitor}, 'Monitor pixels')

    def test_rejects_state_alias_nan_finite_changes_and_wrong_keys(self) -> None:
        run, c = self.changed_checkpoint()
        c['state'] = self.cached_run['checkpoints'][0]['state']
        self.assert_invalid(run, 'shares mutable tensor storage')
        c['state'] = dict(self.cached_run['checkpoints'][1]['state'])
        c['state']['codebook.weight'] = torch.full((32, 8), float('nan'))
        self.assert_invalid(run, 'Invalid state')
        c['state']['codebook.weight'] = self.cached_run['checkpoints'][1]['state']['codebook.weight'] + .01
        self.assert_invalid(run, 'State checksum')
        del c['state']['codebook.weight']
        self.assert_invalid(run, 'Wrong state keys')

    def test_rejects_total_ema_usage_and_metric_tampering(self) -> None:
        run, c = self.changed_checkpoint()
        c['training_loss'] += .001
        self.assert_invalid(run, 'training EMA')
        run, c = self.changed_checkpoint()
        c['batch_loss'] += .1
        self.assert_invalid(run, 'total objective')
        run, c = self.changed_checkpoint()
        c['monitor_perplexity'] += 1
        self.assert_invalid(run, 'perplexity')
        run, c = self.changed_checkpoint()
        c['monitor_code_counts'] = torch.zeros(32, dtype=torch.long)
        self.assert_invalid(run, 'code counts')
        run, c = self.changed_checkpoint()
        c['monitor_mse'] += .01
        self.assert_invalid(run, 'record checksum')
        self.assert_invalid({**self.cached_run, 'test_metrics': {**self.cached_run['test_metrics'], 'psnr_db': 0.}}, 'test PSNR')


if __name__ == '__main__':
    unittest.main()
