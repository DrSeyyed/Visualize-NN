"""Synthetic tests plus explicit opt-in, read-only recorded-run checks."""
from contextlib import ExitStack, contextmanager
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

import four_masked_diffusion as m
import four_masked_experiment as e
import four_masked_comparison as comparison


def private(seed):
    return torch.Generator(device='cpu').manual_seed(seed)


def noise(count=2):
    return torch.linspace(-2, 2, count * 784).reshape(count, 1, 28, 28)


class ConstantPosterior(nn.Module):
    def __init__(self, forced=None):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.))
        self.forced = forced
        self.seen = []

    def forward(self, codes, times):
        self.seen.append((codes.clone(), times.clone()))
        logits = self.weight * torch.ones((len(codes), 16, 28, 28))
        if self.forced is not None:
            logits = logits + F.one_hot(torch.tensor(self.forced), 16)[None, :, None, None] * 1000
        return logits


class BadGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.clone()

    @staticmethod
    def backward(ctx, gradient):
        return torch.full_like(gradient, float('nan'))


class MaskedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_quantization_original_byte_grid_error_and_no_mutation(self):
        gray = torch.arange(784).remainder(256).float().reshape(1, 1, 28, 28) / 255
        before = gray.clone()
        tokens = m.quantize(gray)
        self.assertEqual(tokens.dtype, torch.long)
        self.assertTrue(torch.equal(tokens, (gray * 15).round().long()))
        self.assertLessEqual(float((m.decode(tokens) - gray).abs().max()), 1 / 30 + 1e-7)
        self.assertTrue(torch.equal(before, gray))
        with self.assertRaises(ValueError):
            m.quantize(torch.full_like(gray, .123))
        with self.assertRaises(ValueError):
            m.decode(torch.full_like(tokens, 16))

    def test_path_endpoints_and_independent_oracle(self):
        clean = torch.arange(2 * 784).remainder(16).reshape(2, 1, 28, 28)
        uniforms = torch.rand(clean.shape, generator=private(1))
        times = torch.tensor([0., 1.])
        x = m.corrupt(clean, times, uniforms)
        self.assertTrue(torch.equal(x[0], torch.full_like(clean[0], 16)))
        self.assertTrue(torch.equal(x[1], clean[1]))
        t = torch.tensor([.123, .731])
        expected = torch.where(uniforms < t[:, None, None, None], clean, torch.full_like(clean, 16))
        self.assertTrue(torch.equal(m.corrupt(clean, t, uniforms), expected))

    def test_private_training_stream_occurrences_and_invalid_input_guard(self):
        target = torch.zeros(4, 1, 28, 28, dtype=torch.long)
        before = torch.get_rng_state().clone()
        rng = private(43)
        x, t = m.draw_training(target, rng)
        oracle = private(43)
        expected_t = torch.rand((4,), generator=oracle)
        u = torch.rand(target.shape, generator=oracle)
        self.assertTrue(torch.equal(t, expected_t))
        self.assertTrue(torch.equal(x, m.corrupt(target, expected_t, u)))
        self.assertTrue(torch.equal(rng.get_state(), oracle.get_state()))
        self.assertFalse(torch.equal(x[0], x[1]))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        saved = rng.get_state().clone()
        with self.assertRaises(ValueError):
            m.draw_training(target.float(), rng)
        self.assertTrue(torch.equal(saved, rng.get_state()))

    def test_factory_tensor_only_private_cpu_rng_and_uniform_initial_logits(self):
        before = torch.get_rng_state().clone()
        with patch.object(torch, 'manual_seed', side_effect=AssertionError('global seed')), \
             patch.object(torch.cuda, 'is_available', side_effect=AssertionError('GPU query')), \
             patch.object(torch.cuda, 'device_count', side_effect=AssertionError('GPU query')), \
             patch.object(torch.cuda, 'manual_seed_all', side_effect=AssertionError('GPU seed')):
            a, b = m.new_model(), m.new_model()
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(all(torch.is_tensor(v) for v in a.state_dict().values()))
        self.assertTrue(all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items()))
        self.assertEqual(sum(p.numel() for p in a.parameters()), 864480)
        with torch.no_grad():
            logits = a(torch.full((2, 1, 28, 28), 16, dtype=torch.long), torch.tensor([0., 1.]))
        self.assertEqual(logits.shape, (2, 16, 28, 28))
        self.assertTrue(torch.equal(logits, torch.zeros_like(logits)))

    def test_continuous_time_and_bidirectional_context(self):
        model = m.new_model()
        with torch.no_grad():
            model.head.weight.copy_(torch.randn(model.head.weight.shape, generator=private(9)) * .02)
        codes = torch.full((1, 1, 28, 28), 16, dtype=torch.long)
        seen = []
        hook = model.time_mlp[0].register_forward_pre_hook(lambda module, args: seen.append(args[0].clone()))
        try:
            with torch.no_grad():
                original = model(codes, torch.tensor([.1234]))
                changed = codes.clone()
                changed[0, 0, 27, 27] = 9
                future = model(changed, torch.tensor([.1234]))
                different_time = model(codes, torch.tensor([.1235]))
        finally:
            hook.remove()
        self.assertGreater(float((original[:, :, 0, 0] - future[:, :, 0, 0]).abs().max()), 1e-7)
        self.assertGreater(float((original - different_time).abs().max()), 1e-7)
        freq = torch.exp(-math.log(10000) * torch.arange(16) / 16)
        angle = 1000 * .1234 * freq
        torch.testing.assert_close(seen[0][0], torch.cat((angle.cos(), angle.sin())), rtol=1e-5, atol=1e-5)

    def test_loss_only_masked_pixels_and_live_gradient_zero_mask(self):
        logits = torch.zeros((1, 16, 28, 28), requires_grad=True)
        target = torch.ones((1, 1, 28, 28), dtype=torch.long)
        x = target.clone()
        x[0, 0, 0, :2] = 16
        total, count = m.loss_parts(logits, target, x)
        self.assertEqual(int(count), 2)
        self.assertAlmostEqual(float(total.detach()), 2 * math.log(16), places=6)
        total.backward()
        self.assertTrue(torch.equal(logits.grad[:, :, 1:, :], torch.zeros_like(logits.grad[:, :, 1:, :])))
        changed = target.clone()
        changed[:, :, 1:] = 5
        self.assertEqual(float(m.loss_parts(logits, changed, x)[0].detach()), float(total.detach()))
        empty, zero = m.loss_parts(logits, target, target)
        self.assertEqual((float(empty.detach()), int(zero)), (0., 0))
        self.assertTrue(empty.requires_grad)

    def test_categorical_inverse_cdf_edges_and_degenerate_distribution(self):
        probs = torch.zeros((3, 16))
        probs[0, 3], probs[1, 7], probs[2, 15] = 1., 1., 1.
        self.assertTrue(torch.equal(m.categorical(probs, torch.tensor([0., .5, .99999])), torch.tensor([3, 7, 15])))
        uniform = torch.ones((4, 16)) / 16
        self.assertTrue(torch.equal(m.categorical(uniform, torch.tensor([0., .0625, .5, .99999])), torch.tensor([0, 1, 8, 15])))
        with self.assertRaises(ValueError):
            m.categorical(torch.zeros_like(probs), torch.zeros(3))

    def test_generation_streams_all_bytes_private_and_partition_invariant(self):
        passed = noise(3)
        before = torch.get_rng_state().clone()
        original = passed.clone()
        a, b, seeds = m.generation_streams(passed)
        for i in range(3):
            one_a, one_b, one_seed = m.generation_streams(passed[i:i + 1])
            self.assertTrue(torch.equal(a[i:i + 1], one_a))
            self.assertTrue(torch.equal(b[i:i + 1], one_b))
            self.assertEqual(int(seeds[i]), int(one_seed[0]))
        swapped = m.generation_streams(passed.flip(0))
        self.assertTrue(torch.equal(swapped[0], a.flip(0)))
        changed = passed.clone()
        changed[0, 0, -1, -1] += .01
        self.assertNotEqual(int(m.generation_streams(changed)[2][0]), int(seeds[0]))
        self.assertTrue(torch.equal(original, passed))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_sampler64_commits_once_endpoints_and_all_pixels_complete(self):
        model = ConstantPosterior(forced=7)
        model.train()
        passed = noise()
        before = torch.get_rng_state().clone()
        result = m.generate(model, passed)
        self.assertTrue(model.training)
        self.assertEqual(len(model.seen), 64)
        self.assertTrue(torch.equal(result['tokens'], torch.full_like(result['tokens'], 7)))
        self.assertTrue(torch.equal(result['samples'], result['tokens'].float() / 15))
        self.assertTrue(torch.equal(result['revealed_per_step'].sum(0), torch.full((2,), 784)))
        self.assertTrue(torch.equal(model.seen[0][0], torch.full_like(model.seen[0][0], 16)))
        self.assertEqual(float(model.seen[0][1][0]), 0.)
        self.assertEqual(float(model.seen[-1][1][0]), 63 / 64)
        for (prior, _), (later, _) in zip(model.seen[:-1], model.seen[1:]):
            self.assertTrue(torch.equal(later[prior != 16], prior[prior != 16]))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_masked_posterior_metric_count_weighting_and_chunk_tail(self):
        target = torch.zeros(565, 1, 28, 28, dtype=torch.long)
        x = target.clone()
        for index in range(565):
            x[index].flatten()[:index + 1] = 16
        t = torch.arange(565).float() / 565
        model = ConstantPosterior()
        first = e.evaluate(model, target, x, t, 100)
        second = e.evaluate(model, target, x, t, 37)
        self.assertEqual(first, second)
        self.assertEqual(first['masked_pixel_count'], 565 * 566 // 2)
        self.assertAlmostEqual(first['posterior_ce_nats_per_masked_pixel'], math.log(16), places=6)
        self.assertTrue(model.training)

    def test_one_synthetic_optimizer_step_and_gradient_guard(self):
        model = ConstantPosterior()
        optimizer = e.optimizer_for(model)
        with patch.object(optimizer, '_accelerator_graph_capture_health_check', return_value=None):
            result = e.train_update(model, optimizer, torch.zeros((2, 1, 28, 28), dtype=torch.long), private(43))
        self.assertTrue(math.isfinite(result['posterior_ce']))
        self.assertEqual(len(optimizer.state), 1)
        model = ConstantPosterior()
        optimizer = e.optimizer_for(model)
        def bad(codes, times):
            return BadGradient.apply(model.weight) * torch.ones((len(codes), 16, 28, 28))
        with patch.object(model, 'forward', side_effect=bad), patch.object(optimizer, 'step') as step:
            with self.assertRaises(FloatingPointError):
                e.train_update(model, optimizer, torch.zeros((2, 1, 28, 28), dtype=torch.long), private(43))
            step.assert_not_called()

    def test_exclusive_native_cpu_plain_metadata_serialization(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.pt'
            e.write_pt(path, {'scalar': torch.tensor(2.), 'metadata': {'v': 1.25, 'values': [True, None, 3]}})
            value = torch.load(path, map_location=e.cpu_storage, weights_only=True)
            self.assertEqual(value['metadata']['v'], 1.25)
            with self.assertRaises(FileExistsError):
                e.write_pt(path, {})
            with self.assertRaises(ValueError):
                e.cpu_storage(torch.zeros(1).untyped_storage(), 'cuda:0')

    def test_plan_authorization_source_and_output_guards_before_gpu(self):
        pins = {name: 'a' * 64 for name in e.SOURCE_NAMES}
        source = {'sources_sha256': pins}
        with tempfile.TemporaryDirectory() as directory:
            plan = Path(directory) / 'plan.json'
            output = Path(directory) / 'existing'
            body = {'source_pins': pins, 'config': e.CONFIG, 'model_config': m.CONFIG}
            plan.write_text(json.dumps(body))
            digest = hashlib.sha256(plan.read_bytes()).hexdigest()
            with patch.object(e, 'PLAN', plan), patch.object(e, 'OUTPUT', output), \
                 patch.object(e, 'fingerprint', return_value=source), \
                 patch.object(e.runtime, '_require_cuda_release', side_effect=AssertionError('No GPU')) as gpu:
                self.assertEqual(e.verify_plan(digest, pins), source)
                with self.assertRaises(PermissionError):
                    e.run()
                with self.assertRaises(ValueError):
                    e.run(authorized=True, plan_sha='0' * 64, source_pins=pins)
                output.mkdir()
                with self.assertRaises(FileExistsError):
                    e.run(authorized=True, plan_sha=digest, source_pins=pins)
                gpu.assert_not_called()

    def test_comparison_authorization_and_exclusive_output_before_access(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'existing'
            output.mkdir()
            with patch.object(comparison, 'OUTPUT', output), \
                 patch.object(e.runtime, '_require_cuda_release', side_effect=AssertionError('No GPU')) as gpu:
                with self.assertRaises(PermissionError):
                    comparison.run()
                with self.assertRaises(FileExistsError):
                    comparison.run(authorized=True)
                gpu.assert_not_called()

    def test_comparison_requires_exact_native_token_decoding_and_counts(self):
        result = m.generate(ConstantPosterior(forced=5), noise())
        comparison.validate_result(result, 2)
        bad = dict(result)
        bad['samples'] = result['samples'] + .01
        with self.assertRaises(ValueError):
            comparison.validate_result(bad, 2)
        bad = dict(result)
        bad['revealed_per_step'] = result['revealed_per_step'] * 0
        with self.assertRaises(ValueError):
            comparison.validate_result(bad, 2)

    def test_real_network_finite_full_backward_without_update(self):
        model = m.new_model()
        target = torch.arange(2 * 784).remainder(16).reshape(2, 1, 28, 28)
        x, t = m.draw_training(target, private(43))
        before = e.d._state_sha256(model.state_dict())
        summed, count = m.loss_parts(model(x, t), target, x)
        (summed / count).backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
        self.assertGreater(float(model.head.weight.grad.abs().sum()), 0.)
        self.assertEqual(e.d._state_sha256(model.state_dict()), before)

    def test_ema_independent_storage_and_integer_free_state(self):
        raw = m.new_model()
        ema = copy.deepcopy(raw).requires_grad_(False)
        with torch.no_grad():
            raw.head.bias.fill_(2.)
        e.parent.o.update_ema(ema, raw)
        torch.testing.assert_close(ema.head.bias, torch.full_like(ema.head.bias, .01))
        self.assertTrue(all(a.data_ptr() != b.data_ptr() for a, b in zip(raw.parameters(), ema.parameters())))
        self.assertTrue(all(v.is_floating_point() for v in raw.state_dict().values()))


@contextmanager
def recorded_readonly(test):
    watched = {str(p): e.sha(p) for p in e.OUTPUT.rglob('*') if p.is_file()}
    watched.update({str(e.FOLDER / name): e.sha(e.FOLDER / name) for name in e.SOURCE_NAMES})
    watched[str(e.PLAN)] = e.sha(e.PLAN)
    before = torch.get_rng_state().clone()
    with ExitStack() as stack:
        for name in ('run', 'prepare', 'benchmark', 'train_update', 'optimizer_for', 'write_pt', 'write_json'):
            stack.enter_context(patch.object(e, name, side_effect=AssertionError('Read only')))
        for name in ('is_available', 'device_count', 'manual_seed_all', 'synchronize'):
            stack.enter_context(patch.object(torch.cuda, name, side_effect=AssertionError('No GPU')))
        stack.enter_context(patch.object(torch, 'save', side_effect=AssertionError('No save')))
        yield
    test.assertTrue(torch.equal(before, torch.get_rng_state()))
    e.runtime.verify_hashes(watched)
    test.assertEqual(set(watched) - {str(e.FOLDER / n) for n in e.SOURCE_NAMES} - {str(e.PLAN)},
                     {str(p) for p in e.OUTPUT.rglob('*') if p.is_file()})


@unittest.skipUnless(os.environ.get('MASKED_RECORDED_RELEASED') == '1', 'Explicit completed-run replay release')
class RecordedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if str(torch.__version__) != '2.11.0+cu128':
            raise RuntimeError('Recorded replay uses exact declared Torch runtime.')

    def test_original_data_fixed_corruption_provenance_and_optimizer_stream(self):
        with recorded_readonly(self), e.runtime.cpu_runtime():
            cache = torch.load(e.OUTPUT / 'pilot.pt', map_location=e.cpu_storage, weights_only=True)
            clean, labels = e.d.load_mnist(e.d.ROOT, 'train')
            parent = torch.load(e.parent.c.CPU_REFERENCE / 'declared_inputs.pt', map_location=e.cpu_storage, weights_only=True)
            for name in ('training_ids', 'validation_ids', 'batch_indices', 'generation_noise'):
                self.assertTrue(torch.equal(cache[name], parent[name]))
            for group, seed in (('validation', 44), ('training', 46)):
                ids = cache[group + '_ids']
                self.assertTrue(bool((labels[ids] == 4).all()))
                self.assertTrue(torch.equal(cache[group + '_tokens'], m.quantize(clean[ids])))
                x, t = m.draw_training(cache[group + '_tokens'], private(seed))
                self.assertTrue(torch.equal(x, cache[group + '_corrupted']))
                self.assertTrue(torch.equal(t, cache[group + '_times']))
            rng, prior = private(43), 0
            for index, step in enumerate(range(0, 2401, 120)):
                for _ in range(step - prior):
                    torch.rand((100,), generator=rng)
                    torch.rand((100, 1, 28, 28), generator=rng)
                checkpoint = torch.load(e.OUTPUT / f'checkpoint_{step:04d}.pt', map_location=e.cpu_storage, weights_only=True)
                self.assertTrue(torch.equal(checkpoint['training_rng_state'], rng.get_state()))
                self.assertEqual(checkpoint['metric'], cache['report']['history'][index])
                for state in checkpoint['optimizer']['state'].values():
                    self.assertEqual(int(state['step']), step)
                for kind in ('raw', 'ema'):
                    entry = cache[kind + '_checkpoints'][index]
                    self.assertEqual(entry['step'], step)
                    self.assertEqual(e.d._state_sha256(entry['state']), entry['state_sha256'])
                    self.assertEqual(e.d._state_sha256(checkpoint[kind + '_state']), entry['state_sha256'])
                prior = step

    def test_final_banks_exact_and_every_png_cell(self):
        with recorded_readonly(self), e.runtime.cpu_runtime():
            cache = torch.load(e.OUTPUT / 'pilot.pt', map_location=e.cpu_storage, weights_only=True)
            for kind in ('raw', 'ema'):
                model = e.load_generator(kind)
                before = e.d._state_sha256(model.state_dict())
                result = m.generate(model, cache['generation_noise'])
                for name in ('samples', 'tokens', 'revealed_per_step', 'sampling_seed_ids'):
                    self.assertTrue(torch.equal(result[name], cache[kind + '_' + name]))
                self.assertEqual(before, e.d._state_sha256(model.state_dict()))
                with Image.open(e.OUTPUT / f'final_{kind}_all100.png') as page:
                    for index, sample in enumerate(result['samples']):
                        pixels = (sample[0] * 255).round().byte().numpy().tobytes()
                        expected = Image.frombytes('L', (28, 28), pixels).resize((112, 112), Image.Resampling.NEAREST).convert('RGB')
                        x, y = index % 10 * 112, index // 10 * 138 + 64
                        self.assertEqual(page.crop((x, y, x + 112, y + 112)).tobytes(), expected.tobytes())


if __name__ == '__main__':
    unittest.main()
