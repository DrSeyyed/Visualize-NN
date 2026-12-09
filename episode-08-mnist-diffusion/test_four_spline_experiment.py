"""CPU fixtures and opt-in, read-only recorded spline checks.

Run fixtures with ``python -B -m unittest test_four_spline_experiment``.
Main alone releases recorded checks with SPLINE_RECORDED_RELEASED=1 after
the one declared run is complete. No test launches that run or queries CUDA.
Recorded density recomputation belongs to Main's separate GPU audit.
"""
from contextlib import ExitStack, contextmanager
import builtins
import copy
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

import four_spline_experiment as e


STEPS = tuple(range(0, 2401, 120))


def gray(count):
    return torch.arange(count * 784, dtype=torch.float32).reshape(count, 1, 28, 28).remainder(256) / 255


def private(seed):
    return torch.Generator(device='cpu').manual_seed(seed)


def oracle_dequant(images, rng):
    noise = torch.rand(images.shape, generator=rng, dtype=torch.float32, device='cpu')
    return ((images * 255).round() + noise) / 256 - .5


class TinyDensity(nn.Module):
    """No log_prob method: fixtures require the public MODULE density API."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(.125))
        self.bias = nn.Parameter(torch.tensor(.25))
        self.child = nn.Identity()
        self.register_buffer('initialized', torch.tensor(True))


def tiny_log_prob(model, images):
    return model.scale * images.flatten(1).sum(1) + model.bias


def check_cpu_tree(test, value):
    """Reject opaque metadata as well as non-native or non-finite tensors."""
    if isinstance(value, torch.Tensor):
        test.assertEqual(value.device.type, 'cpu')
        test.assertFalse(value.requires_grad)
        if value.is_floating_point() or value.is_complex():
            test.assertTrue(bool(torch.isfinite(value).all()))
    elif type(value) in (dict,):
        for key, item in value.items():
            test.assertIn(type(key), (str, int, float, bool))
            check_cpu_tree(test, item)
    elif type(value) in (tuple, list):
        for item in value:
            check_cpu_tree(test, item)
    else:
        test.assertIn(type(value), (str, int, float, bool, type(None)))
        if type(value) is float:
            test.assertTrue(math.isfinite(value))


def load_cpu(path):
    return torch.load(path, map_location=e.cpu_storage, weights_only=True)


@contextmanager
def forbid_gpu():
    with ExitStack() as stack:
        for name in ('is_available', 'device_count', 'current_device', 'get_device_properties',
                     'synchronize', 'init', '_lazy_init', 'manual_seed_all'):
            stack.enter_context(patch.object(torch.cuda, name, side_effect=AssertionError('No CUDA access')))
        stack.enter_context(patch.object(nn.Module, 'cuda', side_effect=AssertionError('No CUDA allocation')))
        stack.enter_context(patch.object(torch.Tensor, 'cuda', side_effect=AssertionError('No CUDA allocation')))
        yield


class CPUFixtures(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(forbid_gpu())
        self.stack.enter_context(e.runtime.cpu_runtime())
        self.stack.enter_context(patch.object(e.d, 'load_mnist', side_effect=AssertionError('Synthetic fixtures only')))
        self.stack.enter_context(patch.object(e.parent, 'prepare', side_effect=AssertionError('No historical cache reads')))
        self.global_rng = torch.get_rng_state().clone()
        self.temp = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))

    def tearDown(self):
        self.assertTrue(torch.equal(self.global_rng, torch.get_rng_state()), 'Global CPU RNG changed')

    def test_dequantization_byte_exact_private_uniform_and_input_immutable(self):
        images = gray(100)
        original = images.clone()
        rng, reference = private(43), private(43)
        expected = oracle_dequant(images, reference)
        actual = e.dequantize(images, rng)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(rng.get_state(), reference.get_state()))
        self.assertTrue(torch.equal(images, original))
        self.assertEqual((actual.dtype, actual.device.type), (torch.float32, 'cpu'))
        self.assertGreaterEqual(actual.min().item(), -.5)
        self.assertLessEqual(actual.max().item(), .5)
        u = torch.rand(images.shape, generator=private(43))
        self.assertLess(abs(u.mean().item() - .5), .005)
        self.assertLess(abs(u.var(correction=0).item() - 1 / 12), .003)
        self.assertTrue(bool(((torch.histc(u, bins=10, min=0, max=1) / u.numel() - .1).abs() < .01).all()))

    def test_duplicate_occurrences_get_independent_uniforms_and_continue_stream(self):
        images = gray(1).expand(4, -1, -1, -1).clone()
        rng, reference = private(43), private(43)
        first = e.dequantize(images, rng)
        second = e.dequantize(images, rng)
        self.assertTrue(torch.equal(first, oracle_dequant(images, reference)))
        self.assertTrue(torch.equal(second, oracle_dequant(images, reference)))
        self.assertFalse(torch.equal(first[0], first[1]))
        self.assertFalse(torch.equal(first, second))
        self.assertTrue(torch.equal(rng.get_state(), reference.get_state()))

    def test_dequantization_rejects_invalid_data_before_rng_draw(self):
        invalid = [gray(1).double(), gray(1).to(torch.uint8), gray(1).squeeze(1), gray(0),
                   torch.full_like(gray(1), .1), torch.full_like(gray(1), -.01),
                   torch.full_like(gray(1), 1.01), torch.full_like(gray(1), float('nan')),
                   torch.full_like(gray(1), float('inf'))]
        for images in invalid:
            with self.subTest(shape=images.shape, dtype=images.dtype):
                rng = private(43)
                before = rng.get_state().clone()
                with self.assertRaises(ValueError):
                    e.dequantize(images, rng)
                self.assertTrue(torch.equal(before, rng.get_state()))

    def test_prepare_prefix_first_scheduled_batch_and_separate_seed45_43(self):
        training, validation = gray(5277), gray(565)
        schedule = torch.arange(2401 * 100).reshape(2401, 100).remainder(5277).roll(137, 0)
        schedule[0, 1] = schedule[0, 0]
        inputs = {'training_ids': torch.arange(5277), 'validation_ids': torch.arange(565) + 5277,
                  'batch_indices': schedule, 'generation_noise': gray(100) * 4 - 2}
        originals = {key: value.clone() for key, value in inputs.items()}
        ready = {'training_gray': training, 'validation_gray': validation, 'inputs': inputs, 'protected': {}}
        folder = self.temp / 'episode'
        folder.mkdir()
        old = folder / 'code/fours_otcfm_v1'
        old.mkdir(parents=True)
        (old / 'historical.pt').write_bytes(b'fixture protected artifact')
        with patch.object(e.parent, 'prepare', return_value=ready), patch.object(e, 'FOLDER', folder), \
             patch.object(e, 'sha', return_value='a' * 64), patch.object(e.runtime, 'verify_hashes') as verify:
            result = e.prepare()
        verify.assert_called_once_with(result['protected'])
        self.assertIn(str(old / 'historical.pt'), result['protected'])
        actual = result['inputs']
        self.assertEqual(tuple(actual['batch_indices'].shape), (2400, 100))
        self.assertTrue(torch.equal(actual['batch_indices'], schedule[:2400]))
        expected_init = oracle_dequant(training[schedule[0]], private(45))
        self.assertTrue(torch.equal(actual['initialization_dequantized'], expected_init))
        self.assertFalse(torch.equal(expected_init, oracle_dequant(training[:100], private(45))))
        self.assertTrue(torch.equal(actual['validation_dequantized'], oracle_dequant(validation, private(44))))
        self.assertTrue(torch.equal(actual['training_eval_dequantized'], oracle_dequant(training, private(46))))
        self.assertFalse(torch.equal(expected_init, oracle_dequant(training[schedule[0]], private(43))))
        self.assertFalse(torch.equal(expected_init[0], expected_init[1]))
        for key, value in inputs.items():
            self.assertTrue(torch.equal(value, originals[key]))
            self.assertNotEqual(value.data_ptr(), actual[key].data_ptr())

    def test_evaluate_full565_tail_weighting_nll_constant_and_modes(self):
        model = TinyDensity()
        model.eval()
        model.child.train()
        modes = [child.training for child in model.modules()]
        fixed = torch.arange(565, dtype=torch.float32).reshape(-1, 1, 1, 1).expand(-1, 1, 28, 28) / 565
        before = fixed.clone()
        lp = tiny_log_prob(model, fixed).detach().double()
        expected = (-lp / 784 + math.log(256)).mean().item()
        for chunk in (100, 173, 565, 1000):
            calls = []
            def density(m, x):
                self.assertFalse(any(child.training for child in m.modules()))
                self.assertFalse(torch.is_grad_enabled())
                calls.append(len(x))
                return tiny_log_prob(m, x)
            with patch.object(e.spline, 'log_prob', side_effect=density):
                result = e.evaluate(model, fixed, chunk)
            self.assertAlmostEqual(result['dequantized_nll_upper_bound_nats_per_dim'], expected, places=12)
            self.assertAlmostEqual(result['bits_per_dim_bound'], expected / math.log(2), places=12)
            self.assertEqual(sum(calls), 565)
            if chunk == 100:
                self.assertEqual(calls, [100, 100, 100, 100, 100, 65])
            self.assertEqual(modes, [child.training for child in model.modules()])
        self.assertTrue(torch.equal(fixed, before))
        with patch.object(e.spline, 'log_prob', side_effect=lambda m, x: torch.zeros(len(x))):
            score = e.evaluate(model, fixed)
        self.assertAlmostEqual(score['dequantized_nll_upper_bound_nats_per_dim'], math.log(256), places=14)
        self.assertAlmostEqual(score['bits_per_dim_bound'], 8., places=14)

    def test_evaluate_rejects_empty_bad_chunks_nonfinite_and_wrong_shape(self):
        model = TinyDensity()
        model.child.eval()
        modes = [child.training for child in model.modules()]
        with self.assertRaises(ValueError):
            e.evaluate(model, gray(0))
        for chunk in (0, -1, True, 1.5):
            with self.subTest(chunk=chunk), self.assertRaises(ValueError):
                e.evaluate(model, gray(2), chunk)
        for value in (torch.tensor([float('nan'), 1.]), torch.tensor([float('inf'), 1.]), torch.zeros(2, 1)):
            with patch.object(e.spline, 'log_prob', return_value=value), self.assertRaises(ValueError):
                e.evaluate(model, gray(2))
            self.assertEqual(modes, [child.training for child in model.modules()])

    def test_one_synthetic_adam_update_objective_private43_and_plain_snapshot(self):
        model = TinyDensity()
        optimizer = e.new_optimizer(model)
        self.assertEqual((optimizer.defaults['lr'], optimizer.defaults['betas'], optimizer.defaults['eps'],
                          optimizer.defaults['weight_decay']), (.001, (.9, .999), 1e-8, 0.))
        images = gray(4)
        before = images.clone()
        expected_x = oracle_dequant(images, private(43))
        expected_loss = (-tiny_log_prob(model, expected_x) / 784 + math.log(256)).mean().item()
        rng, reference = private(43), private(43)
        oracle_dequant(images, reference)
        seen = []
        def density(m, x):
            seen.append(x.detach().clone())
            return tiny_log_prob(m, x)
        self.assertTrue(all(p.device.type == 'cpu' for p in model.parameters()))
        # CUDA-enabled Torch asks about CUDA graph capture even for CPU Adam.
        # Bypass only that health check on this synthetic CPU optimizer; the
        # surrounding fixture still forbids every CUDA query/allocation.
        with patch.object(e.spline, 'log_prob', side_effect=density), \
             patch.object(optimizer, '_accelerator_graph_capture_health_check', return_value=None) as health:
            value = e.train_update(model, optimizer, images, rng)
            health.assert_called_once_with()
        self.assertEqual(value, expected_loss)
        self.assertTrue(torch.equal(seen[0], expected_x))
        self.assertTrue(torch.equal(rng.get_state(), reference.get_state()))
        self.assertTrue(torch.equal(images, before))
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters()))
        snapshot = e.runtime.cpu_clone(optimizer.state_dict())
        check_cpu_tree(self, snapshot)
        for state in snapshot['state'].values():
            self.assertEqual(state['step'].item(), 1)

    def test_gradient_finite_guard_precedes_adam_for_nan_inf_and_missing(self):
        for problem in ('nan', 'inf', 'missing'):
            with self.subTest(problem=problem):
                model = TinyDensity()
                optimizer = e.new_optimizer(model)
                original = {key: value.clone() for key, value in model.state_dict().items()}
                if problem != 'missing':
                    model.bias.register_hook(lambda grad, v=float(problem): torch.full_like(grad, v))
                density = (lambda m, x: m.scale * x.flatten(1).sum(1)) if problem == 'missing' else tiny_log_prob
                with patch.object(e.spline, 'log_prob', side_effect=density), patch.object(optimizer, 'step') as step:
                    with self.assertRaises(FloatingPointError):
                        e.train_update(model, optimizer, gray(2), private(43))
                    step.assert_not_called()
                self.assertEqual(optimizer.state, {})
                for key, value in model.state_dict().items():
                    self.assertTrue(torch.equal(value, original[key]))

    def test_loss_finite_guard_precedes_backward_and_zero_gradients_are_valid(self):
        for value in (float('nan'), float('inf')):
            model = TinyDensity()
            optimizer = e.new_optimizer(model)
            with patch.object(e.spline, 'log_prob', return_value=model.bias.expand(2) * value), \
                 patch.object(torch.Tensor, 'backward') as backward, patch.object(optimizer, 'step') as step:
                with self.assertRaises(FloatingPointError):
                    e.train_update(model, optimizer, gray(2), private(43))
                backward.assert_not_called()
                step.assert_not_called()
        model = TinyDensity()
        optimizer = e.new_optimizer(model)
        self.assertTrue(all(p.device.type == 'cpu' for p in model.parameters()))
        with patch.object(e.spline, 'log_prob', side_effect=lambda m, x: (m.scale * 0 + m.bias * 0).expand(len(x))), \
             patch.object(optimizer, '_accelerator_graph_capture_health_check', return_value=None) as health, \
             patch.object(optimizer, 'step', wraps=optimizer.step) as step:
            self.assertTrue(math.isfinite(e.train_update(model, optimizer, gray(2), private(43))))
            step.assert_called_once()
            health.assert_called_once_with()
        self.assertTrue(all(bool((p.grad == 0).all()) for p in model.parameters()))

    def source_fixture(self):
        folder = self.temp / 'sources'
        folder.mkdir()
        for index, name in enumerate(e.SOURCE_NAMES):
            (folder / name).write_text('fixture source ' + str(index), encoding='utf-8')
        plan = folder / 'plan.json'
        pins = {name: e.sha(folder / name) for name in e.SOURCE_NAMES}
        declaration = {'config': copy.deepcopy(e.CONFIG), 'model_config': copy.deepcopy(e.spline.CONFIG),
                       'source_pins': pins}
        plan.write_text(json.dumps(declaration), encoding='utf-8')
        return folder, plan, pins, declaration

    def test_fingerprint_and_exact_plan_source_pins_reject_tampering(self):
        folder, plan, pins, declaration = self.source_fixture()
        with patch.object(e, 'FOLDER', folder), patch.object(e, 'PLAN', plan):
            source = e.verify_plan(e.sha(plan), pins)
            self.assertEqual(source['sources_sha256'], pins)
            self.assertEqual(len(source['source_fingerprint']), 64)
            for key in ('config', 'model_config', 'source_pins'):
                changed = copy.deepcopy(declaration)
                changed[key]['fixture_tamper'] = True
                plan.write_text(json.dumps(changed), encoding='utf-8')
                with self.subTest(key=key), self.assertRaises(ValueError):
                    e.verify_plan(e.sha(plan), pins)
            plan.write_text(json.dumps(declaration), encoding='utf-8')
            for expected, supplied in ((None, pins), ('0' * 64, pins), (e.sha(plan), {})):
                with self.assertRaises(ValueError):
                    e.verify_plan(expected, supplied)
            (folder / e.SOURCE_NAMES[0]).write_text('modified after freeze', encoding='utf-8')
            with self.assertRaises(ValueError):
                e.verify_plan(e.sha(plan), pins)

    def test_launch_authorization_plan_and_exclusive_output_guards_before_gpu(self):
        output = self.temp / 'output'
        with patch.object(e, 'OUTPUT', output), patch.object(e, 'prepare', side_effect=AssertionError('No data')), \
             patch.object(e.runtime, 'cuda_runtime', side_effect=AssertionError('No CUDA context')) as cuda, \
             patch.object(e, 'new_optimizer', side_effect=AssertionError('No optimizer')), \
             patch.object(e.spline, 'new_model', side_effect=AssertionError('No model')):
            with patch.object(e, 'verify_plan') as verify:
                with self.assertRaises(PermissionError):
                    e.run()
                verify.assert_not_called()
            with patch.object(e, 'verify_plan', side_effect=ValueError('Plan rejected')):
                with self.assertRaises(ValueError):
                    e.run(authorized=True, gpu_released=True)
            with patch.object(e, 'verify_plan', return_value={}):
                output.mkdir()
                (output / 'sentinel').write_bytes(b'preserve')
                with patch.object(e.runtime, '_require_cuda_release', side_effect=AssertionError('Too late')):
                    with self.assertRaises(FileExistsError):
                        e.run(authorized=True, gpu_released=True)
                self.assertEqual((output / 'sentinel').read_bytes(), b'preserve')
                output = self.temp / 'never-created'
                with patch.object(e, 'OUTPUT', output), self.assertRaises(RuntimeError):
                    e.run(authorized=True, gpu_released=False)
                self.assertFalse(output.exists())
            cuda.assert_not_called()
        with self.assertRaises(RuntimeError):
            e.benchmark(gpu_released=False)

    def test_fixed_input_and_initial_indices_plan_guards_precede_model_init(self):
        inputs = {'batch_indices': torch.arange(200).reshape(2, 100), 'generation_noise': gray(1)}
        hashes = {key: e.d._tensor_sha256(value) for key, value in inputs.items()}
        declaration = {'fixed_input_sha256': hashes,
                       'initial_batch_indices_sha256': e.d._tensor_sha256(inputs['batch_indices'][0])}
        plan = self.temp / 'plan.json'
        ready = {'inputs': inputs, 'protected': {}, 'training_gray': gray(200)}
        for key in ('fixed_input_sha256', 'initial_batch_indices_sha256'):
            invalid = copy.deepcopy(declaration)
            invalid[key] = {} if key == 'fixed_input_sha256' else 'bad'
            plan.write_text(json.dumps(invalid), encoding='utf-8')
            with patch.object(e, 'OUTPUT', self.temp / 'output'), patch.object(e, 'PLAN', plan), \
                 patch.object(e, 'verify_plan', return_value={}), patch.object(e, 'prepare', return_value=ready), \
                 patch.object(e.runtime, '_require_cuda_release'), \
                 patch.object(e.runtime, 'cuda_runtime', return_value=ExitStack()), \
                 patch.object(e.spline, 'new_model') as model:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    e.run(authorized=True, gpu_released=True, source_pins={})
                model.assert_not_called()

    def test_schedule_and_budget_are_fixed_2400_prefix_21_states(self):
        self.assertEqual((e.CONFIG['updates'], e.CONFIG['batch_size'], e.CONFIG['checkpoint_every'], e.CONFIG['states']),
                         (2400, 100, 120, 21))
        self.assertEqual(e.CONFIG['private_cpu_seeds'],
                         {'training': 43, 'validation': 44, 'initialization': 45, 'final_training_eval': 46})
        self.assertEqual(e.CONFIG['selection'], 'fixed final RAW and EMA')
        self.assertFalse(e.CONFIG['reserved_seed_drawn'])
        self.assertEqual(e.parent.o.learning_rate(1), .001)
        self.assertEqual(e.parent.o.learning_rate(1200), .001)
        self.assertAlmostEqual(e.parent.o.learning_rate(2400), 1e-5, places=15)
        self.assertEqual(e.parent.o.learning_rate(1800), 1e-5 + (.001 - 1e-5) / 2)
        for step in (0, 2401):
            with self.assertRaises(ValueError):
                e.parent.o.learning_rate(step)

    def test_exclusive_json_pt_writes_plain_metadata_weights_only_native_cpu(self):
        metadata = {'torch_version': str(torch.__version__), 'inverse_steps': 8, 'flags': [False, True, None],
                    'state': {'weight': torch.arange(4, dtype=torch.float32)}, 'metric': .125}
        pt, js = self.temp / 'fixture.pt', self.temp / 'fixture.json'
        locations = []
        real_cpu_storage = e.cpu_storage
        def native(storage, location):
            locations.append(location)
            return real_cpu_storage(storage, location)
        with patch.object(e, 'cpu_storage', side_effect=native):
            e.write_pt(pt, metadata)
            restored = load_cpu(pt)
        self.assertTrue(locations)
        self.assertEqual(set(locations), {'cpu'})
        check_cpu_tree(self, restored)
        self.assertEqual(restored['torch_version'], str(torch.__version__))
        self.assertTrue(torch.equal(restored['state']['weight'], metadata['state']['weight']))
        e.write_json(js, {'metric': .125, 'flags': [False, None]})
        snapshots = {path: path.read_bytes() for path in (pt, js)}
        with self.assertRaises(FileExistsError):
            e.write_pt(pt, {'changed': True})
        with self.assertRaises(FileExistsError):
            e.write_json(js, {'changed': True})
        for path, content in snapshots.items():
            self.assertEqual(path.read_bytes(), content)
        storage = torch.zeros(1).untyped_storage()
        self.assertIs(e.cpu_storage(storage, 'cpu'), storage)
        for location in ('cuda:0', 'meta'):
            with self.assertRaises(ValueError):
                e.cpu_storage(storage, location)
        with self.assertRaises(ValueError):
            e.write_json(self.temp / 'nonfinite.json', {'value': float('nan')})

    def replay_fixture(self):
        folder, plan, pins, declaration = self.source_fixture()
        output = self.temp / 'replay'
        output.mkdir()
        model = TinyDensity()
        state = e.runtime.cpu_clone(model.state_dict())
        digest = e.d._state_sha256(state)
        bank = [{'step': step, 'state': copy.deepcopy(state), 'state_sha256': digest} for step in STEPS]
        with patch.object(e, 'FOLDER', folder):
            source = e.fingerprint()
        inputs = {'generation_noise': gray(2)}
        report = {**source, 'protected_assets_unchanged': {},
                  'input_sha256': {key: e.d._tensor_sha256(value) for key, value in inputs.items()},
                  'metadata': {'torch': str(torch.__version__), 'steps': 8}}
        cache = {'report': report, **inputs, 'raw_checkpoints': bank, 'ema_checkpoints': copy.deepcopy(bank)}
        for kind in ('raw', 'ema'):
            for name in ('samples', 'terminal'):
                key = kind + '_' + name
                cache[key] = gray(2)
                report[key + '_sha256'] = e.d._tensor_sha256(cache[key])
        def save():
            # Fixture mutation is confined to this TemporaryDirectory.
            torch.save(cache, output / 'pilot.pt')
            (output / 'metrics.json').write_text(json.dumps(report), encoding='utf-8')
            freeze = {**source, 'plan_sha256': e.sha(plan), 'pilot_sha256': e.sha(output / 'pilot.pt'),
                      'metrics_sha256': e.sha(output / 'metrics.json'),
                      'final_state_sha256': {'raw': digest, 'ema': digest}}
            (output / 'freeze.json').write_text(json.dumps(freeze), encoding='utf-8')
        save()
        return folder, plan, output, cache, report, save

    def test_loader_real_weights_only_fixture_native_cpu_eval_and_frozen_parameters(self):
        folder, plan, output, cache, report, save = self.replay_fixture()
        with patch.object(e, 'FOLDER', folder), patch.object(e, 'PLAN', plan), patch.object(e, 'OUTPUT', output), \
             patch.object(e.spline, 'new_model', side_effect=TinyDensity), \
             patch.object(e.runtime, 'verify_hashes') as verify, \
             patch.object(e, 'train_update', side_effect=AssertionError('No training')), \
             patch.object(e, 'new_optimizer', side_effect=AssertionError('No optimizer')), \
             patch.object(torch, 'manual_seed', side_effect=AssertionError('No global seed')):
            loaded = e.load_generator('ema')
            verify.assert_called_once_with({})
            self.assertFalse(any(child.training for child in loaded.modules()))
            self.assertTrue(all(p.device.type == 'cpu' and not p.requires_grad for p in loaded.parameters()))
            self.assertEqual(e.d._state_sha256(loaded.state_dict()), cache['ema_checkpoints'][-1]['state_sha256'])
            with self.assertRaises(ValueError):
                e.load_generator('best')

    def test_loader_rejects_input_state_step_and_bank_tampering(self):
        folder, plan, output, cache, report, save = self.replay_fixture()
        original = copy.deepcopy(cache)
        mutators = [lambda c: c['generation_noise'].add_(1),
                    lambda c: c['raw_checkpoints'][3].update(step=121),
                    lambda c: c['ema_checkpoints'][2]['state']['scale'].add_(1),
                    lambda c: c['raw_samples'].add_(1), lambda c: c['ema_terminal'].add_(1)]
        with patch.object(e, 'FOLDER', folder), patch.object(e, 'PLAN', plan), patch.object(e, 'OUTPUT', output), \
             patch.object(e.spline, 'new_model', side_effect=TinyDensity), patch.object(e.runtime, 'verify_hashes'):
            for index, mutate in enumerate(mutators):
                cache.clear()
                cache.update(copy.deepcopy(original))
                mutate(cache)
                save()  # Re-pin outer fixture files to exercise inner evidence checks.
                with self.subTest(mutation=index), self.assertRaises(ValueError):
                    e.load_generator()
            cache.clear()
            cache.update(copy.deepcopy(original))
            save()
            (output / 'metrics.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(ValueError):
                e.load_generator()


@contextmanager
def recorded_readonly(test):
    """Protect all recorded bytes, producers, plan and process CPU RNG."""
    paths = {str(path): e.sha(path) for path in e.OUTPUT.rglob('*') if path.is_file()}
    paths.update({str(e.FOLDER / name): e.sha(e.FOLDER / name) for name in e.SOURCE_NAMES})
    paths[str(e.PLAN)] = e.sha(e.PLAN)
    before = torch.get_rng_state().clone()
    old_open, old_path_open = builtins.open, Path.open
    def read_open(path, mode='r', *args, **kwargs):
        if any(flag in mode for flag in 'wax+'):
            raise AssertionError('Recorded checks must not write')
        return old_open(path, mode, *args, **kwargs)
    def read_path(path, mode='r', *args, **kwargs):
        if any(flag in mode for flag in 'wax+'):
            raise AssertionError('Recorded checks must not write')
        return old_path_open(path, mode, *args, **kwargs)
    try:
        with forbid_gpu(), e.runtime.cpu_runtime(), ExitStack() as stack:
            for name in ('run', 'benchmark', 'train_update', 'new_optimizer', 'prepare', 'write_pt', 'write_json'):
                stack.enter_context(patch.object(e, name, side_effect=AssertionError('Read-only recorded test')))
            stack.enter_context(patch.object(torch, 'save', side_effect=AssertionError('No writes')))
            stack.enter_context(patch.object(torch.optim, 'Adam', side_effect=AssertionError('No optimizer')))
            stack.enter_context(patch.object(builtins, 'open', side_effect=read_open))
            stack.enter_context(patch.object(Path, 'open', new=read_path))
            for name in ('mkdir', 'write_text', 'write_bytes', 'unlink', 'rename', 'replace'):
                stack.enter_context(patch.object(Path, name, side_effect=AssertionError('No mutation')))
            yield
    finally:
        test.assertTrue(torch.equal(before, torch.get_rng_state()), 'Recorded replay changed global RNG')
        e.runtime.verify_hashes(paths)
        test.assertEqual({str(path) for path in e.OUTPUT.rglob('*') if path.is_file()},
                         {path for path in paths if Path(path).is_relative_to(e.OUTPUT)})


@unittest.skipUnless(os.environ.get('SPLINE_RECORDED_RELEASED') == '1',
                     'Main must complete and explicitly release the recorded spline run')
class RecordedCPUChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if str(torch.__version__) != '2.11.0+cu128':
            raise AssertionError('Exact recorded replay requires declared Torch 2.11.0+cu128, CPU operations only')
        for name in ('freeze.json', 'metrics.json', 'pilot.pt', 'declared_inputs.pt'):
            if not (e.OUTPUT / name).is_file():
                raise AssertionError('Main must finish and freeze the one declared run first')

    def test_fixed_cache_plan_provenance_plain_metadata_and_all21_metric_records(self):
        with recorded_readonly(self):
            cache = load_cpu(e.OUTPUT / 'pilot.pt')
            declared = load_cpu(e.OUTPUT / 'declared_inputs.pt')
            report = cache['report']
            check_cpu_tree(self, cache)
            check_cpu_tree(self, declared)
            freeze = json.loads((e.OUTPUT / 'freeze.json').read_text(encoding='utf-8'))
            plan = json.loads(e.PLAN.read_text(encoding='utf-8'))
            self.assertEqual(report, json.loads((e.OUTPUT / 'metrics.json').read_text(encoding='utf-8')))
            self.assertEqual(freeze['pilot_sha256'], e.sha(e.OUTPUT / 'pilot.pt'))
            self.assertEqual(freeze['metrics_sha256'], e.sha(e.OUTPUT / 'metrics.json'))
            self.assertEqual(freeze['plan_sha256'], e.sha(e.PLAN))
            self.assertEqual(e.verify_plan(freeze['plan_sha256'], freeze['sources_sha256']), e.fingerprint())
            self.assertEqual(plan['fixed_input_sha256'], report['input_sha256'])
            self.assertEqual(plan['initial_batch_indices_sha256'], e.d._tensor_sha256(declared['batch_indices'][0]))
            self.assertEqual((report['updates'], report['batch_size'], report['parameters']), (2400, 100, 286264))
            self.assertEqual((report['optimizer_image_presentations'], report['initialization_image_presentations']), (240000, 100))
            self.assertFalse(report['official_test_used'])
            self.assertEqual(tuple(declared['batch_indices'].shape), (2400, 100))
            self.assertEqual(tuple(declared['generation_noise'].shape), (100, 1, 28, 28))
            self.assertEqual(tuple(declared['validation_dequantized'].shape), (565, 1, 28, 28))
            self.assertEqual(tuple(declared['training_eval_dequantized'].shape), (5277, 1, 28, 28))
            parent = load_cpu(e.parent.c.CPU_REFERENCE / 'declared_inputs.pt')
            schedule = load_cpu(e.parent.SCHEDULE)
            self.assertTrue(torch.equal(declared['batch_indices'], schedule['batch_indices'][:2400]))
            for name in ('training_ids', 'validation_ids', 'generation_noise'):
                self.assertTrue(torch.equal(declared[name], parent[name]), name)
            for name, digest in report['input_sha256'].items():
                self.assertTrue(torch.equal(cache[name], declared[name]), name)
                self.assertEqual(e.d._tensor_sha256(declared[name]), digest)
            clean, labels = e.d.load_mnist(e.d.ROOT, 'train')
            self.assertTrue(bool((labels[declared['training_ids']] == 4).all()))
            self.assertTrue(bool((labels[declared['validation_ids']] == 4).all()))
            training = clean[declared['training_ids']]
            validation = clean[declared['validation_ids']]
            self.assertTrue(torch.equal(declared['initialization_dequantized'],
                                        oracle_dequant(training[declared['batch_indices'][0]], private(45))))
            self.assertTrue(torch.equal(declared['validation_dequantized'], oracle_dequant(validation, private(44))))
            self.assertTrue(torch.equal(declared['training_eval_dequantized'], oracle_dequant(training, private(46))))
            self.assertEqual([row['step'] for row in report['history']], list(STEPS))
            for row in report['history']:
                self.assertEqual(row['learning_rate'], .001 if row['step'] == 0 else e.parent.o.learning_rate(row['step']))
                self.assertIsNone(row['training_nats_per_dim']) if row['step'] == 0 else self.assertTrue(math.isfinite(row['training_nats_per_dim']))
                for kind in ('raw', 'ema'):
                    score = row[kind]
                    self.assertEqual(set(score), {'dequantized_nll_upper_bound_nats_per_dim', 'bits_per_dim_bound'})
                    nats = score['dequantized_nll_upper_bound_nats_per_dim']
                    self.assertTrue(math.isfinite(nats))
                    self.assertEqual(score['bits_per_dim_bound'], nats / math.log(2))
            for kind in ('raw', 'ema'):
                score = report['final_training_fixed_task'][kind]
                self.assertTrue(math.isfinite(score['dequantized_nll_upper_bound_nats_per_dim']))
                self.assertEqual(score['bits_per_dim_bound'], score['dequantized_nll_upper_bound_nats_per_dim'] / math.log(2))
            e.runtime.verify_hashes(report['protected_assets_unchanged'])

    def test_all42_states_21_adam_snapshots_private43_stream_and_init_flags(self):
        with recorded_readonly(self):
            cache = load_cpu(e.OUTPUT / 'pilot.pt')
            rng = private(43)
            last_step = 0
            for index, step in enumerate(STEPS):
                for _ in range(step - last_step):
                    torch.rand((100, 1, 28, 28), generator=rng, dtype=torch.float32, device='cpu')
                checkpoint = load_cpu(e.OUTPUT / f'checkpoint_{step:04d}.pt')
                check_cpu_tree(self, checkpoint)
                self.assertEqual(checkpoint['step'], step)
                self.assertEqual(checkpoint['source_fingerprint'], cache['report']['source_fingerprint'])
                self.assertEqual(checkpoint['metric'], cache['report']['history'][index])
                self.assertTrue(torch.equal(checkpoint['training_rng_state'], rng.get_state()))
                optimizer = checkpoint['optimizer']
                self.assertEqual(len(optimizer['param_groups']), 1)
                group = optimizer['param_groups'][0]
                self.assertEqual((tuple(group['betas']), group['eps'], group['weight_decay']), ((.9, .999), 1e-8, 0.))
                self.assertEqual(group['lr'], .001 if not step else e.parent.o.learning_rate(step))
                self.assertEqual(len(optimizer['state']), len(group['params']) if step else 0)
                for moment in optimizer['state'].values():
                    self.assertEqual(int(moment['step']), step)
                    self.assertEqual(moment['exp_avg'].shape, moment['exp_avg_sq'].shape)
                for kind in ('raw', 'ema'):
                    bank = cache[kind + '_checkpoints']
                    self.assertEqual([entry['step'] for entry in bank], list(STEPS))
                    entry = bank[index]
                    self.assertEqual(entry['state_sha256'], e.d._state_sha256(entry['state']))
                    self.assertEqual(entry['state_sha256'], e.d._state_sha256(checkpoint[kind + '_state']))
                    model = e.portable(entry['state'])
                    self.assertFalse(any(module.training for module in model.modules()))
                    self.assertTrue(all(p.device.type == 'cpu' and not p.requires_grad for p in model.parameters()))
                    self.assertTrue(model.initialized)
                    flags = [value for name, value in entry['state'].items() if name.endswith('.initialized')]
                    self.assertEqual(len(flags), 8)
                    self.assertTrue(all(value.dtype == torch.bool and bool(value) for value in flags))
                    self.assertEqual(e.d._state_sha256(model.state_dict()), entry['state_sha256'])
                if step == 0:
                    self.assertEqual(e.d._state_sha256(checkpoint['raw_state']), e.d._state_sha256(checkpoint['ema_state']))
                    fresh = e.spline.new_model(seed=42)
                    e.spline.initialize(fresh, cache['initialization_dequantized'])
                    for name, value in fresh.state_dict().items():
                        # CPU/GPU float64 reductions may round tiny ActNorm
                        # statistics differently; checkpoint/cache hashes above
                        # remain exact, as do all integer and bool buffers.
                        recorded = checkpoint['raw_state'][name]
                        if value.is_floating_point():
                            torch.testing.assert_close(value, recorded, rtol=2e-6, atol=2e-6, msg=name)
                        else:
                            self.assertTrue(torch.equal(value, recorded), name)
                last_step = step
            for kind in ('raw', 'ema'):
                self.assertEqual(cache[kind + '_checkpoints'][-1]['state_sha256'], cache['report']['final_state_sha256'][kind])

    def test_final_raw_ema_all200_samples_terminal_exact_and_every_png_cell(self):
        with recorded_readonly(self):
            cache = load_cpu(e.OUTPUT / 'pilot.pt')
            noise = cache['generation_noise']
            original_noise = noise.clone()
            for kind in ('raw', 'ema'):
                model = e.load_generator(kind)
                before = e.d._state_sha256(model.state_dict())
                with patch.object(torch, 'rand', side_effect=AssertionError('No fresh noise')), \
                     patch.object(torch, 'randn', side_effect=AssertionError('No fresh noise')):
                    result = e.spline.generate(model, noise)
                self.assertEqual(result['metadata']['inverse_coupling_steps'], 8)
                for name in ('samples', 'terminal'):
                    tensor = result[name]
                    self.assertEqual((tuple(tensor.shape), tensor.dtype, tensor.device.type), ((100, 1, 28, 28), torch.float32, 'cpu'))
                    self.assertTrue(torch.equal(tensor, cache[kind + '_' + name]))
                    self.assertEqual(e.d._tensor_sha256(tensor), cache['report'][kind + '_' + name + '_sha256'])
                    self.assertFalse(tensor.requires_grad)
                self.assertTrue(torch.equal(result['samples'], result['terminal'].clamp(0, 1)))
                self.assertTrue(torch.equal(noise, original_noise))
                self.assertEqual(before, e.d._state_sha256(model.state_dict()))
                terminal = result['terminal']
                clipping = cache['report'][kind + '_display_clipping']
                self.assertEqual(clipping, {'minimum': float(terminal.min()), 'maximum': float(terminal.max()),
                                           'fraction_outside_01': float(((terminal < 0) | (terminal > 1)).float().mean())})
                with Image.open(e.OUTPUT / f'final_{kind}_all100.png') as page:
                    self.assertEqual((page.size, page.mode), ((1120, 1424), 'RGB'))
                    for index, sample in enumerate(result['samples']):
                        pixels = (sample[0] * 255).round().clamp(0, 255).to(torch.uint8)
                        expected = Image.frombytes('L', (28, 28), pixels.numpy().tobytes()).resize(
                            (112, 112), Image.Resampling.NEAREST).convert('RGB')
                        x, y = index % 10 * 112, index // 10 * 138 + 64
                        self.assertEqual(page.crop((x, y, x + 112, y + 112)).tobytes(), expected.tobytes(), (kind, index))


if __name__ == '__main__':
    unittest.main()
