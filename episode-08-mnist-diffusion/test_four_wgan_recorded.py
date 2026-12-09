"""CPU fixture checks now; recorded checks only after main's explicit release.

Run WGANRecordedFixtureTests in the original CPU environment. After a completed
run, set WGAN_RECORDED_RELEASED=1 and use the declared sampling provider before
running RecordedWGANTests. No test calls run/benchmark or draws a noise bank.
"""
from contextlib import ExitStack, contextmanager
import builtins
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

import four_wgan_gp as w

STEPS = tuple(range(0, 2401, 120))
# The producer's unit test declares these for float32 alone-versus-batch output.
SAMPLE_RTOL, SAMPLE_ATOL = 2e-5, 2e-6
FROZEN_MODEL_SHA = 'ca82f801f2c46d9f0d142d4b627cf53d068faa059eb0d48dac4cfb420f34369b'
FROZEN_UNIT_SHA = 'ea170d3882c148fdb466afc02ea7475950b89812f7dd39ab98297ecc3a1df23e'


def load_cpu(path):
    """Reject CUDA serialization tags rather than hiding them with map_location."""
    def cpu_storage(storage, location):
        if location != 'cpu':
            raise AssertionError(f'Non-CPU storage tag {location!r} in {path}')
        return storage
    return torch.load(path, map_location=cpu_storage, weights_only=True)


def assert_cpu_tree(test, value):
    if isinstance(value, torch.Tensor):
        test.assertEqual(value.device.type, 'cpu')
        test.assertFalse(value.requires_grad)
        if value.is_floating_point():
            test.assertTrue(bool(torch.isfinite(value).all()))
    elif isinstance(value, dict):
        for item in value.values():
            assert_cpu_tree(test, item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            assert_cpu_tree(test, item)


def assert_adam_snapshot(test, optimizer, parameters, updates):
    assert_cpu_tree(test, optimizer)
    test.assertEqual(len(optimizer['param_groups']), 1)
    group = optimizer['param_groups'][0]
    test.assertEqual((group['lr'], tuple(group['betas']), group['eps'], group['weight_decay']),
                     (1e-4, (0., .9), 1e-8, 0.))
    test.assertFalse(group.get('amsgrad', False))
    identities = group['params']
    test.assertEqual(len(identities), len(parameters))
    test.assertEqual(len(set(identities)), len(identities))
    test.assertEqual(set(optimizer['state']), set(identities) if updates else set())
    if updates:
        for identity, parameter in zip(identities, parameters.values(), strict=True):
            entry = optimizer['state'][identity]
            test.assertEqual(entry['step'].ndim, 0)
            test.assertEqual(entry['step'].item(), updates)
            for name in ('exp_avg', 'exp_avg_sq'):
                test.assertEqual(entry[name].shape, parameter.shape)
                test.assertEqual(entry[name].dtype, parameter.dtype)
            test.assertTrue(bool((entry['exp_avg_sq'] >= 0).all()))


def assert_checkpoint(test, snapshot, step, banks, history, source):
    assert_cpu_tree(test, snapshot)
    test.assertEqual((snapshot['step'], snapshot['critic_updates']), (step, step * 5))
    test.assertEqual(snapshot['source'], source)
    test.assertEqual(snapshot['metric'], history)
    test.assertEqual((history['step'], history['critic_updates']), (step, step * 5))
    for kind, key in (('raw', 'raw_state'), ('ema', 'ema_state'), ('critic', 'critic_state')):
        expected = banks[kind]
        test.assertEqual(expected['step'], step)
        test.assertEqual(w.d._state_sha256(snapshot[key]), expected['state_sha256'])
        test.assertEqual(w.d._state_sha256(expected['state']), expected['state_sha256'])
        test.assertEqual(set(snapshot[key]), set(expected['state']))
        for name, tensor in snapshot[key].items():
            test.assertTrue(torch.equal(tensor, expected['state'][name]), (kind, step, name))
    assert_adam_snapshot(test, snapshot['generator_optimizer'], snapshot['raw_state'], step)
    assert_adam_snapshot(test, snapshot['critic_optimizer'], snapshot['critic_state'], step * 5)
    private = snapshot['training_rng_state']
    test.assertEqual(private.dtype, torch.uint8)
    test.assertEqual(private.ndim, 1)
    test.assertGreater(private.numel(), 0)
    # Validate the saved private state without seeding or drawing any values.
    restored = torch.Generator(device='cpu')
    restored.set_state(private)
    test.assertTrue(torch.equal(private, restored.get_state()))


def assert_png_cells(test, path, samples):
    test.assertEqual(samples.shape, (100, 1, 28, 28))
    with Image.open(path) as page:
        test.assertEqual((page.size, page.mode), ((1120, 1424), 'RGB'))
        for index, sample in enumerate(samples):
            x, y = index % 10 * 112, index // 10 * 138 + 64
            pixels = (sample[0] * 255).round().clamp(0, 255).to(torch.uint8)
            with Image.frombytes('L', (28, 28), pixels.numpy().tobytes()) as native:
                expected = native.resize((112, 112), Image.Resampling.NEAREST).convert('RGB')
                observed = page.crop((x, y, x + 112, y + 112))
                try:
                    test.assertEqual(observed.tobytes(), expected.tobytes(), index)
                finally:
                    expected.close()
                    observed.close()


@contextmanager
def readonly(test, root, *, recorded=False):
    """Fail writes/optimizer creation/training/redraws; check caller RNG and hashes."""
    cuda = recorded and torch.version.cuda is not None
    if cuda and os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise AssertionError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before interpreter startup')
    before = w.h.rng_snapshot(cuda=cuda)
    files = {str(path): w.p.file_sha256(path) for path in root.rglob('*') if path.is_file()}
    for path in (Path(w.__file__), w.FOLDER / 'test_four_wgan_gp.py', Path(__file__)):
        files[str(path)] = w.p.file_sha256(path)
    names = {str(path) for path in root.rglob('*') if path.is_file()}
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    original_open, original_path_open = builtins.open, Path.open

    def read_open(path, mode='r', *args, **kwargs):
        if any(flag in mode for flag in 'wax+'):
            raise AssertionError('Replay must not write files')
        return original_open(path, mode, *args, **kwargs)

    def read_path(path, mode='r', *args, **kwargs):
        if any(flag in mode for flag in 'wax+'):
            raise AssertionError('Replay must not write files')
        return original_path_open(path, mode, *args, **kwargs)

    try:
        with w.h.cpu_runtime(), ExitStack() as stack:
            for name in ('run', 'benchmark_cuda', '_optimizers', 'train_critic', 'train_generator', '_draw_noise'):
                stack.enter_context(patch.object(w, name, side_effect=AssertionError('No training/optimizer/benchmark/draw')))
            stack.enter_context(patch.object(torch.optim, 'Adam', side_effect=AssertionError('No optimizer creation')))
            stack.enter_context(patch.object(torch, 'randn', side_effect=AssertionError('No new Gaussian values')))
            stack.enter_context(patch.object(torch, 'rand', side_effect=AssertionError('No new interpolation values')))
            stack.enter_context(patch.object(torch, 'save', side_effect=AssertionError('No writes')))
            stack.enter_context(patch.object(builtins, 'open', side_effect=read_open))
            stack.enter_context(patch.object(Path, 'open', new=read_path))
            for name in ('mkdir', 'write_text', 'write_bytes', 'unlink', 'rename', 'replace'):
                stack.enter_context(patch.object(Path, name, side_effect=AssertionError('No file mutation')))
            stack.enter_context(patch.object(Image.Image, 'save', side_effect=AssertionError('No PNG writes')))
            yield
    finally:
        sys.dont_write_bytecode = old_bytecode
        after = w.h.rng_snapshot(cuda=cuda)
        test.assertTrue(torch.equal(before['cpu'], after['cpu']))
        test.assertEqual(len(before['cuda']), len(after['cuda']))
        for left, right in zip(before['cuda'], after['cuda'], strict=True):
            test.assertTrue(torch.equal(left, right))
        w.c.verify_hashes(files)
        test.assertEqual(names, {str(path) for path in root.rglob('*') if path.is_file()})


class WGANRecordedFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.version.cuda is not None:
            raise AssertionError('Use original CPU-only interpreter for fixture tests')
        cls.runtime = w.h.cpu_runtime()
        cls.runtime.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.runtime.__exit__(None, None, None)

    @contextmanager
    def fixture(self):
        with tempfile.TemporaryDirectory(prefix='wgan-recorded-fixture-') as temporary:
            output = Path(temporary)
            # CPU factories only; no optimizer or random training/noise tensor draws.
            generator, critic = w.new_models()
            raw = w.d.clone_state(generator)
            ema = w.h.cpu_clone(raw)
            ema['net.8.bias'].add_(.01)
            disc = w.d.clone_state(critic)
            source = w.fingerprint()
            stored = load_cpu(w.SCHEDULE)
            inputs = {name: stored[name] for name in ('training_ids', 'validation_ids', 'batch_indices', 'generation_noise')}
            states = {'raw': raw, 'ema': ema, 'critic': disc}
            banks = {kind: [{'step': step, 'state': state, 'state_sha256': w.d._state_sha256(state)}
                             for step in STEPS] for kind, state in states.items()}
            history = [{'step': step, 'critic_updates': step * 5, 'raw': {}, 'ema': {}} for step in STEPS]
            report = {'config': copy.deepcopy(w.CONFIG), **source, 'history': history,
                      'protected_assets_unchanged': {},
                      'input_sha256': {name: w.d._tensor_sha256(value) for name, value in inputs.items()},
                      'final_state_sha256': {kind: bank[-1]['state_sha256'] for kind, bank in banks.items()}}
            cache = {'report': report, **inputs,
                     **{kind + '_checkpoints': bank for kind, bank in banks.items()}}
            for kind in ('raw', 'ema'):
                samples = w.generate(w._portable(states[kind]), inputs['generation_noise'])
                cache[kind + '_samples'] = samples
                report[kind + '_samples_sha256'] = w.d._tensor_sha256(samples)
                w.p.save_grid(samples, output / f'final_{kind}_all100.png', 'Synthetic CPU loader fixture')
            w._write_json(output / 'metrics.json', report)
            w._write_pt(output / 'pilot.pt', cache)
            w._write_json(output / 'freeze.json', {**source,
                'pilot_sha256': w.p.file_sha256(output / 'pilot.pt'),
                'metrics_sha256': w.p.file_sha256(output / 'metrics.json'),
                'final_state_sha256': report['final_state_sha256']})
            with patch.object(w, 'OUTPUT', output):
                yield output, cache

    def test_fixture_loader_regenerates_raw_ema_readonly_without_gpu_queries(self):
        with ExitStack() as stack:
            for name in ('device_count', 'is_available', 'current_device', 'get_rng_state', 'get_rng_state_all', 'synchronize'):
                stack.enter_context(patch.object(torch.cuda, name, side_effect=AssertionError('No GPU query')))
            with self.fixture() as (output, cache):
                with readonly(self, output):
                    for kind in ('raw', 'ema'):
                        model = w.load_generator(kind)
                        self.assertFalse(model.training)
                        self.assertTrue(all(not param.requires_grad and param.device.type == 'cpu' for param in model.parameters()))
                        actual = w.generate(model, cache['generation_noise'])
                        self.assertTrue(torch.equal(actual, cache[kind + '_samples']))
                        for index in (0, 49, 99):
                            torch.testing.assert_close(w.generate(model, cache['generation_noise'][index:index + 1]),
                                                       actual[index:index + 1], rtol=SAMPLE_RTOL, atol=SAMPLE_ATOL)

    def test_fixture_png_every_cell_and_loader_rejects_tampered_cache(self):
        with self.fixture() as (output, cache):
            for kind in ('raw', 'ema'):
                assert_png_cells(self, output / f'final_{kind}_all100.png', cache[kind + '_samples'])
            with (output / 'pilot.pt').open('ab') as stream:
                stream.write(b'fixture tamper')
            with self.assertRaisesRegex(ValueError, 'cache changed'):
                w.load_generator('raw')

    def test_checkpoint_schema_two_cpu_optimizers_private_rng_and_tamper(self):
        generator, critic = w.new_models()
        raw, disc = w.d.clone_state(generator), w.d.clone_state(critic)
        states = {'raw': raw, 'ema': w.h.cpu_clone(raw), 'critic': disc}
        source = w.fingerprint()
        step = 120
        banks = {kind: {'step': step, 'state': state, 'state_sha256': w.d._state_sha256(state)}
                 for kind, state in states.items()}

        def fake_adam(parameters, updates):
            return {'param_groups': [{'params': list(range(len(parameters))), 'lr': 1e-4,
                                     'betas': (0., .9), 'eps': 1e-8, 'weight_decay': 0.}],
                    'state': {index: {'step': torch.tensor(float(updates)),
                                     'exp_avg': torch.zeros_like(value), 'exp_avg_sq': torch.zeros_like(value)}
                              for index, value in enumerate(parameters.values())}}

        metric = {'step': step, 'critic_updates': step * 5}
        snapshot = {'step': step, 'critic_updates': step * 5, 'source': source, 'metric': metric,
                    'raw_state': states['raw'], 'ema_state': states['ema'], 'critic_state': states['critic'],
                    'generator_optimizer': fake_adam(raw, step), 'critic_optimizer': fake_adam(disc, step * 5),
                    'training_rng_state': torch.get_rng_state().clone()}
        with tempfile.TemporaryDirectory(prefix='wgan-checkpoint-fixture-') as temporary:
            path = Path(temporary) / 'checkpoint.pt'
            w._write_pt(path, snapshot)
            restored = load_cpu(path)
            assert_checkpoint(self, restored, step, banks, metric, source)
            restored['generator_optimizer']['state'][0]['step'].sub_(1)
            with self.assertRaises(AssertionError):
                assert_checkpoint(self, restored, step, banks, metric, source)


@unittest.skipUnless(os.environ.get('WGAN_RECORDED_RELEASED') == '1',
                     'Requires main-completed run and explicit recorded-test release')
class RecordedWGANTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for path, expected in ((Path(w.__file__), FROZEN_MODEL_SHA),
                               (w.FOLDER / 'test_four_wgan_gp.py', FROZEN_UNIT_SHA)):
            if w.p.file_sha256(path) != expected:
                raise AssertionError('Main-frozen WGAN source/unit file changed: ' + str(path))
        if not (w.OUTPUT / 'freeze.json').is_file():
            raise AssertionError('Main has not completed/frozen the WGAN run')
        if str(torch.__version__) != '2.11.0+cu128':
            raise AssertionError('Exact CPU sampling replay requires declared Torch2.11.0+cu128 provider')
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
            raise AssertionError('CUBLAS configuration must precede interpreter startup')

    def test_all21_g_d_ema_states_two_cpu_optimizers_private_rng_and_budgets(self):
        with readonly(self, w.OUTPUT, recorded=True):
            cache = load_cpu(w.OUTPUT / 'pilot.pt')
            report = cache['report']
            source = w.fingerprint()
            history = report['history']
            self.assertEqual([item['step'] for item in history], list(STEPS))
            self.assertEqual([item['critic_updates'] for item in history], [step * 5 for step in STEPS])
            self.assertEqual((w.CONFIG['generator_cycles'], w.CONFIG['critic_updates'], w.CONFIG['batch_size']), (2400, 12000, 100))
            self.assertEqual(w.CONFIG['critic_steps_per_cycle'], 5)
            self.assertEqual({path.name for path in w.OUTPUT.glob('checkpoint_*.pt')},
                             {f'checkpoint_{step:04d}.pt' for step in STEPS})
            rng_states = []
            for index, step in enumerate(STEPS):
                banks = {kind: cache[kind + '_checkpoints'][index] for kind in ('raw', 'ema', 'critic')}
                checkpoint = load_cpu(w.OUTPUT / f'checkpoint_{step:04d}.pt')
                assert_checkpoint(self, checkpoint, step, banks, history[index], source)
                self.assertEqual(json.loads((w.OUTPUT / f'metrics_{step:04d}.json').read_text()), history[index])
                rng_states.append(w.d._tensor_sha256(checkpoint['training_rng_state']))
            self.assertEqual(len(set(rng_states)), 21)
            initial = load_cpu(w.OUTPUT / 'checkpoint_0000.pt')['training_rng_state']
            private = torch.Generator(device='cpu').manual_seed(43)
            self.assertTrue(torch.equal(initial, private.get_state()))  # State only; no draws.

    def test_final_raw_ema_full100_regenerate_without_optimizer_mutation_or_rng_change(self):
        with readonly(self, w.OUTPUT, recorded=True):
            cache = load_cpu(w.OUTPUT / 'pilot.pt')
            noise = cache['generation_noise']
            self.assertEqual(noise.shape, (100, 1, 28, 28))
            original_noise = noise.clone()
            for kind in ('raw', 'ema'):
                model = w.load_generator(kind)
                self.assertTrue(all(param.device.type == 'cpu' and not param.requires_grad for param in model.parameters()))
                before = w.d._state_sha256(model.state_dict())
                self.assertEqual(before, cache['report']['final_state_sha256'][kind])
                model.train()
                model.net[0].eval()  # Preserve a mixed caller mode tree as well.
                modes = [module.training for module in model.modules()]
                actual = model.generate(noise)
                self.assertTrue(torch.equal(actual, cache[kind + '_samples']))
                self.assertEqual(w.d._tensor_sha256(actual), cache['report'][kind + '_samples_sha256'])
                self.assertEqual(modes, [module.training for module in model.modules()])
                self.assertEqual(before, w.d._state_sha256(model.state_dict()))
                self.assertTrue(bool(torch.isfinite(actual).all()))
                self.assertTrue(bool(((actual >= 0) & (actual <= 1)).all()))
                self.assertTrue(bool(((actual > 0) & (actual < 1)).any()))
            self.assertTrue(torch.equal(noise, original_noise))

    def test_each_of100_outputs_alone_matches_batch_with_declared_float32_tolerance(self):
        with readonly(self, w.OUTPUT, recorded=True):
            cache = load_cpu(w.OUTPUT / 'pilot.pt')
            noise = cache['generation_noise']
            for kind in ('raw', 'ema'):
                model = w.load_generator(kind)
                batched = model.generate(noise)
                for index in range(100):
                    with self.subTest(state=kind, image=index):
                        alone = model.generate(noise[index:index + 1])
                        torch.testing.assert_close(alone, batched[index:index + 1],
                                                   rtol=SAMPLE_RTOL, atol=SAMPLE_ATOL)

    def test_both_final_pngs_contain_every_saved_grayscale_pixel_in_original_order(self):
        with readonly(self, w.OUTPUT, recorded=True):
            cache = load_cpu(w.OUTPUT / 'pilot.pt')
            for kind in ('raw', 'ema'):
                assert_png_cells(self, w.OUTPUT / f'final_{kind}_all100.png', cache[kind + '_samples'])

    def test_provenance_inputs_source_tests_environment_prior_assets_and_final_hashes(self):
        with readonly(self, w.OUTPUT, recorded=True):
            cache = load_cpu(w.OUTPUT / 'pilot.pt')
            report = cache['report']
            freeze = json.loads((w.OUTPUT / 'freeze.json').read_text())
            self.assertEqual(json.loads((w.OUTPUT / 'metrics.json').read_text()), report)
            for key, value in w.fingerprint().items():
                self.assertEqual(freeze[key], value)
                self.assertEqual(report[key], value)
            self.assertEqual(freeze['pilot_sha256'], w.p.file_sha256(w.OUTPUT / 'pilot.pt'))
            self.assertEqual(freeze['metrics_sha256'], w.p.file_sha256(w.OUTPUT / 'metrics.json'))
            self.assertEqual(freeze['final_state_sha256'], report['final_state_sha256'])
            self.assertEqual(report['config'], w.CONFIG)
            self.assertEqual(report['manifest_sha256'], w.PINS[str(w.MANIFEST)])
            self.assertEqual(report['manifest_sha256'], w.p.file_sha256(w.MANIFEST))
            self.assertEqual(report['sources_sha256']['candidate'], FROZEN_MODEL_SHA)
            self.assertEqual(report['experiment_plan'], {'path': str(w.PLAN), 'sha256': w.PINS[str(w.PLAN)]})
            self.assertEqual(report['experiment_plan']['sha256'], w.p.file_sha256(w.PLAN))
            self.assertEqual(report['schedule_validation'], {'complete_passes': 227, 'remaining_images': 2121,
                                                           'real_image_presentations': 1200000})
            protected = report['protected_assets_unchanged']
            self.assertGreaterEqual(len(protected), 143)  # At least141 prior assets + own model/unit test.
            parent = load_cpu(w.c.CPU_REFERENCE / 'pilot.pt')['report']
            prior = {**parent['protected_assets_unchanged'], **w.PINS}
            for name, digest in parent['sources_sha256'].items():
                path = w.FOLDER / ('four_pixelcnn.py' if name == 'candidate' else name + '.py')
                prior[str(path)] = digest
            self.assertGreaterEqual(len(prior), 141)
            for path, digest in prior.items():
                self.assertEqual(protected[path], digest)
            for path in (Path(w.__file__), w.FOLDER / 'test_four_wgan_gp.py'):
                self.assertEqual(protected[str(path)], w.p.file_sha256(path))
            w.c.verify_hashes(protected)
            declared = load_cpu(w.OUTPUT / 'declared_inputs.pt')
            original = load_cpu(w.SCHEDULE)
            for name in ('training_ids', 'validation_ids', 'batch_indices', 'generation_noise'):
                self.assertTrue(torch.equal(cache[name], declared[name]))
                self.assertTrue(torch.equal(cache[name], original[name]))
                self.assertEqual(w.d._tensor_sha256(cache[name]), report['input_sha256'][name])
            w.validate_schedule(cache['batch_indices'])
            self.assertEqual(cache['batch_indices'].shape, (12000, 100))
            self.assertEqual((len(cache['training_ids']), len(cache['validation_ids'])), (5277, 565))
            self.assertFalse(bool(torch.isin(cache['training_ids'], cache['validation_ids']).any()))
            self.assertEqual(w.OUTPUT.name, 'fours_wgan_gp_v1')
            assert_cpu_tree(self, cache)


if __name__ == '__main__':
    unittest.main()
