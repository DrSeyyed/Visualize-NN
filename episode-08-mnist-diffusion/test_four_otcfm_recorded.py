"""Read-only recorded-run checks; Main must explicitly release execution."""
from contextlib import ExitStack, contextmanager
import builtins
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from PIL import Image
import torch

import four_otcfm as m
import four_otcfm_comparison as comparison

STEPS = tuple(range(0, 2401, 120))
SOURCE_PINS = {
    'four_otcfm.py': 'f3288754ce27bf4857898b9d5ee4599d7b0edb81f3cb366d53a34384f15864a6',
    'test_four_otcfm.py': '17afd74ac8e990c4e64f090ecd7c1d1f2a5280c5db4a2afa241818d1c804e45b',
    'four_ot_assignment.py': 'bb37d17a5ccaab41fc9ab1b32b3083ca2ef3976acc875b33e18258bf52cb8424',
    'test_four_ot_assignment.py': '53e881354639e008f29f4fda13d3e4656ad8e456fa002c1553d5de43e4843c1c',
}
PLAN_SHA = '9cbf38aa653c43941b3059b285eb05879e2c0e733b4dc2bdd989e2142afa521e'


def cpu_tree(test, value):
    if isinstance(value, torch.Tensor):
        test.assertEqual(value.device.type, 'cpu')
        test.assertFalse(value.requires_grad)
        if value.is_floating_point() or value.is_complex():
            test.assertTrue(bool(torch.isfinite(value).all()))
    elif isinstance(value, dict):
        for item in value.values():
            cpu_tree(test, item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            cpu_tree(test, item)


def load(path):
    return comparison.load_checkpoint(path)


def load_parent(path):
    def cpu_storage(storage, location):
        if location != 'cpu':
            raise AssertionError('Serialized storage is not CPU: ' + location)
        return storage
    return torch.load(path, map_location=cpu_storage, weights_only=True)


@contextmanager
def readonly(test):
    paths = {str(path): m._sha(path) for path in m.OUTPUT.rglob('*') if path.is_file()}
    paths.update({str(m.FOLDER / name): m._sha(m.FOLDER / name) for name in m.SOURCE_NAMES})
    paths[str(m.PLAN)] = m._sha(m.PLAN)
    paths[str(m.MANIFEST)] = m._sha(m.MANIFEST)
    before = torch.get_rng_state().clone()
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    original_open, original_path_open = builtins.open, Path.open

    def open_read(path, mode='r', *args, **kwargs):
        if any(flag in mode for flag in 'wax+'):
            raise AssertionError('Replay must not write')
        return original_open(path, mode, *args, **kwargs)

    def path_read(path, mode='r', *args, **kwargs):
        if any(flag in mode for flag in 'wax+'):
            raise AssertionError('Replay must not write')
        return original_path_open(path, mode, *args, **kwargs)

    try:
        with m.h.cpu_runtime(), ExitStack() as stack:
            for name in ('run', 'benchmark_cuda', 'new_optimizer', 'train_batch', 'draw_training'):
                stack.enter_context(patch.object(m, name, side_effect=AssertionError('No training or draws')))
            for name in ('randn', 'rand', 'save'):
                stack.enter_context(patch.object(torch, name, side_effect=AssertionError('No draws or writes')))
            stack.enter_context(patch.object(torch.optim, 'Adam', side_effect=AssertionError('No optimizer')))
            stack.enter_context(patch.object(builtins, 'open', side_effect=open_read))
            stack.enter_context(patch.object(Path, 'open', new=path_read))
            for name in ('mkdir', 'write_text', 'write_bytes', 'unlink', 'rename', 'replace'):
                stack.enter_context(patch.object(Path, name, side_effect=AssertionError('No mutation')))
            yield
    finally:
        sys.dont_write_bytecode = old_bytecode
        test.assertTrue(torch.equal(before, torch.get_rng_state()))
        m.w.c.verify_hashes(paths)
        test.assertEqual({path for path in paths if Path(path).is_relative_to(m.OUTPUT)},
                         {str(path) for path in m.OUTPUT.rglob('*') if path.is_file()})


@unittest.skipUnless(os.environ.get('OTCFM_RECORDED_RELEASED') == '1',
                     'Requires Main-completed run and explicit recorded-test release')
class RecordedPairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if str(torch.__version__) != '2.11.0+cu128':
            raise AssertionError('Exact CPU replay requires the declared Torch 2.11 CUDA environment')
        for name, digest in SOURCE_PINS.items():
            if m._sha(m.FOLDER / name) != digest:
                raise AssertionError('Frozen source changed: ' + name)
        if m._sha(m.PLAN) != PLAN_SHA:
            raise AssertionError('Frozen plan changed')
        if len(comparison.PORTABLE_MANIFEST_SHA) != 64:
            raise AssertionError('Main must pin the portable manifest before replay')
        for variant in m.VARIANTS:
            if not (m.OUTPUT / variant / 'freeze.json').is_file():
                raise AssertionError('Both variants must be completed and frozen')

    def test_checkpoints_pair_stream_and_fixed_validation(self):
        with readonly(self):
            caches = {variant: load(m.OUTPUT / variant / 'pilot.pt') for variant in m.VARIANTS}
            declared = load(m.OUTPUT / 'declared_inputs.pt')
            parent = load_parent(m.w.c.CPU_REFERENCE / 'declared_inputs.pt')
            cpu_tree(self, declared)
            cpu_tree(self, parent)
            self.assertEqual(tuple(declared['batch_indices'].shape), (2400, 100))
            for name in ('training_ids', 'validation_ids', 'generation_noise'):
                self.assertTrue(torch.equal(declared[name], parent[name]), name)
            self.assertTrue(torch.equal(declared['batch_indices'], parent['batch_indices'][:2400]))
            self.assertEqual(len(declared['validation_t']), 565)
            for variant, cache in caches.items():
                report = cache['report']
                freeze = json.loads((m.OUTPUT / variant / 'freeze.json').read_text())
                self.assertEqual(report['config'], m.CONFIG)
                self.assertEqual((report['updates'], report['batch_size']), (2400, 100))
                self.assertFalse(report['official_test_loaded'])
                self.assertEqual([row['step'] for row in report['history']], list(STEPS))
                self.assertEqual(freeze['pilot_sha256'], m._sha(m.OUTPUT / variant / 'pilot.pt'))
                self.assertEqual(freeze['metrics_sha256'], m._sha(m.OUTPUT / variant / 'metrics.json'))
                self.assertEqual(json.loads((m.OUTPUT / variant / 'metrics.json').read_text()), report)
                m.w.c.verify_hashes(report['protected_assets_unchanged'])
                for name, digest in report['input_sha256'].items():
                    self.assertTrue(torch.equal(cache[name], declared[name]), name)
                    self.assertEqual(m.d._tensor_sha256(cache[name]), digest)
                cpu_tree(self, cache)
                for index, step in enumerate(STEPS):
                    checkpoint = load(m.OUTPUT / variant / f'checkpoint_{step:04d}.pt')
                    cpu_tree(self, checkpoint)
                    self.assertEqual(checkpoint['step'], step)
                    self.assertEqual(checkpoint['metric'], report['history'][index])
                    for kind in ('raw', 'ema'):
                        entry = cache[kind + '_checkpoints'][index]
                        self.assertEqual(entry['step'], step)
                        self.assertEqual(m.d._state_sha256(checkpoint[kind + '_state']), entry['state_sha256'])
                        self.assertEqual(m.d._state_sha256(entry['state']), entry['state_sha256'])
                        self.assertEqual(set(checkpoint['metric'][kind]), set(m.CONFIG['validation_tasks']))
                    self.assertEqual(checkpoint['training_rng_state'].dtype, torch.uint8)
                    optimizer = checkpoint['optimizer']
                    self.assertEqual(len(optimizer['param_groups']), 1)
                    group = optimizer['param_groups'][0]
                    self.assertEqual(tuple(group['betas']), (.9, .999))
                    self.assertEqual((group['eps'], group['weight_decay']), (1e-8, 0.))
                    self.assertEqual(len(optimizer['state']), len(group['params']) if step else 0)
                    for state in optimizer['state'].values():
                        self.assertEqual(int(state['step']), step)
                        self.assertEqual(state['exp_avg'].shape, state['exp_avg_sq'].shape)
            for step in STEPS:
                left, right = (load(m.OUTPUT / variant / f'checkpoint_{step:04d}.pt') for variant in m.VARIANTS)
                self.assertTrue(torch.equal(left['training_rng_state'], right['training_rng_state']))
                if step == 0:
                    private = torch.Generator(device='cpu').manual_seed(43)
                    self.assertTrue(torch.equal(left['training_rng_state'], private.get_state()))
                    for kind in ('raw_state', 'ema_state'):
                        self.assertEqual(m.d._state_sha256(left[kind]), m.d._state_sha256(right[kind]))
                else:
                    self.assertEqual(left['optimizer']['param_groups'], right['optimizer']['param_groups'])
                    for name in ('noise_sha256', 't_sha256'):
                        self.assertEqual(left['metric'][name], right['metric'][name])

    def test_four_full_banks_and_every_png_cell(self):
        with readonly(self):
            for variant in m.VARIANTS:
                cache = load(m.OUTPUT / variant / 'pilot.pt')
                noise = cache['generation_noise']
                self.assertEqual(tuple(noise.shape), (100, 1, 28, 28))
                for kind in ('raw', 'ema'):
                    model = comparison.load_generator(variant, kind)
                    self.assertFalse(model.training)
                    self.assertTrue(all(p.device.type == 'cpu' and not p.requires_grad for p in model.parameters()))
                    state = m.d._state_sha256(model.state_dict())
                    result = m.generate(model, noise)
                    self.assertEqual((result['steps'], result['nfe']), (64, 128))
                    self.assertTrue(torch.equal(result['terminal'], cache[kind + '_terminal']))
                    self.assertTrue(torch.equal(result['samples'], cache[kind + '_samples']))
                    self.assertTrue(torch.equal(result['samples'], (result['terminal'].clamp(-1, 1) + 1) / 2))
                    self.assertEqual(state, m.d._state_sha256(model.state_dict()))
                    with Image.open(m.OUTPUT / variant / f'final_{kind}_all100.png') as page:
                        self.assertEqual((page.size, page.mode), ((1120, 1424), 'RGB'))
                        for index, sample in enumerate(result['samples']):
                            pixels = (sample[0] * 255).round().clamp(0, 255).to(torch.uint8)
                            expected = Image.frombytes('L', (28, 28), pixels.numpy().tobytes()).resize(
                                (112, 112), Image.Resampling.NEAREST).convert('RGB')
                            x, y = index % 10 * 112, index // 10 * 138 + 64
                            self.assertEqual(page.crop((x, y, x + 112, y + 112)).tobytes(), expected.tobytes(), index)


if __name__ == '__main__':
    unittest.main()
