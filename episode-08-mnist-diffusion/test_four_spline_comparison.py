"""Synthetic CPU fixtures for the known-only spline comparison producer.

No actual bank is loaded or generated. CUDA release/snapshot contexts are
mocked in successful fixture runs; CUDA calls and fresh draws are forbidden.
All writes stay inside TemporaryDirectory instances.
"""
from contextlib import ExitStack, nullcontext
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn

import four_spline_comparison as c
from test_four_spline_experiment import check_cpu_tree, forbid_gpu, gray, load_cpu, private


class FixtureFlow(nn.Module):
    def __init__(self, bias):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(bias), requires_grad=False)
        self.eval()

    def forward(self, centered):
        return centered - self.bias, torch.zeros(len(centered), dtype=torch.float64)


def generated(model, noise):
    terminal = noise + model.bias + .5
    return {'terminal': terminal, 'samples': terminal.clamp(0, 1),
            'inverse_logdet': torch.zeros(len(noise), dtype=torch.float64),
            'metadata': {'inverse_coupling_steps': 8, 'terminal_space': 'unclipped_pixel'}}


def baseline_images(model, noise):
    return ((noise + model.bias + 1) / 2).clamp(0, 1)


class ComparisonCPUFixtures(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(forbid_gpu())
        self.stack.enter_context(c.experiment.runtime.cpu_runtime())
        self.global_rng = torch.get_rng_state().clone()
        self.temp = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.fixture_count = 0
        for name in ('rand', 'randn', 'randperm', 'normal', 'manual_seed'):
            self.stack.enter_context(patch.object(torch, name, side_effect=AssertionError('No fresh draws or seeds')))
        self.stack.enter_context(patch.object(c.experiment, 'run', side_effect=AssertionError('No actual training')))
        self.stack.enter_context(patch.object(c.experiment, 'train_update', side_effect=AssertionError('No training')))
        self.stack.enter_context(patch.object(c.experiment, 'new_optimizer', side_effect=AssertionError('No optimizer')))
        self.stack.enter_context(patch.object(torch.optim, 'Adam', side_effect=AssertionError('No optimizer')))

    def tearDown(self):
        self.assertTrue(torch.equal(self.global_rng, torch.get_rng_state()), 'Global RNG changed')

    def fixture(self):
        self.fixture_count += 1
        root = self.temp / str(self.fixture_count)
        root.mkdir()
        output = root / 'known_comparison'
        parent_output = root / 'spline_parent'
        parent_output.mkdir()
        for name in c.experiment.SOURCE_NAMES:
            (root / name).write_text('synthetic source fixture: ' + name, encoding='utf-8')
        plan = root / 'plan.json'
        plan.write_text('{}', encoding='utf-8')
        for name in ('pilot.pt', 'freeze.json', 'metrics.json', 'declared_inputs.pt',
                     'final_raw_all100.png', 'final_ema_all100.png'):
            (parent_output / name).write_bytes(b'fixture immutable parent ' + name.encode())
        protected = root / 'historical-sentinel'
        protected.write_bytes(b'fixture historical bytes')
        models = {'raw': FixtureFlow(-.125), 'ema': FixtureFlow(.125)}
        baseline = FixtureFlow(.25)
        noise = torch.linspace(-2, 2, 200 * 784).reshape(200, 1, 28, 28)
        reference = {'report': {'audit_seed': 730043,
                                 'baseline_state_sha256': c.experiment.d._state_sha256(baseline.state_dict())},
                     'generation_noise': noise, 'banks': {'baseline_gray': baseline_images(baseline, noise)}}
        known = root / 'known.pt'
        torch.save(reference, known)
        training = gray(5277)
        ready = {'protected': {str(protected): c.experiment.sha(protected)},
                 'inputs': {'training_ids': torch.arange(5277)}}
        return {'root': root, 'output': output, 'parent_output': parent_output, 'plan': plan,
                'models': models, 'baseline': baseline, 'noise': noise, 'reference': reference,
                'known': known, 'training': training, 'ready': ready, 'events': []}

    def install(self, f, *, sampler=generated, baseline_sampler=baseline_images,
                fragmentation=None, mutate_rng=False):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(c, 'ROOT', f['root']))
        stack.enter_context(patch.object(c, 'OUTPUT', f['output']))
        stack.enter_context(patch.object(c, 'KNOWN_CACHE', f['known']))
        stack.enter_context(patch.object(c, 'KNOWN_SHA', c.experiment.sha(f['known'])))
        stack.enter_context(patch.object(c.experiment, 'OUTPUT', f['parent_output']))
        stack.enter_context(patch.object(c.experiment, 'PLAN', f['plan']))
        f['release'] = stack.enter_context(patch.object(c.experiment.runtime, '_require_cuda_release'))
        # Exercise only CPU logic; the production CUDA contexts are replaced,
        # and forbid_gpu raises if any CUDA query leaks through these fixtures.
        stack.enter_context(patch.object(c.experiment.runtime, 'isolated_rng', side_effect=lambda: nullcontext()))
        f['rng_snapshot'] = stack.enter_context(patch.object(c.experiment.runtime, 'rng_snapshot',
            side_effect=lambda **kwargs: {'cpu': torch.get_rng_state().clone(), 'cuda': []}))
        f['prepare'] = stack.enter_context(patch.object(c.experiment.parent, 'prepare', return_value=f['ready']))
        f['load_model'] = stack.enter_context(patch.object(c.experiment, 'load_generator',
                                                          side_effect=lambda kind: f['models'][kind]))
        f['load_baseline'] = stack.enter_context(patch.object(c.baseline_loader, 'load_generator', return_value=f['baseline']))

        def retain_assert():
            path = f['output'] / 'samples_before_diagnostics.pt'
            self.assertTrue(path.is_file(), 'Every bank must be retained before diagnostics')
            retained = load_cpu(path)
            self.assertEqual(set(retained['banks']), {'raw', 'ema', 'baseline'})
            self.assertEqual(set(retained['generated']), {'raw', 'ema'})
            for key in ('raw', 'ema', 'baseline'):
                self.assertEqual(tuple(retained['banks'][key].shape), (200, 1, 28, 28))
            self.assertFalse((f['output'] / 'complete.json').exists())
            return retained
        f['retained'] = retain_assert

        real_write_pt = c.experiment.write_pt
        def write_pt(path, value):
            real_write_pt(path, value)
            f['events'].append('saved:' + Path(path).name)
        f['write_pt'] = stack.enter_context(patch.object(c.experiment, 'write_pt', side_effect=write_pt))
        def generate(model, noise):
            kind = next(key for key, value in f['models'].items() if value is model)
            f['events'].append('generated:' + kind)
            self.assertTrue(torch.equal(noise, f['noise']))
            self.assertTrue((f['output'] / 'selection_before_generation.json').is_file())
            self.assertTrue((f['output'] / 'noise_before_generation.pt').is_file())
            self.assertFalse((f['output'] / 'complete.json').exists())
            return sampler(model, noise)
        f['generate'] = stack.enter_context(patch.object(c.spline, 'generate', side_effect=generate))
        def baseline_generate(model, noise):
            self.assertIs(model, f['baseline'])
            f['events'].append('generated:baseline')
            return baseline_sampler(model, noise)
        f['baseline_generate'] = stack.enter_context(patch.object(c.experiment.parent.p, 'generate', side_effect=baseline_generate))
        real_validate = c.validate_result
        def validate(result, count):
            retain_assert()
            f['events'].append('validated')
            return real_validate(result, count)
        f['validate'] = stack.enter_context(patch.object(c, 'validate_result', side_effect=validate))
        def load_training(root, split):
            self.assertEqual(split, 'train')
            retain_assert()
            f['events'].append('read:training')
            return f['training'], torch.full((5277,), 4, dtype=torch.long)
        f['load_training'] = stack.enter_context(patch.object(c.experiment.d, 'load_mnist', side_effect=load_training))
        def fragments(images):
            retain_assert()
            f['events'].append('diagnostic:fragmentation')
            if mutate_rng:
                torch.set_rng_state(private(99).get_state())
            if fragmentation is not None:
                return fragmentation(images)
            return {'0.5': {'flagged_count': 0}}
        f['fragments'] = stack.enter_context(patch.object(c.measures, 'fragmentation', side_effect=fragments))
        def nearest(images, training):
            retain_assert()
            return {'unique_8bit_images': len(images)}
        stack.enter_context(patch.object(c.experiment.parent.p, 'nearest_training', side_effect=nearest))
        def copying(images, training):
            retain_assert()
            self.assertTrue(bool(((images == 0) | (images == 1)).all()))
            self.assertTrue(bool(((training == 0) | (training == 1)).all()))
            return {'synthetic_fixture': True}
        stack.enter_context(patch.object(c.copying, 'binary_copying', side_effect=copying))
        real_page = c.io.save_page
        def page(images, path, *args):
            retain_assert()
            result = real_page(images, path, *args)
            f['events'].append('page:' + Path(path).name)
            return result
        f['pages'] = stack.enter_context(patch.object(c.io, 'save_page', side_effect=page))
        return stack

    def test_authorization_nooverwrite_and_release_guards_before_reads_or_gpu(self):
        output = self.temp / 'guarded'
        with patch.object(c, 'OUTPUT', output), \
             patch.object(c.experiment.parent, 'prepare', side_effect=AssertionError('No input read')) as prepare, \
             patch.object(c.experiment, 'load_generator', side_effect=AssertionError('No model read')), \
             patch.object(c.experiment.runtime, 'rng_snapshot', side_effect=AssertionError('No snapshot')):
            with patch.object(c.experiment.runtime, '_require_cuda_release') as release:
                with self.assertRaises(PermissionError):
                    c.run()
                release.assert_not_called()
                self.assertFalse(output.exists())
                output.mkdir()
                sentinel = output / 'sentinel'
                sentinel.write_bytes(b'preserve exposed output')
                with self.assertRaises(FileExistsError):
                    c.run(authorized=True, gpu_released=True)
                release.assert_not_called()
                self.assertEqual(sentinel.read_bytes(), b'preserve exposed output')
            with patch.object(c, 'OUTPUT', self.temp / 'not-created'), self.assertRaises(RuntimeError):
                c.run(authorized=True, gpu_released=False)
            prepare.assert_not_called()

    def test_validate_raw_pixel_clamp_metadata8_and_no_input_mutation(self):
        model = FixtureFlow(.125)
        noise = torch.linspace(-2, 2, 3 * 784).reshape(3, 1, 28, 28)
        result = generated(model, noise)
        original = {key: result[key].clone() for key in ('samples', 'terminal')}
        c.validate_result(result, 3)
        self.assertLess(result['terminal'].min().item(), 0)
        self.assertGreater(result['terminal'].max().item(), 1)
        self.assertTrue(torch.equal(result['samples'], result['terminal'].clamp(0, 1)))
        for key, value in original.items():
            self.assertTrue(torch.equal(value, result[key]))
        invalid = []
        changed = copy.deepcopy(result)
        changed['metadata']['inverse_coupling_steps'] = 7
        invalid.append(changed)
        for key in ('samples', 'terminal'):
            for tensor in (result[key].double(), result[key][:2], result[key].clone().requires_grad_(True),
                           torch.full_like(result[key], float('nan')), torch.full_like(result[key], float('inf'))):
                changed = copy.deepcopy(result)
                changed[key] = tensor
                invalid.append(changed)
        changed = copy.deepcopy(result)
        changed['samples'] = (changed['terminal'].clamp(-1, 1) + 1) / 2
        invalid.append(changed)
        for index, bad in enumerate(invalid):
            with self.subTest(invalid=index), self.assertRaises(ValueError):
                c.validate_result(bad, 3)

    def test_all_banks_retained_before_diagnostics_and_complete_after_11_artifacts(self):
        f = self.fixture()
        self.install(f)
        original_noise = f['noise'].clone()
        states = {kind: c.experiment.d._state_sha256(model.state_dict()) for kind, model in f['models'].items()}
        baseline_state = c.experiment.d._state_sha256(f['baseline'].state_dict())
        watched = {str(path): c.experiment.sha(path) for path in f['parent_output'].iterdir()}
        report = c.run(authorized=True, gpu_released=True)
        f['release'].assert_called_once_with(True)
        self.assertEqual(f['load_model'].call_args_list[0].args, ('raw',))
        self.assertEqual(f['load_model'].call_args_list[1].args, ('ema',))
        f['load_baseline'].assert_called_once_with('residual', 'raw')
        self.assertEqual(f['generate'].call_count, 2)
        f['baseline_generate'].assert_called_once()
        self.assertEqual(f['pages'].call_count, 6)
        self.assertEqual(f['events'][:5], ['saved:noise_before_generation.pt', 'generated:raw',
                                         'generated:ema', 'generated:baseline', 'saved:samples_before_diagnostics.pt'])
        self.assertLess(f['events'].index('saved:samples_before_diagnostics.pt'), f['events'].index('validated'))
        self.assertLess(f['events'].index('validated'), f['events'].index('diagnostic:fragmentation'))
        payload = load_cpu(f['output'] / 'samples_before_diagnostics.pt')
        complete = json.loads((f['output'] / 'complete.json').read_text(encoding='utf-8'))
        decision = json.loads((f['output'] / 'selection_before_generation.json').read_text(encoding='utf-8'))
        comparison = load_cpu(f['output'] / 'comparison.pt')
        check_cpu_tree(self, payload)
        check_cpu_tree(self, comparison)
        self.assertEqual(complete['completed'], True)
        self.assertEqual((complete['seed'], complete['count']), (730043, 200))
        self.assertEqual(len(complete['files_sha256']), 11)
        self.assertEqual(len(list(f['output'].iterdir())), 12)
        self.assertEqual(report, comparison['report'])
        self.assertEqual(report, json.loads((f['output'] / 'metrics.json').read_text(encoding='utf-8')))
        self.assertEqual(payload['decision'], decision)
        self.assertEqual((decision['seed'], decision['count']), (730043, 200))
        self.assertTrue(decision['known_development_not_fresh'])
        self.assertFalse(decision['fresh730044_drawn'])
        self.assertFalse(decision['official_test_used'])
        self.assertFalse(decision['training_or_retuning'])
        self.assertIsNone(decision['selected_state'])
        self.assertEqual(decision['sampling_device'], 'cpu')
        self.assertIs(type(decision['sampling_torch']), str)
        self.assertEqual(decision['states'], states)
        self.assertEqual(decision['baseline_state_sha256'], baseline_state)
        self.assertTrue(torch.equal(payload['generation_noise'], original_noise))
        self.assertTrue(torch.equal(load_cpu(f['output'] / 'noise_before_generation.pt'), original_noise))
        self.assertTrue(torch.equal(payload['banks']['baseline'], f['reference']['banks']['baseline_gray']))
        for kind in ('raw', 'ema'):
            self.assertTrue(torch.equal(payload['banks'][kind], generated(f['models'][kind], f['noise'])['samples']))
            self.assertEqual(c.experiment.d._state_sha256(f['models'][kind].state_dict()), states[kind])
        self.assertEqual(c.experiment.d._state_sha256(f['baseline'].state_dict()), baseline_state)
        self.assertTrue(torch.equal(f['noise'], original_noise))
        c.experiment.runtime.verify_hashes(watched)
        c.experiment.runtime.verify_hashes(complete['files_sha256'])
        self.assertEqual(f['rng_snapshot'].call_count, 2)
        for kind in ('raw', 'ema', 'baseline'):
            for index in (1, 2):
                with Image.open(f['output'] / f'{kind}_page{index}.png') as image:
                    self.assertEqual(image.size, (1120, 1424))
        before = {str(path): c.experiment.sha(path) for path in f['output'].iterdir()}
        with self.assertRaises(FileExistsError):
            c.run(authorized=True, gpu_released=True)
        c.experiment.runtime.verify_hashes(before)
        self.assertEqual(f['generate'].call_count, 2)

    def test_invalid_model_output_still_retains_all_three_banks_without_completion(self):
        f = self.fixture()
        def invalid(model, noise):
            result = generated(model, noise)
            result['metadata']['inverse_coupling_steps'] = 7
            return result
        self.install(f, sampler=invalid)
        with self.assertRaises(ValueError):
            c.run(authorized=True, gpu_released=True)
        self.assertEqual(f['generate'].call_count, 2)
        f['baseline_generate'].assert_called_once()
        f['retained']()
        f['fragments'].assert_not_called()
        self.assertEqual({path.name for path in f['output'].iterdir()},
                         {'selection_before_generation.json', 'noise_before_generation.pt', 'samples_before_diagnostics.pt'})

    def test_baseline_mismatch_retains_every_output_and_blocks_diagnostics(self):
        f = self.fixture()
        f['reference']['banks']['baseline_gray'] = f['reference']['banks']['baseline_gray'] + .01
        torch.save(f['reference'], f['known'])
        self.install(f)
        with self.assertRaisesRegex(AssertionError, 'Frozen B replay differs'):
            c.run(authorized=True, gpu_released=True)
        f['retained']()
        f['load_training'].assert_not_called()
        f['fragments'].assert_not_called()
        self.assertFalse((f['output'] / 'comparison.pt').exists())

    def test_wrong_known_seed_or_baseline_state_rejected_before_output(self):
        for key, wrong in (('audit_seed', 730044), ('baseline_state_sha256', 'changed')):
            f = self.fixture()
            f['reference']['report'][key] = wrong
            torch.save(f['reference'], f['known'])
            with self.install(f), self.subTest(key=key), self.assertRaises(ValueError):
                c.run(authorized=True, gpu_released=True)
            self.assertFalse(f['output'].exists())
            f['generate'].assert_not_called()

    def test_diagnostic_failure_never_marks_incomplete_output_complete(self):
        f = self.fixture()
        def failure(images):
            raise RuntimeError('synthetic diagnostic failure')
        self.install(f, fragmentation=failure)
        with self.assertRaisesRegex(RuntimeError, 'synthetic diagnostic failure'):
            c.run(authorized=True, gpu_released=True)
        f['retained']()
        self.assertFalse((f['output'] / 'metrics.json').exists())
        f['pages'].assert_not_called()

    def test_model_state_mutation_after_generation_blocks_completion(self):
        f = self.fixture()
        def mutate(model, noise):
            result = generated(model, noise)
            with torch.no_grad():
                model.bias.add_(1)
            return result
        self.install(f, sampler=mutate)
        with self.assertRaisesRegex(AssertionError, 'Generation changed model state'):
            c.run(authorized=True, gpu_released=True)
        f['retained']()
        self.assertFalse((f['output'] / 'comparison.pt').exists())

    def test_baseline_state_mutation_blocks_completion(self):
        f = self.fixture()
        def mutate(model, noise):
            result = baseline_images(model, noise)
            with torch.no_grad():
                model.bias.add_(1)
            return result
        self.install(f, baseline_sampler=mutate)
        with self.assertRaisesRegex(AssertionError, 'Generation changed B'):
            c.run(authorized=True, gpu_released=True)
        f['retained']()

    def test_rng_mutation_keeps_all_outputs_but_blocks_completion(self):
        f = self.fixture()
        self.install(f, mutate_rng=True)
        try:
            with self.assertRaisesRegex(AssertionError, 'Comparison changed caller RNG'):
                c.run(authorized=True, gpu_released=True)
            f['retained']()
            self.assertTrue((f['output'] / 'comparison.pt').is_file())
            self.assertEqual(f['pages'].call_count, 6)
        finally:
            torch.set_rng_state(self.global_rng)


if __name__ == '__main__':
    unittest.main()
