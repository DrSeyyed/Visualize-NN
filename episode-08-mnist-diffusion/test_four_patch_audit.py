"""Mock preflight never draws the real audit bank. Recorded tests reuse saved noise.

Run AuditPreflightTests before main launches the audit. The later recorded class
requires the explicit CUDA interpreter/CUBLAS configuration, but CPU inference.
"""
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
import builtins
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from PIL import Image

import four_patch_audit as a

EXPECTED_RAW_SHA = 'b093075fdb2f2bd6e54fdba91afc9df95619e15ac98a231fb7e95d0f0f40a739'
EXPECTED_AUDIT_SOURCE_SHA = 'fcf053accc3f05f9da617e7d2b30bfed750448be548d8644410368ab4a9e00c7'


class FakeModel(nn.Module):
    def __init__(self, marker):
        super().__init__()
        self.register_buffer('marker', torch.tensor(marker))


class AuditPreflightTests(unittest.TestCase):
    @contextmanager
    def mocked_audit(self, output, *, state_sha=EXPECTED_RAW_SHA, mismatches=0,
                     generation_error=False, replay_error=False):
        selected, baseline = FakeModel(1).eval(), FakeModel(2).eval()
        noise = torch.zeros(200, 1, 28, 28)  # Synthetic sentinel, never a seeded bank.
        codes = torch.arange(200 * 196).reshape(200, 196).remainder(16).long()
        generated = {'codes': codes, 'code_grids': codes.reshape(200, 14, 14),
                     'samples': a.candidate.codes_to_images(codes),
                     'uniforms': torch.full((200, 196), .5, dtype=torch.float64),
                     'cached_logits': torch.zeros(200, 196, 16)}
        paired = generated['samples'] * .75
        events = []

        def fake_draw(seed):
            self.assertEqual(seed, 730043)
            decision = json.loads((output / 'selection_before_audit.json').read_text())
            self.assertEqual(decision['selected_state_sha256'], EXPECTED_RAW_SHA)
            self.assertEqual((decision['state_kind'], decision['updates'], decision['count']), ('raw', 2400, 200))
            self.assertFalse(decision['training_or_retuning_permitted'])
            self.assertFalse(decision['official_test_examples_used'])
            self.assertEqual(events, [])
            events.append('draw')
            return noise

        def fake_generate(model, passed):
            self.assertIs(model, selected)
            self.assertIs(passed, noise)
            self.assertEqual(events, ['draw'])
            stored = torch.load(output / 'noise_before_generation.pt', map_location='cpu', weights_only=True)
            self.assertTrue(torch.equal(stored, noise))
            events.append('generate')
            if generation_error:
                raise RuntimeError('Mock generation failure')
            return generated

        def fake_replay(model, passed):
            self.assertIs(model, selected)
            self.assertIs(passed, generated)
            retained = torch.load(output / 'samples_before_verification.pt', map_location='cpu', weights_only=True)
            self.assertTrue(torch.equal(retained['generation_noise'], noise))
            for name, value in generated.items():
                self.assertTrue(torch.equal(retained['generated'][name], value), name)
            self.assertEqual(events, ['draw', 'generate'])
            events.append('replay')
            if replay_error:
                raise RuntimeError('Mock replay exception')
            return {'differing_decisions': mismatches, 'decisions': 39200, 'max_abs_cached_full_logits': 0.}

        def fake_page(images, path, title, first, seed):
            self.assertEqual(images.shape, (100, 1, 28, 28))
            self.assertIn(first, (1, 101))
            self.assertEqual(seed, 730043)
            self.assertTrue((output / 'audit.pt').is_file())
            self.assertTrue((output / 'metrics.json').is_file())
            with path.open('xb') as stream:
                stream.write(b'mock page; real pixels checked only after main audit')

        ready = {'protected': {}, 'inputs': {'training_binary': torch.zeros(3, 1, 28, 28),
                                             'validation_binary': torch.zeros(2, 1, 28, 28)}}
        with ExitStack() as stack:
            stack.enter_context(patch.object(a, 'OUTPUT', output))
            stack.enter_context(patch.object(a.candidate, '_require_cuda_release'))
            stack.enter_context(patch.object(a.candidate, 'prepare', return_value=ready))
            stack.enter_context(patch.object(a.candidate, 'verify_hashes'))
            stack.enter_context(patch.object(a.p, 'file_sha256', return_value='mock-protected-hash'))
            stack.enter_context(patch.object(a.candidate, 'rng_snapshot', return_value={'cpu': torch.zeros(1, dtype=torch.uint8), 'cuda': []}))
            stack.enter_context(patch.object(a.candidate, 'cpu_runtime', side_effect=nullcontext))
            stack.enter_context(patch.object(a.candidate, 'isolated_rng', side_effect=nullcontext))
            load = stack.enter_context(patch.object(a.candidate, 'load_generator', return_value=selected))
            baseline_load = stack.enter_context(patch.object(a.q, 'load_generator', return_value=baseline))
            stack.enter_context(patch.object(a.d, '_state_sha256', side_effect=lambda state:
                                           state_sha if state['marker'].item() == 1 else 'mock-baseline-state'))
            draw = stack.enter_context(patch.object(a.q, 'audit_noise', side_effect=fake_draw))
            stack.enter_context(patch.object(a.candidate, 'generate', side_effect=fake_generate))
            stack.enter_context(patch.object(a.p, 'generate', return_value=paired))
            replay = stack.enter_context(patch.object(a.candidate, 'verify_full_replay', side_effect=fake_replay))
            stack.enter_context(patch.object(a.measures, 'fragmentation', return_value={'mock': True}))
            stack.enter_context(patch.object(a.binary_checks, 'binary_copying', return_value={'mock': True}))
            stack.enter_context(patch.object(a.q, 'save_page', side_effect=fake_page))
            stack.enter_context(patch.object(torch, 'randn', side_effect=AssertionError('No real noise draw')))
            stack.enter_context(patch.object(torch, 'manual_seed', side_effect=AssertionError('No real seed')))
            stack.enter_context(patch.object(torch.optim, 'AdamW', side_effect=AssertionError('No optimizer')))
            stack.enter_context(redirect_stdout(io.StringIO()))
            yield {'noise': noise, 'generated': generated, 'draw': draw, 'load': load,
                   'baseline_load': baseline_load, 'replay': replay, 'events': events}

    def test_authorization_and_existing_output_precede_load_draw_or_runtime(self):
        with tempfile.TemporaryDirectory(prefix='patch-audit-guards-') as temporary:
            with patch.object(a, 'OUTPUT', Path(temporary)), \
                 patch.object(a.candidate, '_require_cuda_release', side_effect=AssertionError('No runtime')), \
                 patch.object(a.candidate, 'prepare', side_effect=AssertionError('No load')), \
                 patch.object(a.q, 'audit_noise', side_effect=AssertionError('No actual draw')):
                with self.assertRaises(RuntimeError):
                    a.run()
                with self.assertRaises(FileExistsError):
                    a.run(authorized=True)

    def test_draw_requires_matching_durable_seed_raw_state_and_selection(self):
        self.assertEqual(a.STATE_KIND, 'raw')
        self.assertEqual(a.STATE_SHA, EXPECTED_RAW_SHA)
        self.assertEqual((a.AUDIT_SEED, a.COUNT), (730043, 200))
        decision = {'audit_seed': 730043, 'state_kind': 'raw', 'selected_state_sha256': EXPECTED_RAW_SHA}
        with tempfile.TemporaryDirectory(prefix='patch-audit-selection-') as temporary:
            output = Path(temporary)
            record = output / 'selection_before_audit.json'
            with patch.object(a.q, 'audit_noise', return_value=torch.zeros(1)) as draw:
                with self.assertRaises(FileNotFoundError):
                    a.draw_after_selection(output, decision)
                record.write_text(json.dumps({**decision, 'extra': 'mismatch'}))
                with self.assertRaises(ValueError):
                    a.draw_after_selection(output, decision)
                for changes in ({'audit_seed': 730042}, {'state_kind': 'ema'}, {'selected_state_sha256': 'wrong'}):
                    invalid = {**decision, **changes}
                    record.write_text(json.dumps(invalid))
                    with self.assertRaises(ValueError):
                        a.draw_after_selection(output, invalid)
                draw.assert_not_called()
                record.write_text(json.dumps(decision))
                a.draw_after_selection(output, decision)
                draw.assert_called_once_with(730043)  # Mock only.

    def test_success_persists_selection_then_noise_then_complete_samples(self):
        with tempfile.TemporaryDirectory(prefix='patch-audit-order-') as temporary:
            output = Path(temporary) / 'audit'
            rng = torch.get_rng_state().clone()
            with self.mocked_audit(output) as mocked:
                report = a.run(authorized=True)
                mocked['load'].assert_called_once_with('raw')
                mocked['baseline_load'].assert_called_once_with('residual', 'raw')
                mocked['draw'].assert_called_once_with(730043)
                self.assertEqual(mocked['events'], ['draw', 'generate', 'replay'])
                self.assertEqual(report['full_teacher_replay']['differing_decisions'], 0)
                self.assertEqual(len(list(output.glob('*_page*.png'))), 6)
                with self.assertRaises(FileExistsError):
                    a.run(authorized=True)
                mocked['draw'].assert_called_once()
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_wrong_final_state_rejected_before_selection_or_draw(self):
        with tempfile.TemporaryDirectory(prefix='patch-audit-state-') as temporary:
            output = Path(temporary) / 'audit'
            with self.mocked_audit(output, state_sha='wrong') as mocked:
                with self.assertRaisesRegex(ValueError, 'weights changed'):
                    a.run(authorized=True)
                mocked['draw'].assert_not_called()
                self.assertFalse(output.exists())

    def test_generation_failure_retains_first_bank_and_prevents_redraw(self):
        with tempfile.TemporaryDirectory(prefix='patch-audit-generation-') as temporary:
            output = Path(temporary) / 'audit'
            with self.mocked_audit(output, generation_error=True) as mocked:
                with self.assertRaisesRegex(RuntimeError, 'Mock generation failure'):
                    a.run(authorized=True)
                self.assertTrue((output / 'selection_before_audit.json').is_file())
                stored = torch.load(output / 'noise_before_generation.pt', map_location='cpu', weights_only=True)
                self.assertTrue(torch.equal(stored, mocked['noise']))
                with self.assertRaises(FileExistsError):
                    a.run(authorized=True)
                mocked['draw'].assert_called_once()

    def test_failed_replay_retains_all_outputs_report_cache_and_six_pages(self):
        with tempfile.TemporaryDirectory(prefix='patch-audit-replay-') as temporary:
            output = Path(temporary) / 'audit'
            with self.mocked_audit(output, mismatches=1) as mocked:
                with self.assertRaisesRegex(AssertionError, 'every output/diagnostic retained'):
                    a.run(authorized=True)
                cache = torch.load(output / 'audit.pt', map_location='cpu', weights_only=True)
                report = json.loads((output / 'metrics.json').read_text())
                self.assertEqual(report['full_teacher_replay']['differing_decisions'], 1)
                self.assertEqual(cache['report'], report)
                for name, value in mocked['generated'].items():
                    self.assertTrue(torch.equal(cache['generated'][name], value), name)
                self.assertEqual(len(list(output.glob('*_page*.png'))), 6)
                with self.assertRaises(FileExistsError):
                    a.run(authorized=True)
                mocked['draw'].assert_called_once()

    def test_replay_exception_still_retains_noise_and_all_sample_tensors(self):
        with tempfile.TemporaryDirectory(prefix='patch-audit-replay-exception-') as temporary:
            output = Path(temporary) / 'audit'
            with self.mocked_audit(output, replay_error=True) as mocked:
                with self.assertRaisesRegex(RuntimeError, 'Mock replay exception'):
                    a.run(authorized=True)
                self.assertTrue((output / 'noise_before_generation.pt').is_file())
                cache = torch.load(output / 'samples_before_verification.pt', map_location='cpu', weights_only=True)
                for name, value in mocked['generated'].items():
                    self.assertTrue(torch.equal(cache['generated'][name], value), name)


@unittest.skipUnless(a.OUTPUT.exists(), 'Main has not launched the frozen fresh200 audit')
class RecordedPatchAuditTests(unittest.TestCase):
    """Only after main's audit: saved inputs only, CPU inference, no redraw/run."""

    @contextmanager
    def readonly_recording(self):
        c = a.candidate
        c._require_cuda_release(True)  # Before CUDA RNG queries; explicit provider required.
        cache = torch.load(a.OUTPUT / 'audit.pt', map_location='cpu', weights_only=True)
        watched = {**cache['report']['protected_inputs_sha256'],
                   **{str(path): a.p.file_sha256(path) for path in a.OUTPUT.rglob('*') if path.is_file()},
                   str(Path(__file__)): a.p.file_sha256(Path(__file__))}
        names = {str(path) for path in a.OUTPUT.rglob('*') if path.is_file()}
        before = c.rng_snapshot(cuda=True)
        previous_bytecode = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        original_open, original_path_open = builtins.open, Path.open

        def read_open(file, mode='r', *arguments, **keywords):
            if any(flag in mode for flag in 'wax+'):
                raise AssertionError('Recorded audit replay is read-only')
            return original_open(file, mode, *arguments, **keywords)

        def read_path_open(path, mode='r', *arguments, **keywords):
            if any(flag in mode for flag in 'wax+'):
                raise AssertionError('Recorded audit replay is read-only')
            return original_path_open(path, mode, *arguments, **keywords)

        try:
            with c.cpu_runtime(), c.isolated_rng(), ExitStack() as stack:
                stack.enter_context(patch.object(a, 'run', side_effect=AssertionError('Never rerun audit')))
                stack.enter_context(patch.object(a.q, 'audit_noise', side_effect=AssertionError('Never redraw exposed bank')))
                for name in ('new_optimizer', 'train_batch', 'train_update', 'run'):
                    stack.enter_context(patch.object(c, name, side_effect=AssertionError('No optimizer or training')))
                for name in ('Adam', 'AdamW'):
                    stack.enter_context(patch.object(torch.optim, name, side_effect=AssertionError('No optimizer')))
                stack.enter_context(patch.object(torch, 'save', side_effect=AssertionError('No writes')))
                stack.enter_context(patch.object(builtins, 'open', side_effect=read_open))
                stack.enter_context(patch.object(Path, 'open', new=read_path_open))
                for name in ('mkdir', 'write_text', 'write_bytes', 'unlink', 'rename', 'replace'):
                    stack.enter_context(patch.object(Path, name, side_effect=AssertionError('No filesystem mutation')))
                stack.enter_context(patch.object(Image.Image, 'save', side_effect=AssertionError('No PNG writes')))
                yield cache
        finally:
            sys.dont_write_bytecode = previous_bytecode
            self.assertTrue(a.rng_equal(before, c.rng_snapshot(cuda=True)))
            c.verify_hashes(watched)
            self.assertEqual(names, {str(path) for path in a.OUTPUT.rglob('*') if path.is_file()})

    @staticmethod
    def assert_cpu_tree(test, value):
        if isinstance(value, torch.Tensor):
            test.assertEqual(value.device.type, 'cpu')
        elif isinstance(value, dict):
            for item in value.values():
                RecordedPatchAuditTests.assert_cpu_tree(test, item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                RecordedPatchAuditTests.assert_cpu_tree(test, item)

    def test_selected_all200_exact_codes_uniforms_logits_images_and_full_teacher(self):
        c = a.candidate
        with self.readonly_recording() as cache:
            model = c.load_generator('raw')
            self.assertTrue(all(param.device.type == 'cpu' and not param.requires_grad for param in model.parameters()))
            self.assertTrue(all(not module.training for module in model.modules()))
            self.assertEqual(a.d._state_sha256(model.state_dict()), EXPECTED_RAW_SHA)
            noise = cache['generation_noise']
            self.assertEqual(noise.shape, (200, 1, 28, 28))
            inference_rng = c.rng_snapshot(cuda=True)
            actual = c.generate(model, noise)
            self.assertTrue(a.rng_equal(inference_rng, c.rng_snapshot(cuda=True)))
            self.assertEqual(set(actual), set(cache['generated']))
            for name, value in actual.items():
                self.assertTrue(torch.equal(value, cache['generated'][name]), name)
            self.assertEqual(actual['codes'].shape, (200, 196))
            self.assertEqual(actual['code_grids'].shape, (200, 14, 14))
            self.assertEqual(actual['cached_logits'].shape, (200, 196, 16))
            self.assertEqual(actual['uniforms'].dtype, torch.float64)
            self.assertTrue(bool(((actual['codes'] >= 0) & (actual['codes'] < 16)).all()))
            self.assertTrue(torch.equal(actual['codes'], actual['code_grids'].flatten(1)))
            self.assertTrue(torch.equal(actual['uniforms'], c.noise_to_uniforms(noise)))
            self.assertTrue(torch.equal(actual['samples'], c.codes_to_images(actual['codes'])))
            self.assertTrue(torch.equal(actual['samples'], cache['banks']['selected']))
            replay = c.verify_full_replay(model, actual)
            self.assertEqual(replay, cache['report']['full_teacher_replay'])
            self.assertEqual((replay['differing_decisions'], replay['decisions']), (0, 39200))
            self.assertEqual(a.d._state_sha256(model.state_dict()), EXPECTED_RAW_SHA)

    def test_baseline_all200_replay_saved_noise_and_exact_binary_threshold(self):
        with self.readonly_recording() as cache:
            baseline = a.q.load_generator('residual', 'raw')
            self.assertTrue(all(param.device.type == 'cpu' for param in baseline.parameters()))
            before_state = a.d._state_sha256(baseline.state_dict())
            self.assertEqual(before_state, cache['report']['baseline_state_sha256'])
            inference_rng = a.candidate.rng_snapshot(cuda=True)
            actual = a.p.generate(baseline, cache['generation_noise'])
            self.assertTrue(a.rng_equal(inference_rng, a.candidate.rng_snapshot(cuda=True)))
            self.assertTrue(torch.equal(actual, cache['banks']['baseline_gray']))
            self.assertTrue(torch.equal(actual.ge(.5).float(), cache['banks']['baseline_binary']))
            self.assertEqual(before_state, a.d._state_sha256(baseline.state_dict()))

    def test_six_png_pages_encode_every_pixel_of_all200_in_original_order(self):
        with self.readonly_recording() as cache:
            for name, bank in cache['banks'].items():
                self.assertEqual(bank.shape, (200, 1, 28, 28))
                for page_index, start in enumerate((0, 100), 1):
                    with Image.open(a.OUTPUT / f'{name}_page{page_index}.png') as page:
                        self.assertEqual(page.size, (1120, 1424))
                        self.assertEqual(page.mode, 'RGB')
                        for offset, sample in enumerate(bank[start:start + 100]):
                            x, y = offset % 10 * 112, offset // 10 * 138 + 64
                            pixels = (sample[0] * 255).round().clamp(0, 255).to(torch.uint8)
                            with Image.frombytes('L', (28, 28), pixels.numpy().tobytes()) as native:
                                expected = native.resize((112, 112), Image.Resampling.NEAREST).convert('RGB')
                                observed = page.crop((x, y, x + 112, y + 112))
                                try:
                                    self.assertEqual(observed.tobytes(), expected.tobytes(), (name, start + offset))
                                finally:
                                    observed.close()
                                    expected.close()

    def test_provenance_durable_noise_retained_samples_and_no_rng_or_hash_change(self):
        with self.readonly_recording() as cache:
            report = cache['report']
            self.assertEqual(json.loads((a.OUTPUT / 'metrics.json').read_text()), report)
            selection = json.loads((a.OUTPUT / 'selection_before_audit.json').read_text())
            self.assertEqual(selection, {key: report[key] for key in selection})
            self.assertEqual((report['state_kind'], report['updates'], report['count']), ('raw', 2400, 200))
            self.assertEqual(report['selected_state_sha256'], EXPECTED_RAW_SHA)
            self.assertEqual((report['audit_seed'], report['sampling_device']), (730043, 'cpu'))
            self.assertEqual(report['sampling_torch'], '2.11.0+cu128')
            self.assertFalse(report['training_or_retuning_permitted'])
            self.assertFalse(report['official_test_examples_used'])
            self.assertEqual(report['reason_selected_before_audit'], a.REASON)
            self.assertEqual(a.p.file_sha256(Path(a.__file__)), EXPECTED_AUDIT_SOURCE_SHA)
            self.assertEqual(a.p.file_sha256(a.candidate.OUTPUT / 'pilot.pt'), a.PILOT_SHA)
            self.assertEqual(report['input_sha256'], a.d._tensor_sha256(cache['generation_noise']))
            first_noise = torch.load(a.OUTPUT / 'noise_before_generation.pt', map_location='cpu', weights_only=True)
            self.assertTrue(torch.equal(first_noise, cache['generation_noise']))
            retained = torch.load(a.OUTPUT / 'samples_before_verification.pt', map_location='cpu', weights_only=True)
            self.assertEqual(retained['decision'], selection)
            self.assertTrue(torch.equal(retained['generation_noise'], cache['generation_noise']))
            for name, value in cache['generated'].items():
                self.assertTrue(torch.equal(retained['generated'][name], value), name)
            for name, bank in cache['banks'].items():
                self.assertTrue(torch.equal(retained['banks'][name], bank), name)
            self.assert_cpu_tree(self, cache)
            self.assertEqual((report['full_teacher_replay']['differing_decisions'],
                              report['full_teacher_replay']['decisions']), (0, 39200))
            a.candidate.verify_hashes(report['protected_inputs_sha256'])


if __name__ == '__main__':
    unittest.main()
