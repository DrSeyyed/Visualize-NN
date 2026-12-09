"""Synthetic protocol tests never draw real fresh banks; replay uses saved inputs."""
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from PIL import Image

import four_wgan_comparison as a


class Marker(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.register_buffer('marker', torch.tensor(value))


class ComparisonProtocolTests(unittest.TestCase):
    @contextmanager
    def mocked(self, root, *, bad_baseline=False, generation_failure=False):
        known, fresh = root / 'known', root / 'fresh'
        noise = torch.zeros(200, 1, 28, 28)
        selected = {kind: Marker(value) for kind, value in (('raw', 1), ('ema', 2))}
        baseline = Marker(3)
        paired = torch.full_like(noise, .25)
        states = {'raw': '1' * 64, 'ema': '2' * 64}
        events = []
        original_load = torch.load

        def fake_load(path, *args, **kwargs):
            if Path(path) == a.KNOWN_CACHE:
                return {'report': {'audit_seed': 730043, 'baseline_state_sha256': '3' * 64},
                        'generation_noise': noise, 'banks': {'baseline_gray': paired}}
            return original_load(path, *args, **kwargs)

        def draw_after_record(output, decision):
            self.assertEqual(json.loads((output / 'selection_before_generation.json').read_text()), decision)
            self.assertEqual(decision['selected_state_sha256'], states[decision['state_kind']])
            self.assertEqual(decision['seed'], 730044)
            events.append('mock_draw')
            return noise

        def generate(model, passed):
            output = fresh if fresh.exists() else known
            self.assertTrue((output / 'selection_before_generation.json').is_file())
            first = torch.load(output / 'noise_before_generation.pt', weights_only=True)
            self.assertTrue(torch.equal(first, noise))
            self.assertIs(passed, noise)
            events.append('generate')
            if generation_failure:
                raise RuntimeError('Mock generation failure')
            return torch.full_like(noise, .4 + .1 * int(model.marker))

        def page(images, path, title, first, note):
            self.assertEqual(images.shape, (100, 1, 28, 28))
            self.assertIn(first, (1, 101))
            self.assertTrue((path.parent / 'comparison.pt').is_file())
            self.assertIn('KNOWN' if path.parent == known else 'FRESH', note)
            path.write_bytes(b'mock page')

        ready = {'protected': {}, 'inputs': {'training_ids': torch.arange(3),
                 'training_binary': torch.zeros(3, 1, 28, 28)}}
        with ExitStack() as stack:
            for target, name, value in (
                (a, 'KNOWN_OUTPUT', known), (a, 'FRESH_OUTPUT', fresh),
                (a.lineage, '_require_cuda_release', lambda *args: None),
                (a.lineage, 'prepare', lambda: ready), (a.lineage, 'verify_hashes', lambda *args: None),
                (a.lineage, 'rng_snapshot', lambda **kwargs: {'cpu': torch.zeros(1, dtype=torch.uint8), 'cuda': []}),
                (a.lineage, 'cpu_runtime', nullcontext), (a.lineage, 'isolated_rng', nullcontext),
                (a.p, 'file_sha256', lambda *args: '0' * 64),
                (a.candidate, 'load_generator', lambda kind: selected[kind]),
                (a.q, 'load_generator', lambda *args: baseline),
                (a.d, '_state_sha256', lambda state: str(int(state['marker'])) * 64),
                (a.d, 'load_mnist', lambda *args: (torch.zeros(3, 1, 28, 28), torch.full((3,), 4))),
                (a.candidate, 'generate', generate),
                (a.p, 'generate', lambda *args: paired + (.1 if bad_baseline else 0)),
                (a.measures, 'fragmentation', lambda *args: {'0.5': {'flagged_count': 0}}),
                (a.p, 'nearest_training', lambda *args: {'unique_8bit_images': 200}),
                (a.binary_checks, 'binary_copying', lambda *args: {}),
                (a, 'save_page', page), (a, 'fresh_noise_after_selection', draw_after_record)):
                stack.enter_context(patch.object(target, name, value))
            stack.enter_context(patch.object(torch, 'load', side_effect=fake_load))
            stack.enter_context(patch.object(torch, 'randn', side_effect=AssertionError('No actual bank draw')))
            stack.enter_context(patch.object(torch.optim, 'Adam', side_effect=AssertionError('No optimizer')))
            stack.enter_context(redirect_stdout(io.StringIO()))
            yield known, fresh, noise, states, events

    def test_authorization_overwrite_and_invalid_selection_precede_load(self):
        with tempfile.TemporaryDirectory(prefix='wgan-guards-') as temporary:
            with patch.object(a, 'KNOWN_OUTPUT', Path(temporary)), \
                 patch.object(a.lineage, 'prepare', side_effect=AssertionError('No data load')):
                with self.assertRaises(RuntimeError):
                    a.run('known')
                with self.assertRaises(FileExistsError):
                    a.run('known', authorized=True)
                with self.assertRaises(ValueError):
                    a.run('fresh', authorized=True, state_kind='raw', reason='', expected_state_sha='1' * 64)

    def test_known_retains_both_states_and_all200_without_fresh_draw(self):
        with tempfile.TemporaryDirectory(prefix='wgan-known-') as temporary:
            with self.mocked(Path(temporary)) as (known, _, noise, states, events):
                report = a.run('known', authorized=True)
                self.assertEqual(report['states'], states)
                self.assertEqual(report['mode'], 'known')
                self.assertEqual(events, ['generate', 'generate'])
                saved = torch.load(known / 'comparison.pt', weights_only=True)
                self.assertTrue(torch.equal(saved['generation_noise'], noise))
                self.assertTrue(torch.equal(saved['latents'], noise.flatten(1)[:, :128]))
                self.assertEqual(set(saved['banks']), {'raw', 'ema', 'baseline'})
                self.assertEqual(len(list(known.glob('*_page*.png'))), 6)
                with self.assertRaises(FileExistsError):
                    a.run('known', authorized=True)

    def test_baseline_replay_failure_retains_every_generated_bank(self):
        with tempfile.TemporaryDirectory(prefix='wgan-baseline-') as temporary:
            with self.mocked(Path(temporary), bad_baseline=True) as (known, _, _, _, _):
                with self.assertRaisesRegex(AssertionError, 'Frozen B replay differs'):
                    a.run('known', authorized=True)
                saved = torch.load(known / 'baseline_replay_failure.pt', weights_only=True)
                self.assertEqual(set(saved['banks']), {'raw', 'ema', 'baseline'})

    def test_fresh_requires_development_and_matching_full_state_before_draw(self):
        with tempfile.TemporaryDirectory(prefix='wgan-selection-') as temporary:
            with self.mocked(Path(temporary)) as (known, fresh, _, _, events):
                with self.assertRaisesRegex(ValueError, 'development evidence'):
                    a.run('fresh', authorized=True, state_kind='raw', reason='predeclared', expected_state_sha='1' * 64)
                a.run('known', authorized=True)
                events.clear()
                with self.assertRaisesRegex(ValueError, 'state changed'):
                    a.run('fresh', authorized=True, state_kind='raw', reason='predeclared', expected_state_sha='2' * 64)
                self.assertFalse(fresh.exists())
                self.assertEqual(events, [])

    def test_fresh_selection_then_mock_draw_then_save_then_generation_once(self):
        with tempfile.TemporaryDirectory(prefix='wgan-fresh-') as temporary:
            with self.mocked(Path(temporary)) as (known, fresh, _, _, events):
                a.run('known', authorized=True)
                events.clear()
                report = a.run('fresh', authorized=True, state_kind='raw', reason='before mock draw', expected_state_sha='1' * 64)
                self.assertEqual(events, ['mock_draw', 'generate'])
                self.assertEqual(report['reason_selected_before_draw'], 'before mock draw')
                self.assertFalse(report['training_or_retuning_permitted'])
                self.assertEqual(set(torch.load(fresh / 'comparison.pt', weights_only=True)['banks']), {'raw', 'baseline'})
                with self.assertRaises(FileExistsError):
                    a.run('fresh', authorized=True, state_kind='raw', reason='changed', expected_state_sha='1' * 64)

    def test_partial_or_mismatched_development_record_blocks_fresh_draw(self):
        with tempfile.TemporaryDirectory(prefix='wgan-partial-') as temporary:
            with self.mocked(Path(temporary)) as (known, fresh, _, _, events):
                known.mkdir()
                (known / 'metrics.json').write_text('{}')
                for complete in (None, {'completed': False}):
                    if complete is not None:
                        (known / 'complete.json').write_text(json.dumps(complete))
                    with self.assertRaises(ValueError):
                        a.run('fresh', authorized=True, state_kind='raw', reason='predeclared', expected_state_sha='1' * 64)
                    self.assertFalse(fresh.exists())
                    self.assertEqual(events, [])
        with tempfile.TemporaryDirectory(prefix='wgan-mismatch-') as temporary:
            with self.mocked(Path(temporary)) as (known, fresh, _, _, events):
                a.run('known', authorized=True)
                events.clear()
                report = json.loads((known / 'metrics.json').read_text())
                report['states']['raw'] = '9' * 64
                (known / 'metrics.json').write_text(json.dumps(report))
                with self.assertRaisesRegex(ValueError, 'evidence/state/source'):
                    a.run('fresh', authorized=True, state_kind='raw', reason='predeclared', expected_state_sha='1' * 64)
                self.assertFalse(fresh.exists())
                self.assertEqual(events, [])

    def test_generator_failure_preserves_first_noise_and_blocks_redraw(self):
        with tempfile.TemporaryDirectory(prefix='wgan-failure-') as temporary:
            with self.mocked(Path(temporary), generation_failure=True) as (known, _, noise, _, _):
                with self.assertRaisesRegex(RuntimeError, 'Mock generation failure'):
                    a.run('known', authorized=True)
                self.assertTrue(torch.equal(torch.load(known / 'noise_before_generation.pt', weights_only=True), noise))
                with self.assertRaises(FileExistsError):
                    a.run('known', authorized=True)

    def test_real_draw_helper_rejects_missing_or_altered_durable_record(self):
        with tempfile.TemporaryDirectory(prefix='wgan-record-') as temporary:
            output = Path(temporary)
            decision = {'seed': 730044, 'count': 200, 'state_kind': 'raw', 'selected_state_sha256': '1' * 64}
            with patch.object(torch, 'randn', return_value=torch.zeros(1)) as draw:
                with self.assertRaises(FileNotFoundError):
                    a.fresh_noise_after_selection(output, decision)
                a.write_json(output / 'selection_before_generation.json', {**decision, 'state_kind': 'ema'})
                with self.assertRaises(ValueError):
                    a.fresh_noise_after_selection(output, decision)
                draw.assert_not_called()


if __name__ == '__main__':
    unittest.main()
