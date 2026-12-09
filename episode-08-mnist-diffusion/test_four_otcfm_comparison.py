"""CPU-only synthetic protocol checks; never draw the fresh audit bank."""
from contextlib import ExitStack, nullcontext, redirect_stdout
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn


def comparison_module():
    # The model is being authored concurrently. This stand-in exists only in
    # this process and is never written into the production source tree.
    try:
        return importlib.import_module('four_otcfm_comparison')
    except ModuleNotFoundError as error:
        if error.name != 'four_otcfm':
            raise
        stub = types.ModuleType('four_otcfm')
        stub.__file__ = str(Path(__file__).with_name('four_otcfm.py'))
        stub.OUTPUT = Path(__file__).parent / 'code/fours_otcfm_v1'
        stub.generate = lambda *args: None
        stub.load_generator = lambda *args: None
        with patch.dict(sys.modules, {'four_otcfm': stub}):
            return importlib.import_module('four_otcfm_comparison')


a = comparison_module()


class Marker(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.register_buffer('marker', torch.tensor(value))


class ComparisonTests(unittest.TestCase):
    def test_checkpoint_wrapper_clears_and_restores_safe_globals(self):
        original = list(torch.serialization.get_safe_globals())
        try:
            torch.serialization.add_safe_globals([np.dtype, (np.float64, 'fixture.numpy_alias')])
            expected = list(torch.serialization.get_safe_globals())
            def restored():
                self.assertEqual(sorted(map(repr, torch.serialization.get_safe_globals())), sorted(map(repr, expected)))
            def check(*args, **kwargs):
                self.assertEqual(torch.serialization.get_safe_globals(), [])
                self.assertEqual(kwargs['manifest_sha256'], a.PORTABLE_MANIFEST_SHA)
                return 'loaded'
            with patch.object(a.checkpoint_io, 'load', side_effect=check):
                self.assertEqual(a.load_checkpoint('fixture'), 'loaded')
            restored()
            with patch.object(a.checkpoint_io, 'load_generator', side_effect=check):
                self.assertEqual(a.load_generator('icfm', 'raw'), 'loaded')
            restored()
            def fail(*args, **kwargs):
                check(*args, **kwargs)
                raise RuntimeError('fixture failure')
            with patch.object(a.checkpoint_io, 'load', side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
                    a.load_checkpoint('fixture')
            restored()
        finally:
            torch.serialization.clear_safe_globals()
            torch.serialization.add_safe_globals(original)

    def test_known_evidence_requires_manifest_in_report_and_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            known = Path(temporary)
            states = {key: str(index + 1) * 64 for index, key in enumerate(a.KEYS)}
            names = {'comparison.pt', 'metrics.json', 'selection_before_generation.json',
                     'noise_before_generation.pt', 'samples_before_diagnostics.pt',
                     *(f'{key}_page{page}.png' for key in (*a.KEYS, 'baseline') for page in (1, 2))}
            report = {'states': states, 'mode': 'known', 'seed': 730043, 'count': 200,
                      'portable_manifest_sha256': 'f' * 64}
            complete = {**report, 'completed': True, 'comparison_source_sha256': '0' * 64,
                        'files_sha256': {str(known / name): '0' * 64 for name in names}}
            with patch.object(a, 'KNOWN_OUTPUT', known), patch.object(a, 'PORTABLE_MANIFEST_SHA', 'f' * 64), \
                 patch.object(a.p, 'file_sha256', return_value='0' * 64), \
                 patch.object(a.lineage, 'verify_hashes'):
                for field in ('report', 'completion', 'neither'):
                    current_report, current_complete = dict(report), dict(complete)
                    if field == 'report':
                        current_report['portable_manifest_sha256'] = 'wrong'
                    if field == 'completion':
                        current_complete.pop('portable_manifest_sha256')
                    (known / 'metrics.json').write_text(json.dumps(current_report))
                    (known / 'complete.json').write_text(json.dumps(current_complete))
                    if field == 'neither':
                        self.assertEqual(len(a.validate_known_evidence('icfm_raw', states['icfm_raw'])), 16)
                    else:
                        with self.assertRaises(ValueError):
                            a.validate_known_evidence('icfm_raw', states['icfm_raw'])

    def test_quality_gate_binds_selected_state_and_every_preview_and_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            known, gate_path = root / 'known', root / 'quality_gate.json'
            known.mkdir()
            (known / 'complete.json').write_text('{}')
            artifacts = {str(root / variant / name): 'a' * 64
                         for variant in ('icfm', 'otcfm')
                         for name in ('pilot.pt', 'freeze.json', 'final_raw_all100.png', 'final_ema_all100.png')}
            gate = {'review_completed': True, 'approved_for_fresh_audit': True,
                    'all100_per_state_reviewed': True, 'all200_per_state_and_baseline_reviewed': True,
                    'reviewed_generation_seeds': [730041, 730043], 'selected_key': 'icfm_raw',
                    'selected_state_sha256': '1' * 64, 'reason': 'reviewed',
                    'portable_manifest_sha256': a.PORTABLE_MANIFEST_SHA,
                    'known_completion_sha256': 'b' * 64, 'all100_artifacts_sha256': artifacts}
            with patch.object(a, 'QUALITY_GATE', gate_path), patch.object(a, 'KNOWN_OUTPUT', known), \
                 patch.object(a.candidate, 'OUTPUT', root), \
                 patch.object(a.p, 'file_sha256', return_value='b' * 64), \
                 patch.object(a.lineage, 'verify_hashes') as verify, \
                 patch.object(torch, 'randn', side_effect=AssertionError('no fresh draw')):
                gate_path.write_text(json.dumps(gate))
                a.validate_quality_gate('icfm_raw', '1' * 64, 'reviewed')
                verify.assert_called_once_with(artifacts)
                for change in ({'review_completed': False}, {'approved_for_fresh_audit': False},
                               {'all100_per_state_reviewed': False}, {'all200_per_state_and_baseline_reviewed': False},
                               {'review_completed': 'pending'}, {'reviewed_generation_seeds': [730043, 730041]},
                               {'approved_for_fresh_audit': None}, {'all100_per_state_reviewed': 1},
                               {'reason': 'different'},
                               {'portable_manifest_sha256': 'wrong'},
                               {'selected_key': 'otcfm_raw'}, {'selected_state_sha256': '2' * 64},
                               {'known_completion_sha256': 'c' * 64}, {'all100_artifacts_sha256': {}}):
                    with self.subTest(change=change):
                        gate_path.write_text(json.dumps({**gate, **change}))
                        with self.assertRaises(ValueError):
                            a.validate_quality_gate('icfm_raw', '1' * 64, 'reviewed')
                for field in ('review_completed', 'approved_for_fresh_audit', 'all100_per_state_reviewed',
                              'all200_per_state_and_baseline_reviewed', 'reviewed_generation_seeds',
                              'selected_key', 'selected_state_sha256', 'reason', 'known_completion_sha256',
                              'all100_artifacts_sha256', 'portable_manifest_sha256'):
                    with self.subTest(missing=field):
                        gate_path.write_text(json.dumps({key: value for key, value in gate.items() if key != field}))
                        with self.assertRaises(ValueError):
                            a.validate_quality_gate('icfm_raw', '1' * 64, 'reviewed')

    def test_quality_gate_rejects_changed_artifact_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            known = root / 'known'
            known.mkdir()
            completion = known / 'complete.json'
            completion.write_text('{}')
            paths = []
            for variant in ('icfm', 'otcfm'):
                folder = root / variant
                folder.mkdir()
                for name in ('pilot.pt', 'freeze.json', 'final_raw_all100.png', 'final_ema_all100.png'):
                    path = folder / name
                    path.write_bytes(b'fixture')
                    paths.append(path)
            gate_path = root / 'quality_gate.json'
            gate = {'review_completed': True, 'approved_for_fresh_audit': True,
                    'all100_per_state_reviewed': True, 'all200_per_state_and_baseline_reviewed': True,
                    'reviewed_generation_seeds': [730041, 730043], 'selected_key': 'icfm_raw',
                    'selected_state_sha256': '1' * 64, 'reason': 'reviewed',
                    'portable_manifest_sha256': a.PORTABLE_MANIFEST_SHA,
                    'known_completion_sha256': a.p.file_sha256(completion),
                    'all100_artifacts_sha256': {str(path): a.p.file_sha256(path) for path in paths}}
            gate_path.write_text(json.dumps(gate))
            with patch.object(a, 'QUALITY_GATE', gate_path), patch.object(a, 'KNOWN_OUTPUT', known), \
                 patch.object(a.candidate, 'OUTPUT', root), \
                 patch.object(torch, 'randn', side_effect=AssertionError('no fresh draw')):
                watched = a.validate_quality_gate('icfm_raw', '1' * 64, 'reviewed')
                self.assertEqual(set(watched), set(gate['all100_artifacts_sha256']) | {str(gate_path)})
                paths[0].write_bytes(b'changed')
                with self.assertRaises((ValueError, AssertionError)):
                    a.validate_quality_gate('icfm_raw', '1' * 64, 'reviewed')

    def test_fresh_requires_known_completion_and_gate_before_preparation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            known = root / 'known'
            known.mkdir()
            with patch.object(a, 'KNOWN_OUTPUT', known), patch.object(a, 'FRESH_OUTPUT', root / 'fresh'), \
                 patch.object(a, 'QUALITY_GATE', root / 'gate.json'), \
                 patch.object(a.lineage, 'prepare', side_effect=AssertionError('no preparation')), \
                 patch.object(torch, 'randn', side_effect=AssertionError('no fresh draw')):
                for complete in (False, True):
                    if complete:
                        (known / 'complete.json').write_text('{}')
                    with self.assertRaises(ValueError):
                        a.run('fresh', authorized=True, selected_key='icfm_raw', reason='reviewed',
                              expected_state_sha='1' * 64)

    def test_checked_generate_requires_exact_mapping_and_metadata(self):
        noise = torch.zeros(2, 1, 28, 28)
        terminal = torch.full_like(noise, 2.)
        valid = {'terminal': terminal, 'samples': (terminal.clamp(-1, 1) + 1) / 2,
                 'steps': 64, 'nfe': 128}
        with patch.object(a.candidate, 'generate', return_value=valid):
            self.assertIs(a.checked_generate(None, noise), valid)
        for change in ({'nfe': 64}, {'steps': 128}, {'samples': terminal},
                       {'terminal': torch.full_like(noise, float('nan'))}):
            with self.subTest(change=tuple(change)), patch.object(a.candidate, 'generate', return_value={**valid, **change}):
                with self.assertRaises(ValueError):
                    a.checked_generate(None, noise)

    def test_authorization_selection_and_overwrite_guards(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(a, 'KNOWN_OUTPUT', Path(temporary)), \
                 patch.object(a.lineage, 'prepare', side_effect=AssertionError('unexpected preparation')):
                with self.assertRaises(RuntimeError):
                    a.run('known')
                with self.assertRaises(FileExistsError):
                    a.run('known', authorized=True)
                with self.assertRaises(ValueError):
                    a.run('fresh', authorized=True, selected_key='icfm_raw', reason='', expected_state_sha='1' * 64)

    def test_known_all_banks_saved_before_diagnostics_and_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            known, fresh = root / 'known', root / 'fresh'
            noise = torch.zeros(200, 1, 28, 28)
            baseline_images = torch.full_like(noise, .25)
            events = []
            models = {key: Marker(i + 1) for i, key in enumerate(a.KEYS)}
            baseline = Marker(9)
            original_load = torch.load

            def load(path, *args, **kwargs):
                if Path(path) == a.KNOWN_CACHE:
                    return {'report': {'audit_seed': 730043, 'baseline_state_sha256': '9' * 64},
                            'generation_noise': noise, 'banks': {'baseline_gray': baseline_images}}
                return original_load(path, *args, **kwargs)

            def generate(model, passed):
                self.assertTrue((known / 'selection_before_generation.json').is_file())
                self.assertTrue(torch.equal(original_load(known / 'noise_before_generation.pt', weights_only=True), noise))
                self.assertIs(passed, noise)
                events.append('generate')
                terminal = torch.full_like(noise, float(model.marker) / 10)
                return {'terminal': terminal, 'samples': (terminal + 1) / 2, 'steps': 64, 'nfe': 128}

            def diagnostics(*args):
                saved = original_load(known / 'samples_before_diagnostics.pt', weights_only=True)
                self.assertEqual(set(saved['generated']), set(a.KEYS))
                self.assertEqual(set(saved['banks']), set(a.KEYS) | {'baseline'})
                events.append('diagnostics')
                return {'0.5': {'flagged_count': 0}}

            def page(images, path, title, first, note):
                self.assertEqual(images.shape, (100, 1, 28, 28))
                self.assertIn(first, (1, 101))
                path.write_bytes(b'synthetic page')

            ready = {'protected': {}, 'inputs': {'training_ids': torch.arange(3),
                     'training_binary': torch.zeros(3, 1, 28, 28)}}
            with ExitStack() as stack:
                for obj, name, value in (
                    (a, 'KNOWN_OUTPUT', known), (a, 'FRESH_OUTPUT', fresh),
                    (a.lineage, '_require_cuda_release', lambda *args: None),
                    (a.lineage, 'prepare', lambda: ready), (a.lineage, 'verify_hashes', lambda *args: None),
                    (a.lineage, 'rng_snapshot', lambda **kw: {'cpu': torch.zeros(1, dtype=torch.uint8), 'cuda': []}),
                    (a.lineage, 'cpu_runtime', nullcontext), (a.lineage, 'isolated_rng', nullcontext),
                    (a.p, 'file_sha256', lambda *args: '0' * 64),
                    (a, 'portable_evidence', lambda: {}),
                    (a, 'load_generator', lambda variant, kind: models[variant + '_' + kind]),
                    (a.candidate, 'generate', generate), (a.q, 'load_generator', lambda *args: baseline),
                    (a.d, '_state_sha256', lambda state: str(int(state['marker'])) * 64),
                    (a.d, 'load_mnist', lambda *args: (torch.zeros(3, 1, 28, 28), None)),
                    (a.p, 'generate', lambda *args: baseline_images),
                    (a.measures, 'fragmentation', diagnostics),
                    (a.p, 'nearest_training', lambda *args: {'unique_8bit_images': 200}),
                    (a.binary_checks, 'binary_copying', lambda *args: {}),
                    (a.io_helpers, 'save_page', page)):
                    stack.enter_context(patch.object(obj, name, value))
                stack.enter_context(patch.object(torch, 'load', side_effect=load))
                stack.enter_context(patch.object(torch, 'randn', side_effect=AssertionError('no noise draw')))
                stack.enter_context(patch.object(torch.optim, 'Adam', side_effect=AssertionError('no optimizer')))
                stack.enter_context(redirect_stdout(io.StringIO()))
                report = a.run('known', authorized=True)
                self.assertEqual(set(report['states']), set(a.KEYS))
                self.assertEqual(events[:4], ['generate'] * 4)
                self.assertEqual(len(list(known.glob('*_page*.png'))), 10)
                completed = json.loads((known / 'complete.json').read_text())
                self.assertTrue(completed['completed'])
                self.assertEqual(len(completed['files_sha256']), 15)
                self.assertFalse(fresh.exists())


if __name__ == '__main__':
    unittest.main()
