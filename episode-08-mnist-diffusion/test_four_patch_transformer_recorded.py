"""Strict post-run replay of real patch-Transformer artifacts, no optimization."""
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import diffusion as d
import four_patch_transformer_cuda as c


def assert_cpu_tree(test, value):
    if isinstance(value, torch.Tensor):
        test.assertEqual(value.device.type, 'cpu')
        test.assertFalse(value.requires_grad)
        test.assertTrue(bool(torch.isfinite(value).all()))
    elif isinstance(value, dict):
        for item in value.values():
            assert_cpu_tree(test, item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            assert_cpu_tree(test, item)


@unittest.skipUnless(os.environ.get('PATCH_TRANSFORMER_GPU_RELEASED') == '1'
                     and (c.OUTPUT / 'freeze.json').is_file(),
                     'Only after authorized fixed2400 run completes in the declared CUDA environment')
class RecordedPatchTransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c._require_cuda_release(True)
        cls.ready = c.prepare()
        cls.cache = torch.load(c.OUTPUT / 'pilot.pt', map_location='cpu', weights_only=True)
        cls.freeze = json.loads((c.OUTPUT / 'freeze.json').read_text())

    def test_all21_states_snapshots_and_gpu_validation_metrics_match(self):
        cache = self.cache
        self.assertEqual([entry['step'] for entry in cache['report']['history']], list(range(0, 2401, 120)))
        with c.cuda_runtime(gpu_released=True):
            model = c.new_model().cuda()
            for kind in ('raw', 'ema'):
                bank = cache[kind + '_checkpoints']
                self.assertEqual([entry['step'] for entry in bank], list(range(0, 2401, 120)))
                self.assertEqual(len({d._state_sha256(entry['state']) for entry in bank}), 21)
                self.assertEqual(d._state_sha256(bank[-1]['state']), self.freeze[kind + '_state_sha256'])
                for checkpoint, metric in zip(bank, cache['report']['history'], strict=True):
                    assert_cpu_tree(self, checkpoint['state'])
                    model.load_state_dict(checkpoint['state'], strict=True)
                    self.assertEqual(c.evaluate(model, self.ready['validation_codes']), metric[kind])
            for index, metric in enumerate(cache['report']['history']):
                snapshot = torch.load(c.OUTPUT / f"checkpoint_{metric['step']:04d}.pt", map_location='cpu', weights_only=True)
                assert_cpu_tree(self, snapshot)
                self.assertEqual(snapshot['metrics'], metric)
                self.assertTrue(snapshot['rng']['cuda'])
                for kind in ('raw', 'ema'):
                    self.assertEqual(d._state_sha256(snapshot[kind + '_state']),
                                     d._state_sha256(cache[kind + '_checkpoints'][index]['state']))

    def test_both_all100_banks_reproduce_without_optimizer_or_writes(self):
        with c.cuda_runtime(gpu_released=True):
            before = c.rng_snapshot(cuda=True)
            with patch.object(torch.optim, 'AdamW', side_effect=AssertionError('No optimizer in replay')), \
                 patch.object(c, 'train_batch', side_effect=AssertionError('No training in replay')), \
                 patch.object(c, '_write_pt', side_effect=AssertionError('No writes in replay')), \
                 patch.object(c, '_write_json', side_effect=AssertionError('No writes in replay')):
                for kind in ('raw', 'ema'):
                    model = c.load_generator(kind)
                    self.assertFalse(model.training)
                    self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
                    actual = model.generate(self.cache['generation_noise'])
                    for name in ('samples', 'codes', 'code_grids', 'uniforms', 'cached_logits'):
                        self.assertTrue(torch.equal(actual[name], self.cache[kind + '_' + name]), kind + ':' + name)
                    replay = c.verify_full_replay(model, actual)
                    self.assertEqual(replay['differing_decisions'], 0)
                    self.assertEqual(replay, self.cache['report']['full_teacher_replay'][kind])
            after = c.rng_snapshot(cuda=True)
            self.assertTrue(torch.equal(before['cpu'], after['cpu']))
            self.assertTrue(all(torch.equal(left, right) for left, right in zip(before['cuda'], after['cuda'], strict=True)))

    def test_every_saved_png_cell_and_lossless_code_decodes_match(self):
        for kind in ('raw', 'ema'):
            samples, codes = self.cache[kind + '_samples'], self.cache[kind + '_codes']
            self.assertEqual(tuple(samples.shape), (100, 1, 28, 28))
            self.assertEqual(tuple(codes.shape), (100, 196))
            self.assertTrue(torch.equal(c.codes_to_images(codes), samples))
            self.assertTrue(torch.equal(c.images_to_codes(samples), codes))
            with Image.open(c.OUTPUT / (kind + '_all100.png')) as saved:
                for number, image in enumerate(samples[:, 0]):
                    x, y = number % 10 * 112, number // 10 * 138 + 64
                    pixels = np.asarray(saved.crop((x, y, x + 112, y + 112)))
                    expected = image.mul(255).round().byte().repeat_interleave(4, 0).repeat_interleave(4, 1).numpy()
                    self.assertTrue(np.array_equal(pixels, np.repeat(expected[:, :, None], 3, axis=2)))

    def test_provenance_all_inputs_and_density_units_are_exact(self):
        report = self.cache['report']
        self.assertEqual(c.file_sha256(c.OUTPUT / 'pilot.pt'), self.freeze['pilot_sha256'])
        self.assertEqual(report['config'], c.CONFIG)
        self.assertEqual(report['updates'], 2400)
        self.assertEqual(report['sampling_verification'], 'VERIFIED')
        self.assertFalse(report['sampling_failures'])
        self.assertFalse(report['official_test_archives_loaded'])
        self.assertFalse(report['reserved_audit_banks_used'])
        for key, value in self.ready['source'].items():
            self.assertEqual(report[key], value)
        for name, value in self.ready['inputs'].items():
            self.assertEqual(d._tensor_sha256(value), report[name + '_sha256'])
        self.assertTrue(torch.equal(self.cache['generation_noise'], self.ready['inputs']['generation_noise']))
        for entry in report['history']:
            for kind in ('raw', 'ema'):
                metrics = entry[kind]
                self.assertEqual(c.density_metrics(metrics['nll_nats_per_patch']), metrics)
        c.verify_hashes(report['protected_assets_unchanged'])


if __name__ == '__main__':
    unittest.main()
