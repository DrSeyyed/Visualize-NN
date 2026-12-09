"""Verify the unselected reference IDs, every displayed pixel and no overwrite."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import diffusion as d
import pilot_fours as p
import four_reference_quality as r


class RealFourReferenceTests(unittest.TestCase):
    def test_original_ids_and_every_png_cell_match_real_heldout_pixels(self):
        torch.set_num_threads(4)
        report = json.loads((r.OUTPUT / 'metrics.json').read_text())
        clean, labels = d.load_mnist(d.ROOT, 'train')
        training, validation = p.four_split_ids(labels)
        self.assertEqual(report['reference_source_ids'], validation[:100].tolist())
        self.assertFalse(bool(torch.isin(validation, training).any()))
        self.assertEqual(report['validation_ids_sha256'], d._tensor_sha256(validation))
        self.assertEqual(report['grayscale_sha256'], d._tensor_sha256(clean[validation]))
        self.assertEqual(report['binary_sha256'], d._tensor_sha256(clean[validation].ge(.5).float()))
        for binary, name in ((False, 'gray_first100.png'), (True, 'binary_first100.png')):
            with Image.open(r.OUTPUT / name) as saved:
                for number, value in enumerate(clean[validation[:100], 0]):
                    x, y = number % 10 * 112, number // 10 * 138 + 64
                    actual = np.asarray(saved.crop((x, y, x + 112, y + 112)))
                    if binary:
                        value = value.ge(.5).float()
                    expected = value.mul(255).round().byte().repeat_interleave(4, 0).repeat_interleave(4, 1).numpy()
                    self.assertTrue(np.array_equal(actual, np.repeat(expected[:, :, None], 3, axis=2)))
        self.assertFalse(report['official_test_loaded'])
        self.assertFalse(report['generation_or_reserved_noise_drawn'])

    def test_scope_shape_and_overwrite_refused(self):
        with patch.object(d, 'load_mnist', side_effect=AssertionError('No reload before refusal')):
            with self.assertRaises(FileExistsError):
                r.run()
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                r.save_reference(torch.zeros(99, 1, 28, 28), torch.arange(99), Path(temporary) / 'invalid.png', False)


if __name__ == '__main__':
    unittest.main()
