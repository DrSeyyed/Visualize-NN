"""Synthetic CPU tests for Episode 09 replay; no pilot artifacts are changed."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rendering import adapters_nca as a

ROOT = Path(__file__).resolve().parents[1]


class NCATest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.module = a._module(ROOT / 'episode-09-mnist-nca' / 'nca.py', '_test_nca')
        cls.model = cls.module.new_model()
        cls.layout = []
        offset = 0
        learned = set(dict(cls.model.named_parameters()))
        for name, value in cls.model.state_dict().items():
            end = offset + value.numel()
            cls.layout.append(dict(name=name, shape=list(value.shape), start=offset, stop=end,
                                   trainable=name in learned))
            offset = end
        row = np.concatenate([v.numpy().reshape(-1) for v in cls.model.state_dict().values()])
        cls.rows = np.tile(row, (26, 1))
        cls.rows[1:, cls.layout[1]['start']] += np.arange(1, 26) * .001
        cls.hashes = [a._state_hash(row, cls.layout) for row in cls.rows]
        cls.inputs = {'probe_observed': torch.zeros(100, 1, 28, 28),
                      'probe_known': torch.ones(100, 1, 28, 28),
                      'probe_clean': torch.zeros(100, 1, 28, 28),
                      'probe_updates': torch.zeros(64, 100, 1, 28, 28, dtype=torch.bool),
                      'probe_labels': torch.arange(100) % 10}
        metrics = (np.r_[np.nan, np.ones(25)], np.ones(26)*.2,
                   np.r_[.2, np.full(25, np.nan)], np.r_[np.nan, np.ones(25)])
        cls.replay = a.NCAReplay(cls.module, cls.model, cls.rows, cls.layout, cls.inputs, metrics, None)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_layout_is_derived_and_complete(self):
        weights, biases = a._layout(self.model, self.layout)
        self.assertEqual(sum(e['stop']-e['start'] for e in weights), 8960)
        self.assertEqual(sum(e['stop']-e['start'] for e in biases), 144)
        altered = [dict(e) for e in self.layout]
        altered[1]['start'] += 1
        with self.assertRaises(ValueError): a._layout(self.model, altered)

    def test_named_hash_and_fixed_buffer_are_checked(self):
        a._validate_rows(self.rows, self.layout, self.hashes, self.model)
        row = self.rows[0]
        self.assertNotEqual(a._state_hash(row, self.layout), hashlib.sha256(row.tobytes()).hexdigest())
        bad = self.rows.copy(); bad[3, 0] += 1
        hashes = [a._state_hash(row, self.layout) for row in bad]
        with self.assertRaisesRegex(ValueError, 'Fixed perception'): a._validate_rows(bad, self.layout, hashes, self.model)
        with self.assertRaisesRegex(ValueError, 'named state'): a._validate_rows(bad, self.layout, self.hashes, self.model)
        duplicate = self.rows.copy(); duplicate[2] = duplicate[1]
        with self.assertRaisesRegex(ValueError, 'Duplicate'): a._validate_rows(
            duplicate, self.layout, [a._state_hash(row, self.layout) for row in duplicate], self.model)

    def test_frame_uses_exact_raw_state_and_fixed_updates(self):
        self.inputs['probe_known'][:, :, 10:18, 10:18] = 0
        self.inputs['probe_updates'][:, :, :, 10:18, 10:18] = True
        value = self.replay.frame_values(25)
        self.assertEqual(value['probe_index'], 1)
        self.assertEqual(self.replay.frame_values(24)['probe_index'], 0)
        self.model.load_state_dict(self.replay.state(25))
        with torch.inference_mode():
            expected = self.module.rollout(self.model, self.inputs['probe_observed'][1:2],
                self.inputs['probe_known'][1:2], self.inputs['probe_updates'][:32, 1:2], record=(8, 16, 24, 32))
        np.testing.assert_array_equal(value['state'], expected['state'][0].numpy())
        for step in (8, 16, 24, 32):
            np.testing.assert_array_equal(value['snapshots'][step], expected['snapshots'][step][0, 0].numpy())

    def test_curve_count_and_sign(self):
        for gap, count in enumerate((6912, 2048)):
            paths, styles, alpha = self.replay.curve_data(1, gap)
            self.assertEqual(paths.shape, (count, 34))
            e = self.replay.weights[gap]
            values = self.rows[1, e['start']:e['stop']]
            np.testing.assert_array_equal(styles, np.where(values > 0, 1, np.where(values < 0, 2, 0)))
            self.assertEqual(len(alpha), count)

    def test_step_rejects_invalid_values(self):
        for step in (0, 26, True, 1.5):
            with self.assertRaises(IndexError): self.replay.frame_values(step)

    def test_production_requires_complete_report(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'not completed'): a.load_renderer(Path(tmp), 9)
            for episode in (True, 9.0, '9'):
                with self.assertRaisesRegex(ValueError, 'only supports'): a.load_renderer(Path(tmp), episode)

    def test_bias_colours(self):
        self.assertEqual(a._bias_colour(1, 1), (94, 234, 212))
        self.assertEqual(a._bias_colour(-1, 1), (255, 130, 123))

    def test_native_frames_and_caption_bounds(self):
        self.inputs['probe_observed'][0, 0, 0, 0] = 1
        self.inputs['probe_clean'][0, 0, 0, 0] = 1
        self.inputs['probe_known'][:, :, 10:18, 10:18] = 0
        self.replay.rasterize = a.load_curve_rasterizer()
        directory = Path(tempfile.mkdtemp(prefix='episode09-synthetic-qa-'))
        print(f'\nSynthetic QA PNGs: {directory}')
        original = a.text
        for step in (1, 24, 25):
            boxes = []
            def checked(draw, xy, value, size=20, colour=a.INK, bold=False, anchor='la'):
                bounds = draw.textbbox(xy, str(value), font=a.font(size, bold), anchor=anchor)
                self.assertTrue(0 <= bounds[0] <= bounds[2] <= 1920 and
                                0 <= bounds[1] <= bounds[3] < 1061, (value, bounds))
                for other, box in boxes:
                    self.assertTrue(bounds[2] <= box[0] or box[2] <= bounds[0] or
                                    bounds[3] <= box[1] or box[3] <= bounds[1],
                                    (value, bounds, other, box))
                boxes.append((value, bounds))
                return original(draw, xy, value, size, colour, bold, anchor)
            with patch.object(a, 'text', side_effect=checked):
                image = self.replay.film_frame(step)
            self.assertEqual((image.size, image.mode), (a.SIZE, 'RGB'))
            probe = (step-1)//24
            expected = self.inputs['probe_observed'][probe, 0, 0, 0].item()
            self.assertEqual(image.getpixel((64*2+4, 142*2+4)), (int(expected*255),)*3)
            values = self.replay.frame_values(step)
            for x, y, source in ((314, 142, values['output']), (564, 142, values['target']),
                                 (865, 158, values['snapshots'][8]), (1085, 158, values['snapshots'][16]),
                                 (1305, 158, values['snapshots'][24])):
                pixel = int(np.clip(np.rint(source[0, 0]*255), 0, 255))
                self.assertEqual(image.getpixel((x*2+4, y*2+4)), (pixel,)*3)
            self.assertEqual(image.getpixel(((1550+12*6+3)*2, (158+12*6+3)*2)), (0, 0, 0))
            self.assertEqual(image.getpixel(((1550+3)*2, (158+3)*2)), (255, 255, 255))
            image.save(directory / f'frame_{step:04d}.png')


if __name__ == '__main__':
    unittest.main()
