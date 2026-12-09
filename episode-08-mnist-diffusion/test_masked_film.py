"""New film-specific CPU fixtures; frozen experiment tests stay untouched."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

import masked_film as f


class FilmTests(unittest.TestCase):
    def test_schema_exact_roundtrip_and_reject_dtype(self):
        state = {'scalar': torch.tensor(-0.), 'matrix': torch.arange(6.).reshape(2, 3)}
        layout = f.schema(state)
        self.assertTrue(f.equal_tree(state, f.unflatten(f.flatten(state, layout), layout)))
        with self.assertRaises(ValueError):
            f.schema({'wrong': torch.tensor(1)})
        with self.assertRaises(ValueError):
            f.flatten({'other': state['matrix']}, layout)

    def test_exact_scalar_optimizer_bits(self):
        self.assertTrue(f.equal_tree({'step': torch.tensor(4.), 'v': [1., 2]},
                                    {'step': torch.tensor(4.), 'v': [1., 2]}))
        self.assertFalse(f.equal_tree(torch.tensor(-0.), torch.tensor(0.)))
        self.assertFalse(f.equal_tree({'v': 2.}, {'v': 3.}))

    def test_schedule_every_batch_once(self):
        rows = [f.probe_index(i) for i in range(1, 2401)]
        self.assertEqual(rows, np.repeat(np.arange(100), 24).tolist())
        for invalid in (-1, 2401, 1., True):
            with self.assertRaises(ValueError):
                f.probe_index(invalid)

    def test_authorization_precedes_gpu_or_cache(self):
        with patch.object(f.e.runtime, '_require_cuda_release', side_effect=AssertionError):
            with self.assertRaises(PermissionError):
                f.record()

    def test_instrumented_sampler_exact_and_no_overwrite(self):
        with f.e.runtime.cpu_runtime():
            model = f.e.method.new_model().eval().requires_grad_(False)
            noise = torch.linspace(-1., 1., 784).reshape(1, 1, 28, 28)
            rng = torch.get_rng_state().clone()
            stages = f.reveal_stages(model, noise)
            expected = f.e.method.generate(model, noise)
            self.assertEqual(tuple(stages.shape), (1, 5, 1, 28, 28))
            self.assertTrue(torch.equal(stages[:, -1].long(), expected['tokens']))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertTrue(bool((stages[:, 0] == 16).all()))
            for i in range(4):
                self.assertTrue(bool(((stages[:, i] == 16) | (stages[:, i] == stages[:, i + 1])).all()))


if __name__ == '__main__':
    unittest.main()
