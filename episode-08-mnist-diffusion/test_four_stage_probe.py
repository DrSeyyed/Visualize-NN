import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

import diffusion as d
import pilot_fours as p
import four_stage_probe as s


class ConstantV(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward_features(self, x, t):
        return {'v_pred': torch.full_like(x, self.value)}


class StageTests(unittest.TestCase):
    def test_fixed_boundary_and_rotation(self):
        model = s.StageProbe(ConstantV(2.), ConstantV(-3.))
        times = torch.tensor([149, 150, 0, 199])
        noise = p.declared_noise()[:4]
        result = model.forward_features(noise, times)
        expected = torch.tensor([-3., 2., -3., 2.])[:, None, None, None].expand_as(noise)
        self.assertTrue(torch.equal(result['v_pred'], expected))
        alpha = d.SCHEDULE.extract(times, 4)
        self.assertTrue(torch.equal(result['noise_pred'], (1-alpha).sqrt()*noise+alpha.sqrt()*expected))

    def test_identical_heads_preserve_frozen_ddim_and_rng(self):
        noise = p.declared_noise()[:2]
        model = s.StageProbe(ConstantV(.1), ConstantV(.1)).train()
        rng = torch.get_rng_state().clone()
        a = d.ddim_sample(model, noise, steps=32)
        b = d.ddim_sample(ConstantV(.1), noise, steps=32)
        self.assertTrue(all(torch.equal(value, b[key]) for key, value in a.items()))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(model.training)

    def test_output_guards_precede_loading(self):
        with patch.object(s.q, 'load_generator', side_effect=AssertionError('No load')):
            with self.assertRaises(ValueError):
                s.run(s.OUTPUT.parent / 'not-authorized')
            with patch.object(Path, 'exists', return_value=True):
                with self.assertRaises(FileExistsError):
                    s.run()


if __name__ == '__main__':
    unittest.main()
