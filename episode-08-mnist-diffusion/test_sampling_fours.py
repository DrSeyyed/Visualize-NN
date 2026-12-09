import unittest

import torch

import diffusion as d
import sampling_fours as s


class SamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_posterior_matches_scalar_formula_at_every_level(self):
        clean, noisy, variance = s.posterior_coefficients()
        previous = 1.
        for index, current in enumerate(d.SCHEDULE.alpha_bar.tolist()):
            beta = 1 - current / previous
            self.assertAlmostEqual(clean[index].item(), beta * previous ** .5 / (1 - current), places=7)
            self.assertAlmostEqual(noisy[index].item(), (1 - previous) * (1 - beta) ** .5 / (1 - current), places=7)
            self.assertAlmostEqual(variance[index].item(), beta * (1 - previous) / (1 - current), places=7)
            previous = current
        self.assertEqual((clean[0].item(), noisy[0].item(), variance[0].item()), (1., 0., 0.))

    def test_oracle_clean_endpoint_and_explicit_rng_reproducibility(self):
        class Oracle(torch.nn.Module):
            def forward_features(self, value, times):
                alpha = d.SCHEDULE.extract(times, len(value))
                return {"v_pred": (alpha.sqrt() * value + .2) / (1 - alpha).sqrt()}
        model = Oracle().train()
        noise = torch.randn((2, 1, 28, 28), generator=torch.Generator().manual_seed(93))
        rng, original = torch.get_rng_state().clone(), noise.clone()
        first = s.ancestral_sample(model, noise, torch.Generator().manual_seed(94))
        second = s.ancestral_sample(model, noise, torch.Generator().manual_seed(94))
        self.assertTrue(torch.equal(first["samples"], second["samples"]))
        self.assertTrue(torch.allclose(first["samples"], torch.full_like(noise, .4), atol=1e-6))
        self.assertTrue(torch.equal(noise, original))
        self.assertTrue(torch.equal(first["initial_noise"], original))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(model.training)
        self.assertEqual(first["timesteps"].tolist(), list(range(199, -2, -1)))


if __name__ == "__main__":
    unittest.main()
