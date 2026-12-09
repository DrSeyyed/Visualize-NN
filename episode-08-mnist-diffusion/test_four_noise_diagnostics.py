"""Analytic finite-prior math and frozen-sampler diagnostic contracts."""
import importlib
import math
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import diffusion as d
import pilot_fours as p
import four_noise_diagnostics as n


class NoiseDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_scalar_posterior_matches_explicit_gaussian_likelihood(self):
        atoms = torch.tensor([[-.8], [.2], [.9]], dtype=torch.float64)
        noisy = torch.tensor([[.3], [-.4]], dtype=torch.float64)
        alpha = torch.tensor([.6, .9], dtype=torch.float64)
        actual = n.posterior_statistics(noisy, atoms, alpha)
        for index, (x, a) in enumerate(zip(noisy[:, 0].tolist(), alpha.tolist())):
            likelihood = [math.exp(-(x - math.sqrt(a) * atom) ** 2 / (2 * (1 - a))) for atom in atoms[:, 0].tolist()]
            weights = [value / sum(likelihood) for value in likelihood]
            expected = sum(weight * atom for weight, atom in zip(weights, atoms[:, 0].tolist()))
            entropy = -sum(weight * math.log(weight) for weight in weights)
            self.assertAlmostEqual(actual["mean"][index, 0].item(), expected, places=14)
            self.assertAlmostEqual(actual["entropy"][index].item(), entropy, places=14)
            self.assertAlmostEqual(actual["effective_count"][index].item(), math.exp(entropy), places=14)
            self.assertTrue(torch.allclose(actual["weights"][index], torch.tensor(weights, dtype=torch.float64), atol=1e-15))
        self.assertEqual(actual["mean"].dtype, torch.float64)

    def test_extreme_logweights_stable_and_invalid_domain_refused(self):
        actual = n.posterior_statistics(torch.tensor([[1000.], [-1000.]], dtype=torch.float64),
                                        torch.tensor([[-1.], [1.]], dtype=torch.float64),
                                        torch.tensor([1 - 1e-12, 1 - 1e-12], dtype=torch.float64))
        self.assertTrue(all(bool(torch.isfinite(value).all()) for value in actual.values()))
        self.assertTrue(torch.equal(actual["mean"], torch.tensor([[1.], [-1.]], dtype=torch.float64)))
        self.assertTrue(torch.equal(actual["effective_count"], torch.ones(2, dtype=torch.float64)))
        for alpha in (0., 1., float("nan")):
            with self.assertRaises(ValueError):
                n.posterior_statistics(torch.zeros(1, 1), torch.zeros(2, 1), torch.tensor([alpha]))

    def test_single_atom_ddim32_recovers_prototype_without_learned_weights(self):
        prototype = torch.linspace(-1, 1, 784).reshape(1, 1, 28, 28)
        reference = n.EmpiricalReference(prototype).train()
        noise = p.declared_noise()[:2]
        state, rng = d._state_sha256(reference.state_dict()), torch.get_rng_state().clone()
        result = d.ddim_sample(reference, noise, steps=32)
        self.assertEqual(sum(value.numel() for value in reference.parameters()), 0)
        self.assertTrue(torch.allclose(result["samples"], (prototype + 1) / 2, atol=2e-7))
        self.assertTrue(torch.equal(result["trajectory"][0], noise))
        self.assertGreater(noise.abs().max().item(), 3)
        self.assertTrue(reference.training)
        self.assertEqual(d._state_sha256(reference.state_dict()), state)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_input_mode_rng_preservation_and_v_rotation(self):
        prototypes = torch.stack((torch.full((1, 28, 28), -.8), torch.full((1, 28, 28), .7)))
        original = prototypes.clone()
        reference = n.EmpiricalReference(prototypes).train()
        prototypes.zero_()  # Reference owns independent copies of the supplied data.
        self.assertTrue(torch.equal(reference.training_images_flat, original.flatten(1).double()))
        noise = p.declared_noise()[:3]
        before, rng = noise.clone(), torch.get_rng_state().clone()
        times = torch.tensor([0, 100, 199])
        features = reference.forward_features(noise, times)
        clean = d.predict_x0_from_v(noise, times, features["v_pred"], clip=False)
        self.assertTrue(torch.allclose(clean.double(), features["posterior_mean"], atol=5e-7))
        self.assertTrue(torch.equal(noise, before))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(reference.training)
        self.assertTrue(bool((features["effective_count"] >= 1).all()))

    def test_import_output_scope_and_existing_output_guard(self):
        rng = torch.get_rng_state().clone()
        with patch.object(Path, "open", side_effect=AssertionError("Import must not open files")):
            importlib.reload(n)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        with patch.object(d, "load_mnist", side_effect=AssertionError("Must refuse before data access")):
            with self.assertRaises(ValueError):
                n.run(d.ROOT / d.EPISODE / "code/wrong")
            with patch.object(Path, "exists", return_value=True):
                with self.assertRaises(FileExistsError):
                    n.run()


if __name__ == "__main__":
    unittest.main()
