"""VAE objective, no-conditioned generation, local RNG and frozen-cache checks."""
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import diffusion as d
import four_vae as base
import four_conv_vae as v


class ConvVAETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_factory_shape_reparameterization_and_generation_without_encoder(self):
        rng = torch.get_rng_state().clone()
        model = v._new_model()
        self.assertEqual(sum(value.numel() for value in model.parameters()), 220913)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        inputs = torch.zeros(2, 1, 28, 28)
        epsilon = torch.full((2, 8), .3)
        values = model.forward_features(inputs, epsilon)
        self.assertTrue(torch.equal(values['z'], values['mu'] + (.5 * values['logvar']).exp() * epsilon))
        self.assertEqual(tuple(values['logits'].shape), (2, 1, 28, 28))
        self.assertEqual(tuple(model.decoder(torch.zeros(2,8)).shape), (2,1,28,28))
        self.assertIs(v.train_batch,base.train_batch)
        self.assertIs(v.evaluate,base.evaluate)
        self.assertIs(v.loss_terms,base.loss_terms)
        self.assertIs(v.generate,base.generate)
        self.assertEqual({key for key in base.CONFIG if v.CONFIG[key] != base.CONFIG[key]}, {"architecture","experiment"})
        before = d._state_sha256(model.state_dict())
        with patch.object(model.encoder, 'forward', side_effect=AssertionError('No image-conditioned generation')):
            generated = v.generate(model, inputs)
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(generated['latent'], inputs.flatten(1)[:, :8]))
        self.assertEqual(tuple(generated['means'].shape), (2, 1, 28, 28))
        self.assertTrue(bool(((generated['means'] > 0) & (generated['means'] < 1)).all()))
        self.assertEqual(d._state_sha256(model.state_dict()), before)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_objective_independent_bernoulli_and_gaussian_formula(self):
        target = torch.zeros(2, 1, 28, 28)
        mu = torch.full((2, 8), .4)
        logvar = torch.full((2, 8), .2)
        logits = torch.full_like(target, -.3)
        actual = v.loss_terms({'mu': mu, 'logvar': logvar, 'logits': logits}, target)
        q = torch.distributions.Normal(mu, (.5 * logvar).exp())
        prior = torch.distributions.Normal(torch.zeros_like(mu), torch.ones_like(mu))
        expected_kl = torch.distributions.kl_divergence(q, prior).sum(1).mean()
        expected_rec = -torch.distributions.Bernoulli(logits=logits).log_prob(target).flatten(1).sum(1).mean()
        self.assertTrue(torch.allclose(actual['kl_nats_per_image'], expected_kl, atol=2e-6))
        self.assertTrue(torch.allclose(actual['reconstruction_nats_per_image'], expected_rec))
        self.assertTrue(torch.allclose(actual['negative_elbo_nats_per_image'], expected_rec + expected_kl))
        with self.assertRaises(ValueError):
            v.binary_images(torch.full_like(target, .5))

    def test_synthetic_update_all_gradients_finite_without_global_rng(self):
        model = v._new_model()
        rng = torch.get_rng_state().clone()
        inputs = torch.rand((4, 1, 28, 28), generator=torch.Generator().manual_seed(901)).ge(.5).float()
        before = d._state_sha256(model.state_dict())
        loss = v.train_batch(model, torch.optim.Adam(model.parameters(), lr=.001), inputs, torch.Generator().manual_seed(902))
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertNotEqual(d._state_sha256(model.state_dict()), before)
        self.assertTrue(all(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()) and bool(parameter.grad.abs().sum() > 0) for parameter in model.parameters()))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_exact_inputs_pins_and_scope(self):
        ready = v.prepare()
        inputs = ready['inputs']
        self.assertEqual((len(inputs['training_ids']), len(inputs['validation_ids'])), (5277, 565))
        self.assertFalse(bool(torch.isin(inputs['training_ids'], inputs['validation_ids']).any()))
        self.assertEqual(tuple(inputs['batch_indices'].shape), (2400, 100))
        self.assertEqual(tuple(inputs['validation_epsilon'].shape), (565, 8))
        original = torch.load(base.OUTPUT/'declared_inputs.pt',map_location='cpu',weights_only=True)
        self.assertTrue(all(torch.equal(value,original[name]) for name,value in inputs.items()))
        self.assertTrue(bool(((inputs['training_binary'] == 0) | (inputs['training_binary'] == 1)).all()))
        with patch.object(v, 'prepare', side_effect=AssertionError('No data access before guards')):
            with self.assertRaises(ValueError):
                v.run(v.OUTPUT.parent / 'wrong')
            with patch.object(Path, 'exists', return_value=True):
                with self.assertRaises(FileExistsError):
                    v.run()
        with self.assertRaises(ValueError):
            v.load_generator('best')


@unittest.skipUnless((v.OUTPUT / 'freeze.json').is_file(), 'Await fixed-budget VAE training')
class RecordedConvVAETests(unittest.TestCase):
    def test_all21_metrics_and_both100_means_regenerate(self):
        torch.set_num_threads(4)
        ready = v.prepare()
        cache = torch.load(v.OUTPUT / 'pilot.pt', map_location='cpu', weights_only=True)
        model = v._new_model()
        for kind in ('raw', 'ema'):
            for checkpoint, metric in zip(cache[kind + '_checkpoints'], cache['report']['history']):
                model.load_state_dict(checkpoint['state'], strict=True)
                self.assertEqual(d._state_sha256(checkpoint['state']), checkpoint['state_sha256'])
                self.assertEqual(v.evaluate(model, ready['inputs']['validation_binary'], ready['inputs']['validation_epsilon']), metric[kind])
            rng = torch.get_rng_state().clone()
            with patch.object(torch.optim, 'Adam', side_effect=AssertionError('No optimizer in loader')):
                generator = v.load_generator(kind)
                self.assertTrue(torch.equal(v.generate(generator, cache['generation_noise'])['means'], cache[kind + '_samples']))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))


if __name__ == '__main__':
    unittest.main()
