"""CPU preflight only; no real-data optimization or GPU activity."""
import copy
import unittest
from unittest.mock import patch
import torch
from torch import nn
import four_wgan_gp as w


class WGANContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = w.h.cpu_runtime(); cls.runtime.__enter__()

    @classmethod
    def tearDownClass(cls): cls.runtime.__exit__(None, None, None)

    def models(self): return w.new_models()

    def test_architecture_initialization_and_rng(self):
        before = torch.get_rng_state().clone(); g, critic = self.models()
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(sum(x.numel() for x in g.parameters()), 973761)
        self.assertEqual(sum(x.numel() for x in critic.parameters()), 113505)
        again, again_d = self.models()
        self.assertEqual(w.d._state_sha256(w.d.clone_state(g)), w.d._state_sha256(w.d.clone_state(again)))
        self.assertEqual(w.d._state_sha256(w.d.clone_state(critic)), w.d._state_sha256(w.d.clone_state(again_d)))
        self.assertFalse(any(isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm, nn.Sigmoid, nn.Dropout))
                             for m in critic.modules()))
        self.assertEqual([m.num_groups for m in g.modules() if isinstance(m, nn.GroupNorm)], [8, 8, 8])
        z = torch.linspace(-1, 1, 256).reshape(2, 128)
        g.eval(); out = g(z)
        self.assertEqual(tuple(out.shape), (2, 1, 28, 28))
        torch.testing.assert_close(out[:1], g(z[:1]), rtol=2e-5, atol=2e-6)
        self.assertTrue(bool(((out >= -1) & (out <= 1)).all()))
        self.assertEqual(tuple(critic(out).shape), (2,))

    def test_gradient_penalty_scalar_oracle_and_detach(self):
        class LinearCritic(nn.Module):
            def __init__(self, value):
                super().__init__(); self.weight = nn.Parameter(torch.tensor(value))
            def forward(self, image): return self.weight * image.flatten(1).sum(1)
        critic = LinearCritic(2 / 28)
        real = torch.zeros(2, 1, 28, 28, requires_grad=True)
        fake = torch.ones_like(real, requires_grad=True)
        penalty, norms = w.gradient_penalty(critic, real, fake, torch.full((2, 1, 1, 1), .4))
        torch.testing.assert_close(norms, torch.full((2,), 2.))
        self.assertAlmostEqual(penalty.item(), 1., places=5)
        penalty.backward(); self.assertAlmostEqual(critic.weight.grad.item(), 56., places=3)
        self.assertIsNone(fake.grad); self.assertIsNone(real.grad)
        # Summing critic outputs before the input gradient must not divide norms by N.
        for batch_size in (1, 2):
            unit = LinearCritic(1 / 28)
            penalty, norms = w.gradient_penalty(unit, real[:batch_size], fake[:batch_size],
                                                torch.full((batch_size, 1, 1, 1), .4))
            torch.testing.assert_close(norms, torch.ones(batch_size))
            self.assertAlmostEqual(penalty.item(), 0., places=10)
        zero = LinearCritic(0.)
        penalty, norms = w.gradient_penalty(zero, real, fake, torch.zeros(2, 1, 1, 1))
        penalty.backward(); self.assertTrue(bool(torch.isfinite(zero.weight.grad)))
        self.assertTrue(bool(torch.isfinite(norms).all()))
        with self.assertRaises(ValueError): w.gradient_penalty(critic, real, fake, torch.ones(2, 1, 1, 1) * 2)

    def test_gradient_guard_allows_zero_rejects_missing_and_nonfinite(self):
        layer = nn.Linear(1, 1)
        for parameter in layer.parameters(): parameter.grad = torch.zeros_like(parameter)
        w._finite_gradients(layer)  # Critic output bias may have exactly zero gradient.
        layer.bias.grad = None
        with self.assertRaises(ArithmeticError): w._finite_gradients(layer)
        layer.bias.grad = torch.full_like(layer.bias, float("nan"))
        with self.assertRaises(ArithmeticError): w._finite_gradients(layer)
        layer.bias.grad = torch.full_like(layer.bias, float("inf"))
        with self.assertRaises(ArithmeticError): w._finite_gradients(layer)

    def test_critic_and_generator_optimizer_isolation(self):
        g, critic = self.models(); opt_g, opt_d = w._optimizers(g, critic)
        g.eval(); g.net[1].train(); critic.eval()
        modes = [m.training for root in (g, critic) for m in root.modules()]
        g_before, d_before = w.d.clone_state(g), w.d.clone_state(critic)
        global_before = torch.get_rng_state().clone(); rng = torch.Generator().manual_seed(43)
        rng_before = rng.get_state().clone()
        real = torch.linspace(-1, 1, 2 * 784).reshape(2, 1, 28, 28)
        result = w.train_critic(g, critic, opt_d, real, rng)
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in result.values()))
        self.assertEqual(w.d._state_sha256(g_before), w.d._state_sha256(w.d.clone_state(g)))
        self.assertNotEqual(w.d._state_sha256(d_before), w.d._state_sha256(w.d.clone_state(critic)))
        self.assertTrue(all(p.grad is None for p in g.parameters()))
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in critic.parameters()))
        self.assertFalse(torch.equal(rng_before, rng.get_state()))
        self.assertTrue(torch.equal(global_before, torch.get_rng_state()))
        self.assertEqual(modes, [m.training for root in (g, critic) for m in root.modules()])
        d_before = w.d.clone_state(critic)
        result = w.train_generator(g, critic, opt_g, rng, batch_size=2)
        self.assertTrue(torch.isfinite(torch.tensor(result["generator_loss"])))
        self.assertEqual(w.d._state_sha256(d_before), w.d._state_sha256(w.d.clone_state(critic)))
        self.assertNotEqual(w.d._state_sha256(g_before), w.d._state_sha256(w.d.clone_state(g)))
        self.assertTrue(all(p.grad is None for p in critic.parameters()))
        self.assertTrue(all(p.requires_grad for p in critic.parameters()))
        self.assertTrue(any(p.grad is not None and bool((p.grad != 0).any()) for p in g.parameters()))
        self.assertTrue(torch.equal(global_before, torch.get_rng_state()))
        self.assertEqual(modes, [m.training for root in (g, critic) for m in root.modules()])
        # Every optimizer tensor, nested sequence and model state is independently CPU portable.
        snapshot = w.h.cpu_clone({"g": opt_g.state_dict(), "d": opt_d.state_dict(), "nested": [(rng.get_state(),)]})
        def check(value):
            if isinstance(value, torch.Tensor): self.assertEqual(value.device.type, "cpu"); self.assertFalse(value.requires_grad)
            elif isinstance(value, dict):
                for item in value.values(): check(item)
            elif isinstance(value, (list, tuple)):
                for item in value: check(item)
        check(snapshot)
        saved = next(iter(snapshot["g"]["state"].values()))["exp_avg"].clone()
        next(iter(opt_g.state.values()))["exp_avg"].zero_()
        torch.testing.assert_close(next(iter(snapshot["g"]["state"].values()))["exp_avg"], saved)
        ema = copy.deepcopy(g).requires_grad_(False); state = w.d.clone_state(ema)
        w.o.update_ema(ema, g)
        for key, value in state.items(): torch.testing.assert_close(ema.state_dict()[key], value)

    def test_generation_coordinates_modes_and_immutability(self):
        g, _ = self.models(); noise = torch.linspace(-2, 2, 2 * 784).reshape(2, 1, 28, 28)
        before = noise.clone(); modes = [m.training for m in g.modules()]
        state = w.d._state_sha256(w.d.clone_state(g)); rng = torch.get_rng_state().clone()
        output = w.generate(g, noise)
        changed = noise.clone(); changed.flatten(1)[:, 128:] += 100
        torch.testing.assert_close(output, w.generate(g, changed), rtol=0, atol=0)
        self.assertTrue(torch.equal(before, noise)); self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(modes, [m.training for m in g.modules()])
        self.assertEqual(state, w.d._state_sha256(w.d.clone_state(g)))
        self.assertTrue(bool(((output >= 0) & (output <= 1)).all()))
        loaded = w._portable(w.d.clone_state(g))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        torch.testing.assert_close(output, loaded.generate(noise), rtol=0, atol=0)

    def test_actual_frozen_data_schedule_and_single_archive_load(self):
        rng = torch.get_rng_state().clone()
        with patch.object(w.d, "load_mnist", wraps=w.d.load_mnist) as read:
            ready = w.prepare(); self.assertEqual(read.call_count, 1)
            self.assertEqual(read.call_args.args[1], "train")
        inputs = ready["inputs"]
        self.assertEqual(tuple(inputs["batch_indices"].shape), (12000, 100))
        self.assertEqual(w.d._tensor_sha256(inputs["batch_indices"]), w.BATCH_SHA)
        self.assertEqual(ready["schedule_validation"], {"complete_passes": 227, "remaining_images": 2121,
                                                       "real_image_presentations": 1200000})
        self.assertEqual(ready["experiment_plan"], {"path": str(w.PLAN), "sha256": w.PINS[str(w.PLAN)]})
        self.assertEqual(ready["protected"][str(w.PLAN)],
                         "05891fbe039faa56876bf1bde5620a5814ad8154bd8d46a5d2e30b54a2dba18f")
        self.assertEqual(len(inputs["training_ids"]), 5277); self.assertEqual(len(inputs["validation_ids"]), 565)
        self.assertFalse(bool(torch.isin(inputs["training_ids"], inputs["validation_ids"]).any()))
        torch.testing.assert_close(ready["training"], ready["training_gray"] * 2 - 1, rtol=0, atol=0)
        self.assertTrue(bool(((ready["training_gray"] > 0) & (ready["training_gray"] < 1)).any()))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        w.c.verify_hashes(ready["protected"])
        modified = inputs["batch_indices"].clone(); modified[0, 0] = (modified[0, 0] + 1) % 5277
        with self.assertRaises(ValueError): w.validate_schedule(modified)

    def test_guards_before_gpu_data_or_writes(self):
        initial_output_exists = w.OUTPUT.exists()
        with patch.object(w.c, "configure_cuda", side_effect=AssertionError("GPU touched")), patch.object(w, "prepare", side_effect=AssertionError("Data touched")):
            for authorized, released in ((False, False), (True, False), (False, True)):
                with self.assertRaises(RuntimeError): w.run(authorized, released)
            with self.assertRaises(RuntimeError): w.benchmark_cuda()
        with self.assertRaises(RuntimeError): w.new_models("cuda:0")
        with patch.object(w.torch.version, "cuda", "12.8"), patch.object(torch.cuda, "device_count", side_effect=AssertionError("GPU query")):
            with self.assertRaises(RuntimeError): w.new_models()
        with self.assertRaises(ValueError): w._output_scope(w.FOLDER / "code/other")
        with patch.object(w.Path, "exists", return_value=True):
            with self.assertRaises(FileExistsError): w._output_scope(w.OUTPUT)
        with self.assertRaises(ValueError): w.load_generator("best")
        self.assertEqual(w.OUTPUT.exists(), initial_output_exists)


if __name__ == "__main__": unittest.main()
