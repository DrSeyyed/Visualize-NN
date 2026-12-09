"""CPU-only contracts. Never launches the real trial or queries reserved CUDA."""
import copy
import importlib.util
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import four_otcfm as f


SOLVER_READY = importlib.util.find_spec("four_ot_assignment") is not None


class AffineField(nn.Module):
    def __init__(self, slope=0., bias=0., time_slope=0.):
        super().__init__()
        self.slope = nn.Parameter(torch.tensor(slope, dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(bias, dtype=torch.float32))
        self.time_slope = time_slope
        self.child = nn.Identity()
        self.calls = []

    def forward(self, x, t):
        self.calls.append((len(x), t[0].item()))
        return self.child(self.slope * x + self.bias + self.time_slope * t[:, None, None, None])


def images(count=3):
    return torch.linspace(-1, 1, count * 784, dtype=torch.float32).reshape(count, 1, 28, 28)


class CFMContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.version.cuda is not None:
            raise unittest.SkipTest("Use existing CPU-only interpreter;no GPU release in this suite.")
        cls.runtime = f.h.cpu_runtime()
        cls.runtime.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.runtime.__exit__(None, None, None)

    def test_exact_architecture_same_initialization_rng_and_continuous_embedding(self):
        rng = torch.get_rng_state().clone()
        control, treatment = f.new_models()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(sum(p.numel() for p in control.parameters()), 157585)
        self.assertIsInstance(control, f.r.ResidualUNet)
        state = f.d.clone_state(control)
        self.assertEqual(f.d._state_sha256(state), f.d._state_sha256(f.d.clone_state(treatment)))
        self.assertTrue(all(a.data_ptr() != b.data_ptr() for a, b in zip(control.parameters(), treatment.parameters())))
        with f.h.isolated_rng(42):
            parent = f.r.ResidualUNet()
        for key, value in parent.state_dict().items():
            torch.testing.assert_close(value, state[key], rtol=0, atol=0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        x, t = images(2), torch.tensor([.123456, 1.], dtype=torch.float32)
        captured = []
        hook = control.time_mlp.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().clone()))
        try:
            with patch.object(f.d, "_images", side_effect=AssertionError("diffusion image validator")), \
                 patch.object(f.d, "_times", side_effect=AssertionError("integer time validator")), \
                 patch.object(f.d, "SCHEDULE", None):
                features = control.forward_features(x, t)
                velocity = control(x, t)
        finally:
            hook.remove()
        frequencies = torch.exp(-math.log(10000) * torch.arange(16, dtype=torch.float32) / 16)
        angles = (199 * t[:, None]) * frequencies[None, :]
        torch.testing.assert_close(captured[0], torch.cat((angles.cos(), angles.sin()), 1), rtol=0, atol=0)
        torch.testing.assert_close(velocity, features["velocity"], rtol=0, atol=0)
        self.assertTrue(torch.equal(velocity, torch.zeros_like(x)))
        self.assertNotIn("noise_pred", features)
        self.assertNotIn("v_pred", features)
        for invalid in (t.long(), t.double(), t[:, None], torch.tensor([-.1, 1.]), torch.tensor([0., float("nan")])):
            with self.assertRaises(ValueError):
                control(x, invalid)
        with self.assertRaises(ValueError):
            control(x.double(), t)

    def test_sigma_zero_path_endpoints_and_velocity_sign(self):
        x0, x1 = images(3) * 2, images(3).flip(0)
        for time_value, expected in ((0., x0), (1., x1), (.25, .75 * x0 + .25 * x1)):
            path, target = f.flow_path(x0, x1, torch.full((3,), time_value))
            torch.testing.assert_close(path, expected, rtol=0, atol=0)
            torch.testing.assert_close(target, x1 - x0, rtol=0, atol=0)
        path, _ = f.flow_path(x0, x1, torch.full((3,), .4))
        later, _ = f.flow_path(x0, x1, torch.full((3,), .401))
        torch.testing.assert_close((later - path) / .001, x1 - x0, rtol=1e-3, atol=3e-4)

    def test_cost_detach_float64_and_certificate_tamper_rejection(self):
        a, b = images(3).requires_grad_(), images(3).flip(0).requires_grad_()
        cost = f.squared_cost(a, b)
        oracle = (a.detach().double()[:, None] - b.detach().double()[None, :]).square().flatten(2).sum(2).numpy()
        np.testing.assert_allclose(cost, oracle, rtol=1e-13, atol=1e-10)
        self.assertEqual(cost.dtype, np.float64)
        self.assertIsNone(a.grad); self.assertIsNone(b.grad)
        cost = np.array([[4., 1., 3.], [2., 0., 5.], [3., 2., 2.]])
        certificate = {"permutation": np.array([1, 0, 2]), "row_potential": np.array([3., 2., 2.]),
                       "column_potential": np.array([0., -2., 0.]), "primal_cost": 5., "dual_cost": 5.,
                       "max_dual_violation": 0.}
        checked = f.verify_assignment(cost, certificate)
        self.assertEqual(checked["primal_cost"], 5.)
        self.assertTrue(torch.equal(checked["permutation"], torch.tensor([1, 0, 2])))
        for key, value in (("permutation", np.array([1, 1, 2])), ("permutation", np.array([1., 0., 2.])),
                           ("permutation", np.array([0, 1, 2])), ("row_potential", np.array([99., 2., 2.])),
                           ("primal_cost", 6.), ("dual_cost", 4.), ("max_dual_violation", 1.)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                f.verify_assignment(cost, {**certificate, key: value})

    @unittest.skipUnless(SOLVER_READY, "Assignment module is owned by the solver agent.")
    def test_pairing_preserves_every_occurrence_including_duplicate_values(self):
        noise = images(100).flip(0)
        real = images(100)
        real[49] = real[50]  # Distinct occurrence indices with identical pixels.
        before = real.clone()
        paired = f.pair_batch(noise, real, "otcfm")
        self.assertTrue(torch.equal(paired["permutation"].sort().values, torch.arange(100)))
        self.assertTrue(torch.equal(paired["real"], real[paired["permutation"]]))
        self.assertTrue(torch.equal(before, real))
        independent = f.pair_batch(noise, real, "icfm")
        self.assertTrue(torch.equal(independent["permutation"], torch.arange(100)))
        self.assertLessEqual(paired["pairing_cost_mean"], independent["pairing_cost_mean"] + 1e-10)

    def test_private_noise_then_time_stream_and_one_synthetic_update(self):
        global_rng = torch.get_rng_state().clone()
        a, b = torch.Generator().manual_seed(43), torch.Generator().manual_seed(43)
        noise, times = f.draw_training(a, 4)
        expected_noise = torch.randn((4, 1, 28, 28), generator=b)
        expected_times = torch.rand(4, generator=b)
        torch.testing.assert_close(noise, expected_noise, rtol=0, atol=0)
        torch.testing.assert_close(times, expected_times, rtol=0, atol=0)
        self.assertTrue(torch.equal(a.get_state(), b.get_state()))
        model = AffineField()
        model.eval(); model.child.train()
        modes = [m.training for m in model.modules()]
        optimizer = f.new_optimizer(model)
        self.assertEqual(optimizer.defaults["betas"], (.9, .999))
        self.assertEqual(optimizer.defaults["eps"], 1e-8)
        self.assertEqual(optimizer.defaults["weight_decay"], 0.)
        state = f.d._state_sha256(f.d.clone_state(model))
        result = f.train_batch(model, optimizer, images(4), torch.Generator().manual_seed(43), "icfm")
        self.assertAlmostEqual(result["velocity_mse"], (images(4) - expected_noise).square().mean().item())
        self.assertNotEqual(state, f.d._state_sha256(f.d.clone_state(model)))
        self.assertEqual(modes, [m.training for m in model.modules()])
        self.assertTrue(torch.equal(global_rng, torch.get_rng_state()))
        snapshot = f.h.cpu_clone(optimizer.state_dict())
        for value in snapshot["state"].values():
            for tensor in value.values():
                self.assertEqual(tensor.device.type, "cpu")
                self.assertFalse(tensor.requires_grad)
        self.assertEqual(f.w.o.learning_rate(1200), .001)
        self.assertAlmostEqual(f.w.o.learning_rate(2400), 1e-5)

    def test_residual_synthetic_backward_all_gradients_and_cpu_optimizer_snapshot(self):
        model, untouched = f.new_models()
        untouched_hash = f.d._state_sha256(f.d.clone_state(untouched))
        model.eval(); model.encoder14.train()
        modes = [module.training for module in model.modules()]
        rng = torch.get_rng_state().clone()
        optimizer = f.new_optimizer(model)
        result = f.train_batch(model, optimizer, images(2), torch.Generator().manual_seed(43), "icfm")
        self.assertTrue(math.isfinite(result["velocity_mse"]))
        f._finite_gradients(model)
        self.assertTrue(any(bool((parameter.grad != 0).any()) for parameter in model.parameters()))
        self.assertTrue(any(bool((parameter.grad == 0).all()) for parameter in model.parameters()))
        self.assertEqual(modes, [module.training for module in model.modules()])
        self.assertEqual(untouched_hash, f.d._state_sha256(f.d.clone_state(untouched)))
        snapshot = f.h.cpu_clone(optimizer.state_dict())
        for value in snapshot["state"].values():
            for tensor in value.values():
                self.assertEqual(tensor.device.type, "cpu")
                self.assertFalse(tensor.requires_grad)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_loader_verified_cache_returns_cpu_eval_and_rejects_tampering(self):
        raw, _ = f.new_models()
        state = f.d.clone_state(raw)
        state_hash = f.d._state_sha256(state)
        steps = list(range(0, 2401, 120))
        bank = [{"step": step, "state": state, "state_sha256": state_hash} for step in steps]
        tensor = images(2)
        source = {"sources_sha256": {}, "config_sha256": "config", "source_fingerprint": "source"}
        plan = {"path": str(f.PLAN), "sha256": "p" * 64}
        freeze = {**source, "variant": "otcfm", "pilot_sha256": "f" * 64, "metrics_sha256": "f" * 64,
                  "final_state_sha256": {"raw": state_hash, "ema": state_hash}, "experiment_plan": plan}
        report = {"config": f.CONFIG, "variant": "otcfm", "protected_assets_unchanged": {},
                  "history": [{"step": step} for step in steps], "input_sha256": {}, "experiment_plan": plan}
        cache = {"report": report, "raw_checkpoints": bank, "ema_checkpoints": bank}
        for kind in ("raw", "ema"):
            for suffix in ("samples", "terminal"):
                cache[kind + "_" + suffix] = tensor
                report[kind + "_" + suffix + "_sha256"] = f.d._tensor_sha256(tensor)
        rng = torch.get_rng_state().clone()
        with patch.object(f.Path, "read_text", return_value=json.dumps(freeze)), \
             patch.object(f, "fingerprint", return_value=source), patch.object(f, "_sha", return_value="f" * 64), \
             patch.object(torch, "load", return_value=cache), patch.object(f.w.c, "verify_hashes") as verify, \
             patch.object(f, "train_batch", side_effect=AssertionError("No automatic training")), \
             patch.object(torch.cuda, "device_count", side_effect=AssertionError("No CUDA queries")), \
             patch.object(torch.cuda, "is_available", side_effect=AssertionError("No CUDA queries")):
            loaded = f.load_generator("otcfm", "ema")
            verify.assert_called_once_with({})
            self.assertFalse(loaded.training)
            self.assertTrue(all(p.device.type == "cpu" and not p.requires_grad for p in loaded.parameters()))
            self.assertEqual(f.d._state_sha256(loaded.state_dict()), state_hash)
            report["raw_terminal_sha256"] = "changed"
            with self.assertRaises(ValueError):
                f.load_generator()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    @unittest.skipUnless(SOLVER_READY, "Assignment module is owned by the solver agent.")
    def test_paired_update_streams_identical_and_ema_independent(self):
        a, b = AffineField(), AffineField()
        ra, rb = torch.Generator().manual_seed(43), torch.Generator().manual_seed(43)
        results = []
        for variant, model, rng in (("icfm", a, ra), ("otcfm", b, rb)):
            results.append(f.train_batch(model, f.new_optimizer(model), images(4), rng, variant))
        self.assertEqual(results[0]["noise_sha256"], results[1]["noise_sha256"])
        self.assertEqual(results[0]["t_sha256"], results[1]["t_sha256"])
        self.assertTrue(torch.equal(ra.get_state(), rb.get_state()))
        ema = copy.deepcopy(a).requires_grad_(False)
        before = f.d.clone_state(ema)
        with torch.no_grad():
            a.bias.add_(1)
        f.w.o.update_ema(ema, a)
        torch.testing.assert_close(ema.bias, before["bias"] + .005)
        self.assertNotEqual(ema.bias.data_ptr(), a.bias.data_ptr())

    def test_gradient_guard_zero_missing_nonfinite_and_pre_adam(self):
        model = AffineField()
        for parameter in model.parameters():
            parameter.grad = torch.zeros_like(parameter)
        f._finite_gradients(model)
        for value in (None, torch.tensor(float("nan")), torch.tensor(float("inf"))):
            model.bias.grad = value
            with self.assertRaises(ArithmeticError):
                f._finite_gradients(model)
        model = AffineField()
        model.bias.register_hook(lambda gradient: torch.full_like(gradient, float("inf")))
        model.eval(); model.child.train()
        modes = [m.training for m in model.modules()]
        optimizer = f.new_optimizer(model)
        with patch.object(optimizer, "step", side_effect=AssertionError("Adam ran")):
            with self.assertRaises(ArithmeticError):
                f.train_batch(model, optimizer, images(), torch.Generator().manual_seed(43), "icfm")
        self.assertEqual(modes, [m.training for m in model.modules()])

    def test_heun_time_endpoints_raw_terminal_and_state_noise_rng_modes(self):
        model = AffineField(bias=.25, time_slope=2.)
        model.train(); model.child.eval()
        modes = [m.training for m in model.modules()]
        flags = [p.requires_grad for p in model.parameters()]
        noise = images(2) * 2
        original, rng = noise.clone(), torch.get_rng_state().clone()
        state = f.d._state_sha256(f.d.clone_state(model))
        bank = f.generate(model, noise)
        self.assertEqual(set(bank), {"samples", "terminal", "steps", "nfe"})
        self.assertEqual((bank["steps"], bank["nfe"]), (64, 128))
        self.assertEqual(len(model.calls), 128)
        self.assertEqual(model.calls[0], (100, 0.))
        self.assertEqual(model.calls[-1], (100, 1.))
        self.assertEqual([t for _, t in model.calls], [v for i in range(64) for v in (i / 64, (i + 1) / 64)])
        torch.testing.assert_close(bank["terminal"], noise + 1.25, rtol=1e-6, atol=3e-6)
        torch.testing.assert_close(bank["samples"], (bank["terminal"].clamp(-1, 1) + 1) / 2, rtol=0, atol=0)
        self.assertGreater(bank["terminal"].max().item(), 1.)
        self.assertGreater(f.terminal_diagnostics(bank["terminal"])["outside_fraction"], 0.)
        self.assertTrue(torch.equal(original, noise))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(state, f.d._state_sha256(f.d.clone_state(model)))
        self.assertEqual(modes, [m.training for m in model.modules()])
        self.assertEqual(flags, [p.requires_grad for p in model.parameters()])
        for key in ("samples", "terminal"):
            self.assertEqual(bank[key].device.type, "cpu")
            self.assertEqual(bank[key].dtype, torch.float32)
            self.assertFalse(bank[key].requires_grad)
        with self.assertRaises(ValueError):
            f.generate(model, noise, steps=32)

    def test_linear_field_heun_oracle_chunk_repeat_and_padding(self):
        noise = images(100) * 2
        model = AffineField(.5, .25)
        bank = f.generate(model, noise)
        growth = (1 + .5 / 64 + .5 * (.5 / 64) ** 2) ** 64
        torch.testing.assert_close(bank["terminal"], (noise + .5) * growth - .5, rtol=4e-6, atol=6e-6)
        doubled = f.generate(model, noise.repeat(2, 1, 1, 1))
        torch.testing.assert_close(doubled["terminal"][:100], bank["terminal"], rtol=0, atol=0)
        torch.testing.assert_close(doubled["terminal"][100:], bank["terminal"], rtol=0, atol=0)
        torch.testing.assert_close(f.generate(model, noise[:1])["terminal"], bank["terminal"][:1], rtol=0, atol=0)

    @unittest.skipUnless(SOLVER_READY, "Assignment module is owned by the solver agent.")
    def test_validation_one_full565_assignment_and_sample_weighted_tasks(self):
        real = images(565)
        rng = torch.get_rng_state().clone()
        with patch.object(f, "optimal_assignment", wraps=f.optimal_assignment) as assignment:
            tasks, certificate = f.fixed_validation(real)
        self.assertEqual(assignment.call_count, 1)
        self.assertEqual(assignment.call_args.args[0].shape[0], 565)
        self.assertEqual(assignment.call_args.args[1].shape[0], 565)
        self.assertLessEqual(abs(certificate["duality_gap"]), 1e-5)
        self.assertTrue(torch.equal(tasks["validation_otcfm_permutation"].sort().values, torch.arange(565)))
        expected_noise, expected_t = f.draw_training(torch.Generator().manual_seed(44), 565)
        torch.testing.assert_close(tasks["validation_noise"], expected_noise, rtol=0, atol=0)
        torch.testing.assert_close(tasks["validation_t"], expected_t, rtol=0, atol=0)
        model = AffineField(.3, -.2)
        model.eval(); model.child.train()
        modes = [m.training for m in model.modules()]
        before = f._input_hashes(tasks)
        for chunk in (100, 173):
            scores = f.evaluate(model, tasks, chunk_size=chunk)
            for variant, key in zip(f.VARIANTS, f.CONFIG["validation_tasks"], strict=True):
                error = model(tasks[f"validation_{variant}_x"], expected_t) - tasks[f"validation_{variant}_target"]
                self.assertAlmostEqual(scores[key], error.double().square().mean().item(), places=12)
        self.assertEqual(modes, [m.training for m in model.modules()])
        self.assertEqual(before, f._input_hashes(tasks))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_portable_loading_never_seeds_or_queries_cuda(self):
        raw, _ = f.new_models()
        state = f.d.clone_state(raw)
        rng = torch.get_rng_state().clone()
        with patch.object(torch.version, "cuda", "12.8"), \
             patch.object(torch.cuda, "device_count", side_effect=AssertionError("GPU query")), \
             patch.object(torch.cuda, "is_available", side_effect=AssertionError("GPU query")), \
             patch.object(torch, "manual_seed", side_effect=AssertionError("Global seed")):
            loaded = f._portable(state)
        self.assertEqual(f._device(loaded).type, "cpu")
        self.assertTrue(all(not m.training for m in loaded.modules()))
        self.assertTrue(all(not p.requires_grad for p in loaded.parameters()))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(f.d._state_sha256(state), f.d._state_sha256(f.d.clone_state(loaded)))

    def test_guards_before_gpu_queries_data_output_and_optimizer(self):
        exists = f.OUTPUT.exists()
        with patch.object(torch.cuda, "device_count", side_effect=AssertionError("GPU enumeration")), \
             patch.object(torch.cuda, "is_available", side_effect=AssertionError("GPU availability")), \
             patch.object(torch.cuda, "synchronize", side_effect=AssertionError("GPU sync")), \
             patch.object(f, "prepare", side_effect=AssertionError("Data read")):
            for authorized, released in ((False, False), (True, False), (False, True)):
                with self.assertRaises(RuntimeError):
                    f.run(authorized, released)
            with self.assertRaises(RuntimeError):
                f.benchmark_cuda()
            with self.assertRaises(RuntimeError):
                f.new_models("cuda:0")
            with patch.object(torch.version, "cuda", "12.8"):
                with self.assertRaises(RuntimeError):
                    f.new_models()
                with self.assertRaises(RuntimeError):
                    f.cpu_preflight()
            with patch.object(f, "_device", return_value=torch.device("cuda:0")):
                model = AffineField()
                with self.assertRaises(RuntimeError):
                    f.generate(model, images())
                with self.assertRaises(RuntimeError):
                    f.evaluate(model, {})
                with self.assertRaises(RuntimeError):
                    f.train_batch(model, f.new_optimizer(model), images(), torch.Generator(), "icfm")
        with self.assertRaises(ValueError):
            f._output_scope(f.FOLDER / "code/other")
        with patch.object(f.Path, "exists", return_value=True):
            with self.assertRaises(FileExistsError):
                f._output_scope(f.OUTPUT)
        with self.assertRaises(ValueError):
            f.load_generator("best")
        with self.assertRaises(ValueError):
            f.load_generator("otcfm", "best")
        self.assertEqual(exists, f.OUTPUT.exists())

    @unittest.skipUnless(SOLVER_READY, "Assignment module is owned by the solver agent.")
    def test_actual_cpu_data_parent_provenance_and_fixed_inputs_no_rng_mutation(self):
        rng = torch.get_rng_state().clone()
        exists = f.OUTPUT.exists()
        with patch.object(f.d, "load_mnist", wraps=f.d.load_mnist) as read:
            ready = f.prepare()
        self.assertEqual(read.call_count, 1)
        self.assertEqual(read.call_args.args[1], "train")
        self.assertEqual(len(ready["training"]), 5277)
        self.assertEqual(len(ready["validation"]), 565)
        inputs = ready["inputs"]
        self.assertEqual(tuple(inputs["batch_indices"].shape), (2400, 100))
        parent = torch.load(f.w.c.CPU_REFERENCE / "declared_inputs.pt", map_location="cpu", weights_only=True)
        for name in ("training_ids", "validation_ids", "batch_indices", "generation_noise"):
            torch.testing.assert_close(inputs[name], parent[name], rtol=0, atol=0)
        self.assertTrue(bool(((ready["training"] > -1) & (ready["training"] < 1)).any()))
        for variant in f.VARIANTS:
            permutation = inputs[f"validation_{variant}_permutation"]
            x, target = f.flow_path(inputs["validation_noise"], ready["validation"][permutation], inputs["validation_t"])
            torch.testing.assert_close(x, inputs[f"validation_{variant}_x"], rtol=0, atol=0)
            torch.testing.assert_close(target, inputs[f"validation_{variant}_target"], rtol=0, atol=0)
        self.assertGreaterEqual(len(ready["protected"]), 145)
        self.assertEqual(ready["input_sha256"], f._input_hashes(inputs))
        f.w.c.verify_hashes(ready["protected"])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(exists, f.OUTPUT.exists())


if __name__ == "__main__":
    unittest.main()
