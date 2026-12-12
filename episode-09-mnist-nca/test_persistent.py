"""Focused synthetic CPU checks for the separate persistence objective.

Run with the original CPU environment from the repository root::

    .venv/Scripts/python.exe -B -m unittest discover \
        -s episode-09-mnist-nca -p test_persistent.py -v

No data cache, accelerator, prior pilot artifact, or source pin is consulted.
"""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from torch import nn

import nca
import persistent


def cpu_rng(seed=43):
    return torch.Generator(device="cpu").manual_seed(seed)


def analytic_task():
    """One missing pixel in image zero, three in image one."""
    clean = torch.full((2, 1, 28, 28), 0.6)
    known = torch.ones_like(clean)
    positions = ((0, 10, 10), (1, 12, 12), (1, 12, 13), (1, 12, 14))
    for (image, row, col), value in zip(positions, (0.1, 0.2, 0.8, 0.5)):
        clean[image, 0, row, col] = value
        known[image, 0, row, col] = 0
    return clean, clean * known, known, positions


class LeafOutputs(nn.Module):
    """Two independent analytic outputs in one parameter, without a CA mock class."""

    def __init__(self):
        super().__init__()
        values = torch.full((2, 2, 1, 28, 28), 0.95)
        positions = analytic_task()[3]
        for index, samples in enumerate(((0.2, 0.4, 0.6, 0.8), (0.3, 0.7, 0.2, 0.9))):
            for (image, row, col), value in zip(positions, samples):
                values[index, image, 0, row, col] = value
        self.values = nn.Parameter(values)


def leaf_rollout(model, observed, known, updates, record=()):
    mid = model.values[0]
    final = mid if len(updates) == 32 else model.values[1]
    return {"output": final, "snapshots": {step: mid if step == 32 else final for step in record}}


def analytic_run(horizon=64, *, model=None, optimizer=None):
    clean, observed, known, positions = analytic_task()
    model = LeafOutputs() if model is None else model
    optimizer = torch.optim.SGD(model.parameters(), lr=0.) if optimizer is None else optimizer
    generator = cpu_rng()
    with mock.patch.object(nca, "corrupt", return_value=(observed, known)) as corrupt, \
         mock.patch.object(torch, "randint", return_value=torch.tensor([(horizon - 32) // 16])) as select, \
         mock.patch.object(nca, "draw_updates", wraps=nca.draw_updates) as draw, \
         mock.patch.object(nca, "rollout", side_effect=leaf_rollout) as rollout, \
         mock.patch.object(torch.nn.utils, "clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_) as clip:
        result = persistent.train_step(model, optimizer, clean, generator)
    return SimpleNamespace(result=result, model=model, optimizer=optimizer, clean=clean,
                           observed=observed, known=known, positions=positions,
                           generator=generator, corrupt=corrupt, select=select,
                           draw=draw, rollout=rollout, clip=clip)


class PersistentObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def assertClose(self, actual, expected, *, atol=1e-7, rtol=1e-6):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    def test_all_horizons_share_one_rollout_with_32_prefix_and_reuse_base_api(self):
        self.assertIs(persistent.nca, nca)
        self.assertEqual(persistent.CONFIG["training_steps"], [32, 48, 64])
        for horizon in (32, 48, 64):
            with self.subTest(horizon=horizon):
                run = analytic_run(horizon)
                self.assertEqual(run.result["ca_steps"], horizon)
                run.corrupt.assert_called_once_with(run.clean, run.generator)
                run.select.assert_called_once_with(3, (1,), generator=run.generator)
                run.draw.assert_called_once_with(horizon, 2, run.generator)
                run.rollout.assert_called_once()
                args, kwargs = run.rollout.call_args
                self.assertEqual(len(args), 4)
                self.assertIs(args[0], run.model)
                # The only image conditioning is the corrupted input and its mask.
                self.assertTrue(torch.equal(args[1], run.observed))
                self.assertTrue(torch.equal(args[2], run.known))
                self.assertFalse(torch.equal(args[1], run.clean))
                self.assertEqual(tuple(args[3].shape), (horizon, 2, 1, 28, 28))
                self.assertEqual(args[3].dtype, torch.bool)
                self.assertEqual(kwargs, {"record": (32,) if horizon == 32 else (32, horizon)})
                if horizon == 32:
                    self.assertEqual(run.result["consistency"], 0.)
                    self.assertEqual(run.result["mse32"], run.result["mse_final"])
                    self.assertEqual(run.result["loss"], run.result["mse32"])

    def test_objective_uses_original_mask_and_actual_total_missing_count(self):
        run = analytic_run()
        # Four missing pixels, with unequal per-image counts (one and three).
        # Known predictions are intentionally wrong (.95 versus .6), and excluded.
        self.assertEqual(int((1 - run.known).sum()), 4)
        expected = {"mse32": 0.045, "mse_final": 0.2025,
                    "consistency": 0.0675, "loss": 0.1305}
        for name, value in expected.items():
            with self.subTest(metric=name):
                self.assertAlmostEqual(run.result[name], value, delta=1e-7)
        self.assertGreater(abs(run.result["mse32"] - (0.01 + 0.17 / 3) / 2), 0.01)

    def test_consistency_detaches_only_midpoint_and_preserves_supervised_gradients(self):
        run = analytic_run()
        expected = torch.zeros_like(run.model.values)
        mid_grad = (0.025, 0.05, -0.05, 0.075)
        final_grad = (0.055, 0.14, -0.17, 0.105)
        for index, samples in enumerate((mid_grad, final_grad)):
            for (image, row, col), value in zip(run.positions, samples):
                expected[index, image, 0, row, col] = value
        # Midpoint gets its supervised gradient, with no consistency-target term.
        # Endpoint gets its supervised gradient plus .1 * consistency gradient.
        self.assertClose(run.model.values.grad, expected)
        self.assertLess(float(expected.norm()), 1.)  # Clipping cannot mask this check.
        self.assertEqual(int(torch.count_nonzero(run.model.values.grad[:, run.known.bool()])), 0)
        run.clip.assert_called_once()

    def test_real_cpu_adam_64_steps_updates_original_9104_parameter_model(self):
        model = nca.new_model()
        self.assertIsInstance(model, nca.NeuralCA)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 9104)
        clean = torch.zeros(2, 1, 28, 28)
        clean[0, 0, 8:20, 12:15] = 0.8
        clean[1, 0, 10:13, 7:20] = 0.5
        original_clean = clean.clone()
        original = {name: value.clone() for name, value in model.state_dict().items()}
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        generator = cpu_rng()
        captured = []
        original_rollout = nca.rollout

        def capture_rollout(*args, **kwargs):
            result = original_rollout(*args, **kwargs)
            captured.append((args, kwargs, result))
            return result

        with mock.patch.object(persistent, "CONFIG", {**persistent.CONFIG, "training_steps": [64, 64, 64]}), \
             mock.patch.object(nca, "rollout", side_effect=capture_rollout), \
             mock.patch.object(optimizer, "step", wraps=optimizer.step) as step, \
             mock.patch.object(torch.nn.utils, "clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_) as clip:
            metrics = persistent.train_step(model, optimizer, clean, generator)
        self.assertEqual(metrics["ca_steps"], 64)
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in metrics.values()))
        self.assertEqual(len(captured), 1)
        args, kwargs, result = captured[0]
        self.assertEqual(len(args), 4)
        self.assertEqual(kwargs, {"record": (32, 64)})
        self.assertEqual(len(args[3]), 64)
        observed, known = args[1:3]
        self.assertTrue(torch.equal(observed, clean * known))
        for output in (result["snapshots"][32], result["output"]):
            self.assertTrue(torch.equal(output[known.bool()], observed[known.bool()]))
            self.assertEqual(tuple(output.shape), (2, 1, 28, 28))
        step.assert_called_once()
        clip.assert_called_once()
        bound = clip.call_args.kwargs.get("max_norm", clip.call_args.args[1] if len(clip.call_args.args) > 1 else None)
        self.assertEqual(bound, 1.)
        self.assertTrue(clip.call_args.kwargs["error_if_nonfinite"])
        self.assertTrue(any(not torch.equal(value, original[name]) for name, value in model.state_dict().items()))
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
            self.assertTrue(bool(torch.isfinite(parameter).all()))
        for state in optimizer.state.values():
            for value in state.values():
                self.assertTrue(bool(torch.isfinite(value).all()))
        self.assertTrue(torch.equal(clean, original_clean))

    def test_damage_horizon_and_update_masks_use_only_repeatable_private_rng(self):
        clean = analytic_task()[0]
        original = clean.clone()
        before = torch.get_rng_state().clone()
        runs = []
        for _ in range(2):
            generator = cpu_rng()
            model = LeafOutputs()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.)
            with mock.patch.object(nca, "draw_updates", wraps=nca.draw_updates) as draw, \
                 mock.patch.object(nca, "rollout", side_effect=leaf_rollout) as rollout:
                result = persistent.train_step(model, optimizer, clean, generator)
            runs.append((result, generator.get_state(), draw.call_args, rollout.call_args))
        expected_rng = cpu_rng()
        observed, known = nca.corrupt(clean, expected_rng)
        horizon = (32, 48, 64)[int(torch.randint(3, (1,), generator=expected_rng))]
        updates = nca.draw_updates(horizon, 2, expected_rng)
        for result, state, draw_args, rollout_args in runs:
            self.assertEqual(result["ca_steps"], horizon)
            self.assertTrue(torch.equal(state, expected_rng.get_state()))
            self.assertFalse(torch.equal(state, cpu_rng().get_state()))
            self.assertEqual(draw_args.args[:2], (horizon, 2))
            self.assertTrue(torch.equal(rollout_args.args[1], observed))
            self.assertTrue(torch.equal(rollout_args.args[2], known))
            self.assertTrue(torch.equal(rollout_args.args[3], updates))
            self.assertEqual(rollout_args.args[3].device.type, "cpu")
        self.assertEqual(runs[0][0], runs[1][0])
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        self.assertTrue(torch.equal(clean, original))

    def test_invalid_input_fails_before_private_rng_or_optimizer_advances(self):
        model = nca.new_model()
        optimizer = torch.optim.Adam(model.parameters())
        generator = cpu_rng()
        before = generator.get_state().clone()
        with mock.patch.object(optimizer, "step", side_effect=AssertionError("Adam ran")) as step:
            with self.assertRaises((ValueError, TypeError)):
                persistent.train_step(model, optimizer, torch.zeros(2, 28, 28), generator)
            step.assert_not_called()
        self.assertTrue(torch.equal(generator.get_state(), before))
        self.assertEqual(len(optimizer.state), 0)

    def test_nonfinite_objective_is_rejected_before_adam(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                model = LeafOutputs()
                with torch.no_grad():
                    model.values[1].fill_(value)
                original = model.values.detach().clone()
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                with mock.patch.object(optimizer, "step", side_effect=AssertionError("Adam ran")) as step:
                    with self.assertRaises(FloatingPointError):
                        analytic_run(model=model, optimizer=optimizer)
                    step.assert_not_called()
                self.assertEqual(len(optimizer.state), 0)
                self.assertIsNone(model.values.grad)
                torch.testing.assert_close(model.values.detach(), original, atol=0, rtol=0, equal_nan=True)

    def test_nonfinite_or_missing_gradients_are_rejected_before_adam(self):
        for failure in ("nonfinite", "missing"):
            with self.subTest(failure=failure), ExitStack() as stack:
                model = LeafOutputs()
                if failure == "nonfinite":
                    handle = model.values.register_hook(lambda grad: torch.full_like(grad, float("nan")))
                    stack.callback(handle.remove)
                else:
                    model.register_parameter("unused", nn.Parameter(torch.tensor(0.1)))
                original = {name: value.clone() for name, value in model.state_dict().items()}
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                step = stack.enter_context(mock.patch.object(optimizer, "step", side_effect=AssertionError("Adam ran")))
                with self.assertRaises(FloatingPointError):
                    analytic_run(model=model, optimizer=optimizer)
                step.assert_not_called()
                self.assertEqual(len(optimizer.state), 0)
                for name, value in model.state_dict().items():
                    self.assertTrue(torch.equal(value, original[name]))


if __name__ == "__main__":
    unittest.main()
