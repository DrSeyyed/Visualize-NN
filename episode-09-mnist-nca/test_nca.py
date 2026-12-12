"""Synthetic CPU contract checks for the standalone MNIST neural CA.

Run from the repository root with the original CPU environment::

    .venv/Scripts/python.exe -B -m unittest discover \
        -s episode-09-mnist-nca -p test_nca.py -v

Only torch and the standard library are needed. No datasets, accelerator calls,
training artifacts, source hashes, or imports from previous episodes are used.
"""

from __future__ import annotations

from contextlib import ExitStack
import unittest
from unittest import mock

import torch
from torch import nn
from torch.nn import functional as F

import nca


def cpu_rng(seed=101):
    return torch.Generator(device="cpu").manual_seed(seed)


def random_tensor(shape, seed=103):
    return torch.rand(shape, generator=cpu_rng(seed), device="cpu")


def synthetic_images(count=5):
    """Different, entirely synthetic stroke images; no MNIST cache access."""
    clean = torch.zeros(count, 1, 28, 28, dtype=torch.float32)
    for index in range(count):
        row = 7 + index % 9
        col = 8 + (3 * index) % 10
        clean[index, 0, row:row + 8, col:col + 2] = 0.3 + 0.06 * index
        clean[index, 0, row + 5:row + 7, col:col + 7] = 0.8
    return clean.clamp(0, 1)


def task(count=5):
    clean = synthetic_images(count)
    observed, known = nca.corrupt(clean, cpu_rng(107))
    return clean, observed, known


def convolutions(model):
    return [module for module in model.modules() if isinstance(module, nn.Conv2d)]


def active_model():
    model = nca.new_model()
    head = convolutions(model)[-1]
    with torch.no_grad():
        head.weight.copy_(0.12 * (random_tensor(head.weight.shape, 109) - 0.5))
        head.bias.copy_(torch.linspace(-0.1, 0.2, 16))
        head.bias[0] = 0.5  # Keep the synthetic intensity trajectory inside the clip.
    return model


def bias_model():
    model = nca.new_model()
    with torch.no_grad():
        convolutions(model)[-1].weight.zero_()
        convolutions(model)[-1].bias.copy_(torch.linspace(0.2, 1.7, 16))
    return model


class CPUCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def assertClose(self, actual, expected, *, atol=1e-7, rtol=1e-6):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    def assertUnchanged(self, actual, expected):
        self.assertTrue(torch.equal(actual, expected))


class ArchitectureTests(CPUCase):
    def test_exact_dynamic_state_and_trainable_parameter_budget(self):
        model = nca.new_model()
        self.assertIsInstance(model, nca.NeuralCA)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 9104)
        layers = convolutions(model)
        self.assertEqual(len(layers), 2)
        self.assertEqual([(c.in_channels, c.out_channels) for c in layers], [(54, 128), (128, 16)])
        self.assertEqual(sum(isinstance(module, nn.ReLU) for module in model.modules()), 1)
        for layer in layers:
            self.assertEqual(layer.kernel_size, (1, 1))
            self.assertEqual(layer.stride, (1, 1))
            self.assertEqual(layer.padding, (0, 0))
            self.assertEqual(layer.groups, 1)
        self.assertTrue(all(p.device.type == "cpu" for p in model.parameters()))

    def test_perception_is_fixed_identity_and_normalized_sobel_for_all_18_planes(self):
        model = nca.new_model()
        buffers = list(model.buffers())
        self.assertEqual(sum(value.numel() for value in buffers), 486)
        self.assertEqual(len(buffers), 1)
        kernel = buffers[0]
        self.assertEqual(tuple(kernel.shape), (54, 1, 3, 3))
        self.assertFalse(kernel.requires_grad)
        identity = torch.tensor([[0., 0., 0.], [0., 1., 0.], [0., 0., 0.]])
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8
        expected = torch.stack((identity, sobel_x, sobel_x.T)).repeat(18, 1, 1).unsqueeze(1)
        self.assertUnchanged(kernel, expected)
        self.assertTrue(all(value.device.type == "cpu" for value in buffers))

    def test_constructor_is_seed_42_repeatable_without_global_or_cuda_rng_calls(self):
        before = torch.get_rng_state().clone()
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(torch, "manual_seed", side_effect=AssertionError("global seed")))
            for name in ("is_available", "is_initialized", "device_count", "init", "_lazy_init",
                         "manual_seed", "manual_seed_all", "get_rng_state", "get_rng_state_all",
                         "set_rng_state", "set_rng_state_all"):
                stack.enter_context(mock.patch.object(torch.cuda, name, side_effect=AssertionError(name)))
            first = nca.new_model()
            second = nca.new_model()
        self.assertUnchanged(torch.get_rng_state(), before)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(cpu_rng(42).get_state())
            expected = nca.NeuralCA()
        for name, value in first.state_dict().items():
            self.assertUnchanged(value, second.state_dict()[name])
            self.assertUnchanged(value, expected.state_dict()[name])
        self.assertUnchanged(torch.get_rng_state(), before)

    def test_zero_head_makes_initial_rollout_an_exact_identity(self):
        _, observed, known = task(3)
        model = nca.new_model()
        head = convolutions(model)[-1]
        self.assertEqual(int(torch.count_nonzero(head.weight)), 0)
        self.assertEqual(int(torch.count_nonzero(head.bias)), 0)
        initial = nca.initialize(observed, known)
        updates = nca.draw_updates(32, 3, cpu_rng(113))
        result = nca.rollout(model, observed, known, updates)
        self.assertUnchanged(result["state"], initial)
        self.assertUnchanged(result["output"], observed)

    def test_perception_reads_dynamic_state_observed_and_known_separately(self):
        _, observed, known = task(2)
        model = nca.new_model()
        state = nca.initialize(observed, known)
        state[:, 1:] = random_tensor(state[:, 1:].shape, 127)
        captured = []
        handle = convolutions(model)[0].register_forward_pre_hook(
            lambda module, args: captured.append(args[0].detach().clone()))
        try:
            model._step(state, observed, known, torch.ones(2, 1, 28, 28, dtype=torch.bool))
        finally:
            handle.remove()
        planes = torch.cat((state, observed, known), dim=1)
        expected = F.conv2d(planes, next(model.buffers()), padding=1, groups=18)
        self.assertEqual(len(captured), 1)
        self.assertClose(captured[0], expected)


class StateAndRolloutTests(CPUCase):
    def test_hard_clip_keeps_boundary_derivative_for_learning_from_zero(self):
        values = torch.tensor([-0.1, 0., 0.1, 1., 1.1], requires_grad=True)
        clipped = nca.clip_pixels(values)
        self.assertUnchanged(clipped, torch.tensor([0., 0., 0.1, 1., 1.]))
        clipped.sum().backward()
        self.assertUnchanged(values.grad, torch.tensor([0., 1., 1., 1., 0.]))

    def test_initialize_has_intensity_and_15_zero_hidden_planes_without_mutation(self):
        _, observed, known = task(3)
        before = (observed.clone(), known.clone())
        state = nca.initialize(observed, known)
        self.assertEqual(tuple(state.shape), (3, 16, 28, 28))
        self.assertEqual(state.dtype, torch.float32)
        self.assertUnchanged(state[:, :1], observed)
        self.assertEqual(int(torch.count_nonzero(state[:, 1:])), 0)
        state.fill_(0.37)
        self.assertUnchanged(observed, before[0])
        self.assertUnchanged(known, before[1])

    def test_step_residual_tanh_scale_stochastic_mask_clamp_and_exact_anchors(self):
        _, observed, known = task(2)
        model = bias_model()
        state = nca.initialize(observed, known)
        state[:, 1:] = 2 * random_tensor(state[:, 1:].shape, 131) - 1
        state[:, :1] = torch.where(known.bool(), observed, torch.full_like(observed, 0.99))
        before = state.clone()
        update = nca.draw_updates(1, 2, cpu_rng(137))[0]
        delta = torch.linspace(0.2, 1.7, 16).reshape(1, 16, 1, 1)
        expected = before + 0.1 * delta.tanh() * update
        expected[:, :1] = torch.where(known.bool(), observed, expected[:, :1].clamp(0, 1))
        actual = model._step(state, observed, known, update)
        self.assertClose(actual, expected)
        self.assertUnchanged(actual[:, :1][known.bool()], observed[known.bool()])
        self.assertUnchanged(actual[:, 1:][~update.expand(-1, 15, -1, -1)],
                             state[:, 1:][~update.expand(-1, 15, -1, -1)])
        self.assertUnchanged(state, before)

    def test_false_update_mask_preserves_all_dynamic_state(self):
        _, observed, known = task(2)
        model = active_model()
        state = nca.initialize(observed, known)
        state[:, 1:] = random_tensor(state[:, 1:].shape, 139)
        result = model._step(state, observed, known, torch.zeros(2, 1, 28, 28, dtype=torch.bool))
        self.assertUnchanged(result, state)

    def test_known_black_pixel_is_anchored_while_missing_black_pixel_can_change(self):
        observed = torch.zeros(1, 1, 28, 28)
        known = torch.ones_like(observed)
        known[:, :, 10:18, 10:18] = 0
        model = bias_model()
        updates = torch.ones(4, 1, 1, 28, 28, dtype=torch.bool)
        result = nca.rollout(model, observed, known, updates)
        self.assertEqual(float(result["output"][0, 0, 0, 0].detach()), 0.)
        self.assertGreater(float(result["output"][0, 0, 14, 14].detach()), 0.)
        self.assertUnchanged(result["output"][known.bool()], observed[known.bool()])

    def test_one_step_has_only_a_local_3_by_3_receptive_field(self):
        model = active_model()
        observed = torch.zeros(1, 1, 28, 28)
        known = torch.zeros_like(observed)
        state = torch.full((1, 16, 28, 28), 0.3)
        changed = state.clone()
        changed[0, 5, 14, 14] += 0.7
        update = torch.ones(1, 1, 28, 28, dtype=torch.bool)
        difference = model._step(changed, observed, known, update) - model._step(state, observed, known, update)
        outside = torch.ones(28, 28, dtype=torch.bool)
        outside[13:16, 13:16] = False
        self.assertEqual(int(torch.count_nonzero(difference[:, :, outside])), 0)
        neighbors = difference[:, :, 13:16, 13:16].clone()
        neighbors[:, :, 1, 1] = 0
        self.assertGreater(int(torch.count_nonzero(neighbors)), 0)

    def test_snapshots_at_0_4_8_16_32_64_match_independent_prefix_rollouts(self):
        _, observed, known = task(2)
        model = bias_model()
        updates = nca.draw_updates(64, 2, cpu_rng(149))
        steps = (0, 4, 8, 16, 32, 64)
        before = (observed.clone(), known.clone(), updates.clone())
        result = nca.rollout(model, observed, known, updates, record=steps)
        self.assertEqual(set(result["snapshots"]), set(steps))
        self.assertEqual(tuple(result["output"].shape), (2, 1, 28, 28))
        self.assertEqual(tuple(result["state"].shape), (2, 16, 28, 28))
        for step in steps:
            with self.subTest(step=step):
                reference = (observed if step == 0 else
                             nca.rollout(model, observed, known, updates[:step])["output"])
                snapshot = result["snapshots"][step]
                self.assertEqual(tuple(snapshot.shape), (2, 1, 28, 28))
                self.assertClose(snapshot, reference)
                self.assertUnchanged(snapshot[known.bool()], observed[known.bool()])
        self.assertUnchanged(result["snapshots"][0], observed)
        self.assertClose(result["snapshots"][64], result["output"])
        self.assertTrue(bool(torch.isfinite(result["state"]).all()))
        self.assertTrue(bool(((result["output"] >= 0) & (result["output"] <= 1)).all()))
        for actual, original in zip((observed, known, updates), before):
            self.assertUnchanged(actual, original)

    def test_snapshots_are_optional_and_snapshot_zero_does_not_alias_final_state(self):
        _, observed, known = task(1)
        model = active_model()
        updates = torch.ones(4, 1, 1, 28, 28, dtype=torch.bool)
        self.assertEqual(nca.rollout(model, observed, known, updates)["snapshots"], {})
        result = nca.rollout(model, observed, known, updates, record=(0,))
        self.assertUnchanged(result["snapshots"][0], observed)
        with torch.no_grad():
            result["state"].fill_(0.37)
        self.assertUnchanged(result["snapshots"][0], observed)

    def test_rollout_checks_observation_values_once_outside_the_update_loop(self):
        _, observed, known = task(1)
        model = nca.new_model()
        updates = nca.draw_updates(8, 1, cpu_rng(150))
        original_isfinite = torch.isfinite
        checked = []

        def track_checks(value, *args, **kwargs):
            if value is observed or value is known:
                checked.append(value)
            return original_isfinite(value, *args, **kwargs)

        with mock.patch.object(torch, "isfinite", side_effect=track_checks):
            nca.rollout(model, observed, known, updates)
        self.assertEqual(sum(value is observed for value in checked), 1)
        self.assertEqual(sum(value is known for value in checked), 1)

    def test_rollout_is_independent_of_other_images_and_global_rng(self):
        _, observed, known = task(3)
        model = active_model()
        updates = nca.draw_updates(8, 3, cpu_rng(151))
        before = torch.get_rng_state().clone()
        full = nca.rollout(model, observed, known, updates)
        singles = [nca.rollout(model, observed[i:i + 1], known[i:i + 1], updates[:, i:i + 1])
                   for i in range(3)]
        self.assertClose(full["state"], torch.cat([result["state"] for result in singles]), atol=2e-6)
        self.assertUnchanged(torch.get_rng_state(), before)

    def test_invalid_rollout_shapes_and_masks_fail_before_any_step_or_rng(self):
        _, observed, known = task(2)
        model = active_model()
        updates = nca.draw_updates(2, 2, cpu_rng(157))
        cases = [
            (observed[:, 0], known, updates),
            (observed, known[:1], updates),
            (observed[:, :, :27], known[:, :, :27], updates),
            (observed, known, updates[:, :1]),
            (observed, known, updates[:, :, 0]),
            (observed, known, updates.float()),
            (observed, known.bool(), updates),
            (observed, torch.full_like(known, 0.5), updates),
            (torch.full_like(observed, float("nan")), known, updates),
            (torch.full_like(observed, 1.1), known, updates),
            (torch.full_like(observed, -0.1), known, updates),
            (torch.ones_like(observed), known, updates),
        ]
        before = torch.get_rng_state().clone()
        with mock.patch.object(model, "_step", side_effect=AssertionError("validation was late")) as step:
            for obs, mask, schedule in cases:
                with self.subTest(obs=obs.shape, known=mask.dtype, updates=schedule.shape):
                    with self.assertRaises((ValueError, TypeError)):
                        nca.rollout(model, obs, mask, schedule)
            step.assert_not_called()
        self.assertUnchanged(torch.get_rng_state(), before)


class DamageAndScheduleTests(CPUCase):
    def test_corruption_is_one_6_to_10_rectangle_centered_on_ink_in_every_image(self):
        clean = torch.zeros(10, 1, 28, 28)
        centers = [(8 + i, 17 - i) for i in range(10)]
        for index, (row, col) in enumerate(centers):
            clean[index, 0, row, col] = 0.2 + 0.07 * index
        original = clean.clone()
        observed, known = nca.corrupt(clean, cpu_rng(163))
        self.assertEqual(known.dtype, torch.float32)
        self.assertEqual(tuple(known.shape), tuple(clean.shape))
        self.assertTrue(bool(((known == 0) | (known == 1)).all()))
        for index, (row, col) in enumerate(centers):
            with self.subTest(image=index):
                missing = ~known[index, 0].bool()
                coordinates = missing.nonzero()
                top, left = coordinates.min(dim=0).values.tolist()
                bottom, right = coordinates.max(dim=0).values.tolist()
                height, width = bottom - top + 1, right - left + 1
                self.assertIn(height, range(6, 11))
                self.assertIn(width, range(6, 11))
                self.assertEqual(int(missing.sum()), height * width)
                self.assertTrue(bool(missing[top:bottom + 1, left:right + 1].all()))
                self.assertEqual((top + height // 2, left + width // 2), (row, col))
                self.assertEqual(float(known[index, 0, row, col]), 0.)
        self.assertUnchanged(observed, clean * known)
        self.assertUnchanged(clean, original)

    def test_empty_image_fallback_hole_is_centered(self):
        observed, known = nca.corrupt(torch.zeros(1, 1, 28, 28), cpu_rng(167))
        coordinates = (~known[0, 0].bool()).nonzero()
        top, left = coordinates.min(dim=0).values.tolist()
        bottom, right = coordinates.max(dim=0).values.tolist()
        self.assertEqual((top + (bottom - top + 1) // 2, left + (right - left + 1) // 2), (14, 14))
        self.assertEqual(int(torch.count_nonzero(observed)), 0)

    def test_corruption_targets_ink_at_edges_without_wrapping_or_losing_rectangle(self):
        clean = torch.zeros(4, 1, 28, 28)
        points = ((0, 0), (0, 27), (27, 0), (27, 27))
        for index, (row, col) in enumerate(points):
            clean[index, 0, row, col] = 1
        observed, known = nca.corrupt(clean, cpu_rng(173))
        for index, (row, col) in enumerate(points):
            missing = ~known[index, 0].bool()
            coordinates = missing.nonzero()
            height, width = (coordinates.max(0).values - coordinates.min(0).values + 1).tolist()
            self.assertIn(height, range(6, 11))
            self.assertIn(width, range(6, 11))
            self.assertEqual(int(missing.sum()), height * width)
            self.assertTrue(bool(missing[row, col]))
        self.assertUnchanged(observed, clean * known)

    def test_corruption_repeats_from_private_rng_and_preserves_global_rng_and_clean(self):
        clean = synthetic_images(10)
        original = clean.clone()
        generator = cpu_rng(179)
        initial = generator.get_state().clone()
        before = torch.get_rng_state().clone()
        first = nca.corrupt(clean, generator)
        second = nca.corrupt(clean, cpu_rng(179))
        for actual, expected in zip(first, second):
            self.assertUnchanged(actual, expected)
        self.assertFalse(torch.equal(generator.get_state(), initial))
        self.assertUnchanged(torch.get_rng_state(), before)
        self.assertUnchanged(clean, original)

    def test_corruption_samples_both_qualifying_ink_pixels_and_excludes_faint_pixels(self):
        clean = torch.zeros(128, 1, 28, 28)
        clean[:, 0, 9, 9] = 0.2
        clean[:, 0, 18, 18] = 0.9
        clean[:, 0, 14, 4] = 0.199
        _, known = nca.corrupt(clean, cpu_rng(180))
        centers = []
        for mask in known[:, 0]:
            coordinates = (mask == 0).nonzero()
            top_left = coordinates.min(0).values
            sides = coordinates.max(0).values - top_left + 1
            centers.append(tuple((top_left + sides // 2).tolist()))
        self.assertEqual(set(centers), {(9, 9), (18, 18)})
        self.assertGreater(centers.count((9, 9)), 32)
        self.assertGreater(centers.count((18, 18)), 32)

    def test_invalid_clean_is_rejected_before_consuming_damage_rng(self):
        generator = cpu_rng(181)
        before = generator.get_state().clone()
        global_before = torch.get_rng_state().clone()
        cases = (torch.zeros(1, 28, 28), torch.zeros(2, 1, 27, 28),
                 torch.zeros(2, 2, 28, 28), torch.zeros(0, 1, 28, 28),
                 torch.ones(2, 1, 28, 28, dtype=torch.uint8),
                 torch.full((2, 1, 28, 28), float("inf")),
                 torch.full((2, 1, 28, 28), -0.1), torch.full((2, 1, 28, 28), 1.1))
        for clean in cases:
            with self.subTest(shape=clean.shape, dtype=clean.dtype):
                with self.assertRaises((ValueError, TypeError)):
                    nca.corrupt(clean, generator)
                self.assertUnchanged(generator.get_state(), before)
        self.assertUnchanged(torch.get_rng_state(), global_before)

    def test_update_masks_are_cpu_bool_repeatable_local_rng_bernoulli_half(self):
        before = torch.get_rng_state().clone()
        generator = cpu_rng(191)
        initial = generator.get_state().clone()
        masks = nca.draw_updates(12, 10, generator)
        self.assertEqual(tuple(masks.shape), (12, 10, 1, 28, 28))
        self.assertEqual(masks.dtype, torch.bool)
        self.assertEqual(masks.device.type, "cpu")
        self.assertUnchanged(masks, nca.draw_updates(12, 10, cpu_rng(191)))
        self.assertLess(abs(float(masks.float().mean()) - 0.5), 0.01)
        self.assertFalse(torch.equal(masks[0], masks[1]))
        self.assertFalse(torch.equal(masks[:, 0], masks[:, 1]))
        self.assertFalse(torch.equal(generator.get_state(), initial))
        self.assertUnchanged(torch.get_rng_state(), before)

    def test_invalid_update_dimensions_do_not_consume_rng(self):
        generator = cpu_rng(193)
        before = generator.get_state().clone()
        for steps, count in ((-1, 2), (2, 0), (2, -1), (1.5, 2), (2, 1.5)):
            with self.subTest(steps=steps, count=count):
                with self.assertRaises((ValueError, TypeError)):
                    nca.draw_updates(steps, count, generator)
                self.assertUnchanged(generator.get_state(), before)

    def test_training_indices_are_2400_batches_of_100_with_reshuffled_54000_passes(self):
        before = torch.get_rng_state().clone()
        batches = nca.training_batches()
        self.assertIsInstance(batches, torch.Tensor)
        self.assertEqual(tuple(batches.shape), (2400, 100))
        self.assertEqual(batches.dtype, torch.int64)
        self.assertEqual(batches.device.type, "cpu")
        self.assertGreaterEqual(int(batches.min()), 0)
        self.assertLess(int(batches.max()), 54000)
        flat = batches.flatten()
        for start in range(0, 4 * 54000, 54000):
            self.assertUnchanged(flat[start:start + 54000].sort().values, torch.arange(54000))
        self.assertFalse(torch.equal(flat[:54000], flat[54000:108000]))
        generator = cpu_rng(42)
        expected = torch.cat([torch.randperm(54000, generator=generator) for _ in range(5)])[:240000]
        self.assertUnchanged(flat, expected)
        self.assertUnchanged(batches, nca.training_batches())
        self.assertUnchanged(torch.get_rng_state(), before)


class MetricsAndBaselineTests(CPUCase):
    def test_masked_errors_are_float64_sums_and_counts_not_image_means(self):
        clean = torch.zeros(2, 1, 28, 28)
        pred = torch.ones_like(clean)
        known = torch.ones_like(clean)
        known[0, 0, 0, 0] = 0
        known[1, 0, 0, :3] = 0
        pred[1, 0, 0, :3] = 0.5
        sums, counts = nca.masked_errors(pred, clean, known)
        self.assertEqual(tuple(sums.shape), (2,))
        self.assertEqual(sums.dtype, torch.float64)
        self.assertEqual(tuple(counts.shape), (2,))
        self.assertUnchanged(counts, torch.tensor([1, 3], dtype=counts.dtype))
        self.assertClose(sums, torch.tensor([1., 0.75], dtype=torch.float64))
        self.assertEqual(float(sums.sum() / counts.sum()), 0.4375)

    def test_masked_errors_promote_before_squaring_and_ignore_known_error(self):
        clean = random_tensor((3, 1, 28, 28), 197)
        pred = random_tensor(clean.shape, 199)
        known = (random_tensor(clean.shape, 211) > 0.4).float()
        sums, counts = nca.masked_errors(pred, clean, known)
        expected = ((pred.double() - clean.double()).square() * (1 - known.double())).sum((1, 2, 3))
        self.assertClose(sums, expected, atol=1e-12, rtol=1e-12)
        self.assertUnchanged(counts, (known == 0).sum((1, 2, 3)))

    def test_evaluation_uses_global_missing_pixel_weighting_and_real_per_image_mse(self):
        clean = torch.zeros(3, 1, 28, 28)
        known = torch.ones_like(clean)
        clean[0] = 0.1
        clean[1] = 0.5
        clean[2] = 0.9
        known[0, 0, 7:13, 7:13] = 0
        known[1, 0, 7:15, 7:16] = 0
        known[2, 0, 7:17, 7:17] = 0
        observed = clean * known
        updates = nca.draw_updates(32, 3, cpu_rng(223))
        result = nca.evaluate(nca.new_model(), clean, observed, known, updates, steps=32, batch_size=2)
        sums, counts = nca.masked_errors(observed, clean, known)
        self.assertAlmostEqual(result["missing_mse"], float(sums.sum() / counts.sum()), places=12)
        self.assertEqual(result["pixel_count"], int(counts.sum()))
        self.assertEqual(result["known_max_abs_error"], 0.)
        self.assertIsInstance(result["per_image_mse"], list)
        self.assertClose(torch.tensor(result["per_image_mse"], dtype=torch.float64), sums / counts,
                         atol=1e-12, rtol=1e-12)
        self.assertGreater(abs(result["missing_mse"] - float((sums / counts).mean())), 0.05)

    def test_fixed_evaluation_is_chunk_invariant_deterministic_and_rng_free(self):
        clean, observed, known = task(7)
        model = active_model()
        updates = nca.draw_updates(32, 7, cpu_rng(227))
        before = [value.clone() for value in (clean, observed, known, updates, torch.get_rng_state())]
        outputs = [nca.evaluate(model, clean, observed, known, updates, steps=32, batch_size=size)
                   for size in (1, 3, 100)]
        with torch.no_grad():
            expected = nca.rollout(model, observed, known, updates)["output"]
        sums, counts = nca.masked_errors(expected, clean, known)
        for output in outputs:
            self.assertAlmostEqual(output["missing_mse"], float(sums.sum() / counts.sum()), delta=2e-7)
            self.assertEqual(output["pixel_count"], int(counts.sum()))
            self.assertEqual(output["known_max_abs_error"], 0.)
            self.assertClose(torch.tensor(output["per_image_mse"], dtype=torch.float64), sums / counts,
                             atol=2e-7, rtol=2e-6)
        for actual, original in zip((clean, observed, known, updates, torch.get_rng_state()), before):
            self.assertUnchanged(actual, original)

    def test_clean_targets_change_only_scores_never_the_repair_trajectory(self):
        _, observed, known = task(2)
        target1 = observed + 0.2 * (1 - known)
        target2 = observed + 0.9 * (1 - known)
        model = active_model()
        updates = nca.draw_updates(4, 2, cpu_rng(228))
        original_step = model._step
        states = []

        def capture_step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            states.append(result.clone())
            return result

        with mock.patch.object(model, "_step", side_effect=capture_step):
            first = nca.evaluate(model, target1, observed, known, updates, steps=4)
            second = nca.evaluate(model, target2, observed, known, updates, steps=4)
        self.assertEqual(len(states), 8)
        for actual, expected in zip(states[:4], states[4:]):
            self.assertUnchanged(actual, expected)
        self.assertGreater(second["missing_mse"], first["missing_mse"])

    def test_harmonic_fill_is_four_neighbor_jacobi_and_preserves_boundary_anchors(self):
        observed = torch.zeros(1, 1, 28, 28)
        known = torch.zeros_like(observed)
        known[:, :, 0, :] = 1
        known[:, :, -1, :] = 1
        known[:, :, :, 0] = 1
        known[:, :, :, -1] = 1
        known[:, :, 10, 10] = 1
        observed[:, :, 0, :] = 0.8
        observed[:, :, -1, :] = 0.3
        observed[:, :, :, 0] = 0.4
        observed[:, :, :, -1] = 0.6
        observed[:, :, 10, 10] = 1
        before = (observed.clone(), known.clone(), torch.get_rng_state().clone())
        kernel = torch.tensor([[0., 0.25, 0.], [0.25, 0., 0.25], [0., 0.25, 0.]]).reshape(1, 1, 3, 3)
        expected = observed.clone()
        for steps in range(4):
            result = nca.harmonic_fill(observed, known, steps=steps)
            self.assertClose(result, expected)
            self.assertUnchanged(result[known.bool()], observed[known.bool()])
            expected = torch.where(known.bool(), observed, F.conv2d(expected, kernel, padding=1))
        final = nca.harmonic_fill(observed, known, steps=64)
        self.assertUnchanged(final, nca.harmonic_fill(observed, known, steps=64))
        self.assertTrue(bool(torch.isfinite(final).all()))
        for actual, original in zip((observed, known, torch.get_rng_state()), before):
            self.assertUnchanged(actual, original)

    def test_harmonic_fill_all_known_is_exact_identity(self):
        observed = random_tensor((2, 1, 28, 28), 229)
        result = nca.harmonic_fill(observed, torch.ones_like(observed), steps=64)
        self.assertUnchanged(result, observed)


class TrainingTests(CPUCase):
    def test_real_rollout_autograd_has_finite_head_grad_and_expected_zero_first_layer_grad(self):
        clean, observed, known = task(3)
        model = nca.new_model()
        output = nca.rollout(model, observed, known, nca.draw_updates(4, 3, cpu_rng(233)))["output"]
        loss = ((output - clean).square() * (1 - known)).sum() / (1 - known).sum()
        self.assertTrue(loss.requires_grad)
        loss.backward()
        first, head = convolutions(model)
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
        self.assertEqual(int(torch.count_nonzero(first.weight.grad)), 0)
        self.assertEqual(int(torch.count_nonzero(first.bias.grad)), 0)
        self.assertGreater(int(torch.count_nonzero(head.weight.grad)), 0)
        self.assertGreater(int(torch.count_nonzero(head.bias.grad)), 0)

    def test_nonzero_head_allows_finite_gradient_to_reach_first_layer(self):
        clean, observed, known = task(3)
        model = active_model()
        output = nca.rollout(model, observed, known, nca.draw_updates(4, 3, cpu_rng(234)))["output"]
        loss = ((output - clean).square() * (1 - known)).sum() / (1 - known).sum()
        loss.backward()
        first = convolutions(model)[0]
        self.assertGreater(int(torch.count_nonzero(first.weight.grad)), 0)
        self.assertTrue(all(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
                            for parameter in model.parameters()))

    def test_train_step_uses_total_missing_count_clips_and_updates_real_weights(self):
        model = nca.new_model()
        clean = synthetic_images(4)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        captured = []
        original_corrupt = nca.corrupt

        def capture_damage(images, rng):
            result = original_corrupt(images, rng)
            captured.append(tuple(value.clone() for value in result))
            return result

        with mock.patch.object(nca, "corrupt", side_effect=capture_damage), \
             mock.patch.object(torch.nn.utils, "clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_) as clip, \
             mock.patch.object(optimizer, "step", wraps=optimizer.step) as step:
            result = nca.train_step(model, optimizer, clean, cpu_rng(43))
        self.assertEqual(len(captured), 1)
        observed, known = captured[0]
        sums, counts = nca.masked_errors(observed, clean, known)
        self.assertAlmostEqual(result["loss"], float(sums.sum() / counts.sum()), delta=2e-7)
        self.assertIn(result["ca_steps"], (16, 24, 32))
        clip.assert_called_once()
        bound = clip.call_args.kwargs.get("max_norm", clip.call_args.args[1] if len(clip.call_args.args) > 1 else None)
        self.assertEqual(bound, 1.)
        step.assert_called_once()
        self.assertTrue(any(not torch.equal(value, before[name]) for name, value in model.state_dict().items()))
        self.assertTrue(all(bool(torch.isfinite(value).all()) for value in model.parameters()))

    def test_train_step_repeats_from_private_43_without_touching_global_rng_or_clean(self):
        clean = synthetic_images(2)
        original = clean.clone()
        before = torch.get_rng_state().clone()
        first, second = nca.new_model(), nca.new_model()
        optimizer1 = torch.optim.Adam(first.parameters(), lr=0.001)
        optimizer2 = torch.optim.Adam(second.parameters(), lr=0.001)
        generator1, generator2 = cpu_rng(43), cpu_rng(43)
        start = generator1.get_state().clone()
        result1 = nca.train_step(first, optimizer1, clean, generator1)
        result2 = nca.train_step(second, optimizer2, clean, generator2)
        self.assertEqual(result1, result2)
        self.assertFalse(torch.equal(generator1.get_state(), start))
        self.assertUnchanged(generator1.get_state(), generator2.get_state())
        for name, value in first.state_dict().items():
            self.assertUnchanged(value, second.state_dict()[name])
        self.assertUnchanged(clean, original)
        self.assertUnchanged(torch.get_rng_state(), before)

    def test_invalid_training_input_is_rejected_before_rng_and_optimizer_step(self):
        model = nca.new_model()
        optimizer = torch.optim.Adam(model.parameters())
        generator = cpu_rng(43)
        before = generator.get_state().clone()
        with mock.patch.object(optimizer, "step", side_effect=AssertionError("optimizer ran")) as step:
            with self.assertRaises((ValueError, TypeError)):
                nca.train_step(model, optimizer, torch.zeros(2, 28, 28), generator)
            step.assert_not_called()
        self.assertUnchanged(generator.get_state(), before)

    def test_nonfinite_forward_is_rejected_before_adam_changes_parameters(self):
        model = nca.new_model()
        with torch.no_grad():
            convolutions(model)[-1].bias.fill_(float("nan"))
        optimizer = torch.optim.Adam(model.parameters())
        with mock.patch.object(optimizer, "step", side_effect=AssertionError("optimizer ran")) as step:
            with self.assertRaises((ValueError, RuntimeError, FloatingPointError)):
                nca.train_step(model, optimizer, synthetic_images(2), cpu_rng(43))
            step.assert_not_called()
        self.assertEqual(len(optimizer.state), 0)

    def test_nonfinite_grad_is_rejected_before_adam_changes_parameters(self):
        model = nca.new_model()
        optimizer = torch.optim.Adam(model.parameters())
        original = {name: value.clone() for name, value in model.state_dict().items()}
        handle = convolutions(model)[-1].bias.register_hook(lambda grad: torch.full_like(grad, float("nan")))
        try:
            with mock.patch.object(optimizer, "step", side_effect=AssertionError("optimizer ran")) as step:
                with self.assertRaises((ValueError, RuntimeError, FloatingPointError)):
                    nca.train_step(model, optimizer, synthetic_images(2), cpu_rng(43))
                step.assert_not_called()
        finally:
            handle.remove()
        self.assertEqual(len(optimizer.state), 0)
        for name, value in model.state_dict().items():
            self.assertUnchanged(value, original[name])


if __name__ == "__main__":
    unittest.main()
