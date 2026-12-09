"""CPU-only synthetic verification; no datasets, training, noise banks or writes.

Run: .venv/Scripts/python.exe -B -m unittest discover
     -s episode-08-mnist-diffusion -p test_four_spline_flow.py -v
Uses only torch and the standard library; serialization stays in memory.
"""

from __future__ import annotations

import copy
import io
import json
import math
import unittest
from unittest import mock

import torch

import four_spline_flow as flow


def randn(shape, seed=101, dtype=torch.float64):
    return torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(seed), dtype=dtype)


def batch(n=6, seed=105, dtype=torch.float64):
    return torch.rand((n, 1, 28, 28),
                      generator=torch.Generator(device="cpu").manual_seed(seed), dtype=dtype) - 0.5


def ready_model(dtype=torch.float64, nontrivial=False):
    model = flow.new_model().to(dtype=dtype)
    flow.initialize(model, batch(dtype=dtype))
    if nontrivial:
        with torch.no_grad():
            for index, block in enumerate((*model.stage1, *model.stage2)):
                last = block.coupling.conditioner[-1]
                last.weight.copy_(0.025 * randn(last.weight.shape, 200 + index, dtype))
                last.bias.copy_(0.08 * randn(last.bias.shape, 300 + index, dtype))
    return model


class CPUCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def assertClose(self, actual, expected, atol=1e-10, rtol=1e-10):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


class SplineMathTests(CPUCase):
    def test_zero_parameter_identity_in_both_directions_and_dtypes(self):
        for dtype in (torch.float32, torch.float64):
            x = torch.tensor([-20., -3., -2.21, -0.02, 0., 1.7, 3., 20.], dtype=dtype)
            parameters = torch.zeros((*x.shape, 23), dtype=dtype)
            for inverse in (False, True):
                y, ld = flow.spline(x, parameters, inverse=inverse)
                self.assertTrue(torch.equal(y, x))
                self.assertTrue(torch.equal(ld, torch.zeros_like(ld)))
                self.assertEqual(y.dtype, dtype)
                self.assertEqual(ld.dtype, torch.float64)

    def test_float64_roundtrip_and_logdet_cancellation(self):
        x = randn((3, 5, 7)) * 2.0
        parameters = randn((*x.shape, 23), 103) * 1.4
        y, ld = flow.spline(x, parameters)
        recovered, inverse_ld = flow.spline(y, parameters, inverse=True)
        self.assertClose(recovered, x, atol=2e-10)
        self.assertClose(ld + inverse_ld, torch.zeros_like(ld), atol=2e-9)
        # Start independently from y as well, to test both inverse orientations.
        inverse_x, ild = flow.spline(x, parameters, inverse=True)
        forward_y, fld = flow.spline(inverse_x, parameters)
        self.assertClose(forward_y, x, atol=2e-10)
        self.assertClose(ild + fld, torch.zeros_like(ild), atol=2e-9)

    def test_extreme_bin_logits_float64_and_float32_stability(self):
        x = torch.linspace(-2.98, 2.98, 129, dtype=torch.float64)
        parameters = (randn((129, 23), 145) * 4.0).requires_grad_()
        y, ld = flow.spline(x, parameters)
        recovered, ild = flow.spline(y, parameters, inverse=True)
        self.assertClose(recovered, x, atol=1e-7, rtol=1e-8)
        self.assertClose(ld + ild, torch.zeros_like(ld), atol=1e-6)
        (recovered.sum() + ild.sum()).backward()
        self.assertTrue(bool(torch.isfinite(parameters.grad).all()))
        # Float32 values surrounding a double algebra map are necessarily
        # quantized: verify finite outputs/gradients, rather than exact recovery
        # through severely compressed bins below a float32 output ULP.
        p32 = parameters.detach().float().requires_grad_()
        y32, ld32 = flow.spline(x.float(), p32)
        back32, ild32 = flow.spline(y32, p32, inverse=True)
        (back32.sum() + ild32.sum() + ld32.sum()).backward()
        for value in (y32, back32, ld32, ild32, p32.grad):
            self.assertTrue(bool(torch.isfinite(value).all()))

    def test_endpoints_and_linear_tails_have_unit_derivative(self):
        x = torch.tensor([-30., -3., 3., 30.], dtype=torch.float64, requires_grad=True)
        parameters = randn((4, 23), 107).requires_grad_()
        for inverse in (False, True):
            y, ld = flow.spline(x, parameters, inverse=inverse)
            self.assertClose(y, x, atol=2e-14)
            self.assertClose(ld, torch.zeros_like(ld), atol=2e-13)
            derivative = torch.autograd.grad(y.sum(), x, retain_graph=True)[0]
            self.assertClose(derivative, torch.ones_like(x), atol=2e-13)
        outside = torch.tensor([-9., 9.], dtype=torch.float64, requires_grad=True)
        p = randn((2, 23), 108).requires_grad_()
        y, ld = flow.spline(outside, p)
        gradient = torch.autograd.grad((y + ld).sum(), p)[0]
        self.assertTrue(torch.equal(gradient, torch.zeros_like(gradient)))

    def test_strict_monotonicity_and_knot_interpolation(self):
        parameters = randn((23,), 110) * 1.5
        x = torch.linspace(-3.2, 3.2, 3001, dtype=torch.float64)
        y, _ = flow.spline(x, parameters.expand(3001, 23))
        self.assertTrue(bool((y[1:] > y[:-1]).all()))
        # Independent construction of the knots, including min-bin fractions.
        widths = 0.001 + 0.992 * parameters[:8].softmax(0)
        heights = 0.001 + 0.992 * parameters[8:16].softmax(0)
        xknots = torch.cat((torch.tensor([-3.]), -3. + 6. * widths.cumsum(0)))
        yknots = torch.cat((torch.tensor([-3.]), -3. + 6. * heights.cumsum(0)))
        xknots[-1], yknots[-1] = 3., 3.
        mapped, _ = flow.spline(xknots, parameters.expand(9, 23))
        self.assertClose(mapped, yknots, atol=2e-13)

    def test_independent_single_bin_formula_oracle(self):
        # Only the first two derivatives differ from one; uniform knots have
        # bin width/height 0.75. Evaluate the second bin directly from the paper.
        p = torch.zeros((1, 23), dtype=torch.float64)
        p[0, 16] = 0.7
        p[0, 17] = -0.4
        x = torch.tensor([-1.93], dtype=torch.float64)
        theta = (float(x[0]) + 2.25) / 0.75
        d0 = .001 + math.log1p(math.exp(.7 + flow.DERIVATIVE_OFFSET))
        d1 = .001 + math.log1p(math.exp(-.4 + flow.DERIVATIVE_OFFSET))
        cross = theta * (1. - theta)
        denominator = 1. + (d0 + d1 - 2.) * cross
        expected = -2.25 + .75 * (theta**2 + d0 * cross) / denominator
        expected_derivative = (d1 * theta**2 + 2. * cross + d0 * (1. - theta)**2) / denominator**2
        y, ld = flow.spline(x, p)
        self.assertAlmostEqual(float(y[0]), expected, places=14)
        self.assertAlmostEqual(float(ld[0]), math.log(expected_derivative), places=14)

    def test_autograd_diagonal_jacobian_matches_reported_logdet(self):
        x = torch.tensor([-2.31, -.23, 1.13], dtype=torch.float64, requires_grad=True)
        p = randn((3, 23), 117) * .5
        for inverse in (False, True):
            jacobian = torch.autograd.functional.jacobian(
                lambda argument: flow.spline(argument, p, inverse=inverse)[0], x)
            _, reported = flow.spline(x, p, inverse=inverse)
            sign, actual = torch.linalg.slogdet(jacobian)
            self.assertEqual(float(sign), 1.)
            self.assertClose(reported.sum(), actual, atol=2e-12)

    def test_gradcheck_and_double_backward_forward_and_inverse(self):
        for inverse in (False, True):
            x = torch.tensor([-.234, 1.123], dtype=torch.float64, requires_grad=True)
            p = (randn((2, 23), 120) * .3).requires_grad_()
            function = lambda a, b: flow.spline(a, b, inverse=inverse)
            self.assertTrue(torch.autograd.gradcheck(function, (x, p), fast_mode=True))
            self.assertTrue(torch.autograd.gradgradcheck(function, (x, p), fast_mode=True))

    def test_discriminant_guard_accepts_only_scaled_tiny_negative_roundoff(self):
        eps = torch.finfo(torch.float64).eps
        for scale in (1e-100, 1., 1e100):
            a = torch.tensor(scale, dtype=torch.float64)
            b = torch.tensor(2. * scale, dtype=torch.float64)
            # Exact zero, then a negative within 64 eps * (b^2 + abs(4ac)).
            for c in (a, a * (1. + 8. * eps)):
                radical = flow._sqrt_discriminant(a, b, c)
                self.assertEqual(radical.dtype, torch.float64)
                self.assertEqual(float(radical), 0.)
            with self.assertRaises(FloatingPointError):
                flow._sqrt_discriminant(a, b, a * 1.01)
        self.assertEqual(float(flow._sqrt_discriminant(
            torch.tensor(1.), torch.tensor(3.), torch.tensor(2.))), 1.)

    def test_discriminant_guard_rejects_nonfinite_or_any_invalid_element(self):
        one = torch.tensor(1., dtype=torch.float64)
        for value in (float("nan"), float("inf"), -float("inf")):
            invalid = torch.tensor(value, dtype=torch.float64)
            for coefficients in ((invalid, one, one), (one, invalid, one), (one, one, invalid)):
                with self.assertRaises(FloatingPointError):
                    flow._sqrt_discriminant(*coefficients)
        with self.assertRaises(FloatingPointError):
            flow._sqrt_discriminant(torch.ones(2, dtype=torch.float64),
                                    torch.tensor([3., 2.], dtype=torch.float64),
                                    torch.tensor([2., 1.01], dtype=torch.float64))

    def test_scalar_inputs_and_input_parameter_immutability(self):
        x = torch.tensor(.41, dtype=torch.float64)
        p = randn((23,), 121)
        original_x, original_p = x.clone(), p.clone()
        y, ld = flow.spline(x, p)
        self.assertEqual(y.ndim, 0)
        self.assertEqual(ld.ndim, 0)
        self.assertTrue(torch.equal(x, original_x))
        self.assertTrue(torch.equal(p, original_p))
        self.assertClose(flow.spline(y, p, inverse=True)[0], x)

    def test_malformed_spline_parameters_fail_early(self):
        with self.assertRaises(ValueError):
            flow.spline(torch.ones(2), torch.ones(2, 24))
        with self.assertRaises(TypeError):
            flow.spline(torch.ones(2, dtype=torch.int64), torch.ones(2, 23))


class FlowTests(CPUCase):
    def test_squeeze_exact_and_noncontiguous(self):
        x = torch.arange(2 * 3 * 28 * 28).reshape(2, 3, 28, 28)
        for value in (x, x.transpose(-1, -2)):
            squeezed = flow.squeeze(value)
            self.assertEqual(squeezed.shape, (2, 12, 14, 14))
            self.assertTrue(torch.equal(flow.unsqueeze(squeezed), value))
        patch = torch.tensor([[[[0, 1], [2, 3]]]])
        self.assertTrue(torch.equal(flow.squeeze(patch).flatten(), torch.arange(4)))
        with self.assertRaises(ValueError):
            flow.squeeze(torch.zeros(1, 1, 7, 8))
        with self.assertRaises(ValueError):
            flow.unsqueeze(torch.zeros(1, 3, 7, 7))

    def test_architecture_count_cost_and_both_channel_roles(self):
        model = flow.new_model()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 286264)
        macs = 0
        for stage, c, side in ((model.stage1, 4, 14), (model.stage2, 16, 7)):
            self.assertEqual(len(stage), 4)
            identities = torch.arange(c)
            conditioned, transformed = set(), set()
            for block in stage:
                self.assertEqual(block.actnorm.bias.numel(), c)
                self.assertEqual(block.permutation.dtype, torch.int64)
                self.assertTrue(torch.equal(block.permutation[block.inverse_permutation], torch.arange(c)))
                identities = identities[block.permutation]
                conditioned.update(identities[:c // 2].tolist())
                transformed.update(identities[c // 2:].tolist())
                convs = [layer for layer in block.coupling.conditioner if isinstance(layer, torch.nn.Conv2d)]
                self.assertEqual([(m.in_channels, m.out_channels, m.kernel_size) for m in convs],
                                 [(c // 2, 32, (3, 3)), (32, 32, (1, 1)), (32, c // 2 * 23, (3, 3))])
                self.assertTrue(torch.equal(convs[-1].weight, torch.zeros_like(convs[-1].weight)))
                self.assertTrue(torch.equal(convs[-1].bias, torch.zeros_like(convs[-1].bias)))
                for conv in convs:
                    macs += side**2 * conv.weight.numel()
            self.assertEqual(conditioned, set(range(c)))
            self.assertEqual(transformed, set(range(c)))
        self.assertEqual(macs, flow.CONFIG["convolution_macs_per_image"])
        self.assertFalse(any(isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.Dropout))
                             for m in model.modules()))
        self.assertEqual({p.dtype for p in model.parameters()}, {torch.float32})
        self.assertEqual({p.device.type for p in model.parameters()}, {"cpu"})

    def test_factory_deterministic_private_cpu_rng_no_cuda_calls(self):
        before = torch.get_rng_state().clone()
        forbidden = AssertionError("device/global RNG APIs must not be called")
        with mock.patch.object(torch, "manual_seed", side_effect=forbidden), \
             mock.patch.object(torch.cuda, "is_available", side_effect=forbidden), \
             mock.patch.object(torch.cuda, "device_count", side_effect=forbidden), \
             mock.patch.object(torch.cuda, "manual_seed_all", side_effect=forbidden), \
             mock.patch.object(torch.cuda, "get_rng_state", side_effect=forbidden):
            first, second = flow.new_model(), flow.SplineFlow()
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first.state_dict().values(), second.state_dict().values())))
        third = flow.new_model(seed=17)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertFalse(torch.equal(first.stage1[0].coupling.conditioner[0].weight,
                                     third.stage1[0].coupling.conditioner[0].weight))

    def test_once_only_actnorm_statistics_and_no_automatic_initialization(self):
        norm = flow.ActNorm(4).double()
        x = randn((5, 4, 3, 3), 130) * 2. + 4.
        with self.assertRaises(RuntimeError):
            norm(x)
        with self.assertRaises(RuntimeError):
            norm(x, inverse=True)
        self.assertFalse(bool(norm.initialized))
        norm.initialize(x)
        y, ld = norm(x)
        self.assertClose(y.mean((0, 2, 3)), torch.zeros(4, dtype=torch.float64))
        self.assertClose(y.var((0, 2, 3), correction=0), torch.ones(4, dtype=torch.float64))
        recovered, ild = norm(y, inverse=True)
        self.assertClose(recovered, x)
        self.assertClose(ld + ild, torch.zeros_like(ld))
        with self.assertRaises(RuntimeError):
            norm.initialize(x * 2.)
        constant = flow.ActNorm(1).double()
        constant.initialize(torch.ones(1, 1, 2, 2, dtype=torch.float64))
        self.assertTrue(bool(torch.isfinite(constant.log_scale).all()))
        self.assertClose(constant(torch.ones(1, 1, 2, 2, dtype=torch.float64))[0],
                         torch.zeros(1, 1, 2, 2, dtype=torch.float64))

    def test_explicit_model_initialization_and_frozen_initialization(self):
        model = flow.new_model().double()
        x = batch(2)
        original = x.clone()
        state_before = {k: v.clone() for k, v in model.state_dict().items()}
        for operation in (model, model.inverse, model.log_prob):
            with self.assertRaises(RuntimeError):
                operation(x)
        self.assertTrue(all(torch.equal(v, model.state_dict()[k]) for k, v in state_before.items()))
        self.assertIs(flow.initialize(model, x.requires_grad_()), model)
        self.assertTrue(model.initialized)
        self.assertTrue(all(block.actnorm.initialized.ndim == 0 and bool(block.actnorm.initialized)
                            for block in (*model.stage1, *model.stage2)))
        self.assertTrue(torch.equal(x, original))
        self.assertIsNone(x.grad)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        saved = {k: v.clone() for k, v in model.state_dict().items()}
        with self.assertRaises(RuntimeError):
            flow.initialize(model, x.detach() * 2.)
        model.eval()
        with torch.no_grad():
            z, ld = model(x)
            recovered, ild = model.inverse(z)
        self.assertClose(recovered, x)
        self.assertClose(ld + ild, torch.zeros_like(ld))
        self.assertTrue(all(torch.equal(v, model.state_dict()[k]) for k, v in saved.items()))

    def test_full_double_nonidentity_roundtrip_and_logdet_cancellation(self):
        model = ready_model(nontrivial=True)
        x = batch(3, 139)
        with torch.no_grad():
            z, ld = model(x)
            recovered, ild = model.inverse(z)
            self.assertClose(recovered, x, atol=2e-11)
            self.assertClose(ld + ild, torch.zeros_like(ld), atol=2e-9)
            noise = randn((3, 1, 28, 28), 140)
            raw, ild = model.inverse(noise)
            encoded, ld = model(raw)
            self.assertClose(encoded, noise, atol=2e-11)
            self.assertClose(ld + ild, torch.zeros_like(ld), atol=2e-9)

    def test_float32_cpu_n1_and_n100_shapes(self):
        model = ready_model(dtype=torch.float32)
        with torch.no_grad():
            for n in (1, 100):
                x = batch(n, 143, dtype=torch.float32)
                z, ld = model(x)
                recovered, ild = model.inverse(z)
                self.assertEqual(z.shape, (n, 1, 28, 28))
                self.assertEqual(recovered.shape, x.shape)
                self.assertEqual(ld.shape, (n,))
                self.assertEqual(ild.shape, (n,))
                self.assertEqual(z.dtype, torch.float32)
                self.assertEqual(ld.dtype, torch.float64)
                self.assertClose(recovered, x, atol=5e-7, rtol=1e-6)
                self.assertClose(ld + ild, torch.zeros_like(ld), atol=1e-7)
                self.assertTrue(bool(torch.isfinite(flow.log_prob(model, x)).all()))

    def test_tiny_nontrivial_coupling_independent_full_jacobian(self):
        with torch.random.fork_rng(devices=[]):
            coupling = flow.SplineCoupling(2).double()
        with torch.no_grad():
            last = coupling.conditioner[-1]
            last.weight.copy_(randn(last.weight.shape, 147) * .05)
            last.bias.copy_(randn(last.bias.shape, 148) * .3)
        x = torch.tensor([.14, -.23, .56, -.45], dtype=torch.float64, requires_grad=True)
        for inverse in (False, True):
            def function(flat):
                return coupling(flat.reshape(1, 2, 1, 2), inverse=inverse)[0].flatten()
            jacobian = torch.autograd.functional.jacobian(function, x)
            sign, oracle = torch.linalg.slogdet(jacobian)
            reported = coupling(x.reshape(1, 2, 1, 2), inverse=inverse)[1][0]
            self.assertEqual(float(sign), 1.)
            self.assertClose(reported, oracle, atol=2e-12)
            self.assertTrue(bool((jacobian[2:, :2].abs() > 1e-9).any()))

    def test_exact_standard_gaussian_density_and_discrete_loss_oracles(self):
        # Force ActNorm affine maps to identity after explicit initialization.
        # Half-swaps then only permute a standard normal's coordinates.
        model = ready_model()
        with torch.no_grad():
            for block in (*model.stage1, *model.stage2):
                block.actnorm.bias.zero_()
                block.actnorm.log_scale.zero_()
        x = batch(3, 151)
        z, ld = model(x)
        oracle = torch.distributions.Normal(0., 1.).log_prob(x).flatten(1).sum(1)
        self.assertTrue(torch.equal(ld, torch.zeros_like(ld)))
        self.assertClose(flow.log_prob(model, x), oracle, atol=1e-10)
        self.assertClose(model.log_prob(x), oracle, atol=1e-10)
        self.assertClose(z.square().flatten(1).sum(1), x.square().flatten(1).sum(1))
        expected_loss = (-oracle / 784. + math.log(256.)).mean()
        self.assertClose(flow.loss(model, x), expected_loss)
        self.assertClose(flow.bpd(model, x), expected_loss / math.log(2.))
        # Separate affine oracle confirms the Jacobian sign and H*W factors.
        with torch.no_grad():
            for index, block in enumerate((*model.stage1, *model.stage2)):
                block.actnorm.log_scale.fill_(.01 * (index + 1))
        z, ld = model(x)
        self.assertClose(ld, torch.full((3,), 784. * .36, dtype=torch.float64))
        oracle = (-.5 * z.square() - .5 * math.log(2. * math.pi)).flatten(1).sum(1) + ld
        self.assertClose(flow.log_prob(model, x), oracle)

    def test_per_image_independence_in_both_modes_and_directions(self):
        model = ready_model(nontrivial=True)
        x = batch(3, 154)
        with torch.no_grad():
            for training in (True, False):
                model.train(training)
                for function in (model, model.inverse):
                    together, together_ld = function(x)
                    alone, alone_ld = function(x[:1])
                    self.assertClose(together[:1], alone, atol=2e-12)
                    self.assertClose(together_ld[:1], alone_ld, atol=2e-10)
                    permutation = torch.tensor([2, 0, 1])
                    reordered, reordered_ld = function(x[permutation])
                    self.assertClose(reordered, together[permutation], atol=2e-12)
                    self.assertClose(reordered_ld, together_ld[permutation], atol=2e-10)

    def test_full_model_finite_backward_without_parameter_updates(self):
        model = ready_model(dtype=torch.float32, nontrivial=True)
        x = batch(2, 157, dtype=torch.float32).requires_grad_()
        objective = flow.loss(model, x)
        self.assertTrue(bool(torch.isfinite(objective)))
        objective.backward()
        self.assertTrue(bool(torch.isfinite(x.grad).all()))
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)
        self.assertGreater(float(model.stage1[0].coupling.conditioner[0].weight.grad.abs().sum()), 0.)

    def test_tensor_only_state_scalar_flags_roundtrip_and_ema_compatibility(self):
        model = ready_model(nontrivial=True)
        state = model.state_dict()
        self.assertTrue(all(isinstance(value, torch.Tensor) for value in state.values()))
        self.assertEqual(sum(key.endswith("initialized") for key in state), 8)
        for key, value in state.items():
            # Mimic caller operations on every entry, including scalar bools.
            self.assertIsInstance(value.shape, torch.Size)
            self.assertIsInstance(value.is_floating_point(), bool)
            if key.endswith("initialized"):
                self.assertEqual(value.shape, ())
                self.assertEqual(value.dtype, torch.bool)
        buffer = io.BytesIO()
        torch.save(state, buffer)
        buffer.seek(0)
        restored = flow.new_model(seed=9).double()
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        self.assertTrue(restored.initialized)
        ema = copy.deepcopy(restored)
        x = batch(1, 159)
        with torch.no_grad():
            for actual in (restored, ema):
                self.assertClose(actual(x)[0], model(x)[0], atol=0., rtol=0.)
                self.assertClose(actual.inverse(x)[0], model.inverse(x)[0], atol=0., rtol=0.)
                with self.assertRaises(RuntimeError):
                    flow.initialize(actual, x)
        uninitialized = flow.new_model().double()
        restored.load_state_dict(uninitialized.state_dict())
        self.assertFalse(restored.initialized)
        with self.assertRaises(RuntimeError):
            restored.inverse(x)

    def test_metadata_are_python_json_values(self):
        def check(value):
            if isinstance(value, dict):
                self.assertTrue(all(type(key) is str for key in value))
                for item in value.values():
                    check(item)
            elif isinstance(value, list):
                for item in value:
                    check(item)
            else:
                self.assertIn(type(value), (str, int, float, bool, type(None)))
        check(flow.CONFIG)
        self.assertEqual(json.loads(json.dumps(flow.CONFIG)), flow.CONFIG)

    def test_generation_no_redraw_unclipped_terminal_and_immutability(self):
        model = ready_model(nontrivial=True)
        model.train()
        noise = randn((2, 1, 28, 28), 163) * 4.
        original_noise = noise.clone()
        before_rng = torch.get_rng_state().clone()
        before_state = {k: v.clone() for k, v in model.state_dict().items()}
        expected, expected_ld = model.inverse(noise)
        result = flow.generate(model, noise)
        self.assertTrue(model.training)
        self.assertClose(result["terminal"], expected + .5, atol=0., rtol=0.)
        self.assertClose(result["samples"], (expected + .5).clamp(0., 1.), atol=0., rtol=0.)
        self.assertClose(result["inverse_logdet"], expected_ld, atol=0., rtol=0.)
        self.assertTrue(bool(((result["terminal"] < 0.) | (result["terminal"] > 1.)).any()))
        self.assertEqual(result["metadata"]["inverse_coupling_steps"], 8)
        self.assertFalse(result["samples"].requires_grad)
        self.assertTrue(torch.equal(noise, original_noise))
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(v, model.state_dict()[k]) for k, v in before_state.items()))

    def test_dequantization_formula_noise_and_rng_immutability(self):
        gray = torch.tensor([0., 1., 128. / 255., .123], dtype=torch.float64)
        noise = torch.tensor([0., .999, .5, .125], dtype=torch.float64)
        gray_before, noise_before = gray.clone(), noise.clone()
        rng_before = torch.get_rng_state().clone()
        expected = (torch.tensor([0., 255., 128., 31.], dtype=torch.float64) + noise) / 256. - .5
        self.assertTrue(torch.equal(flow.dequantize(gray, noise), expected))
        self.assertTrue(torch.equal(gray, gray_before))
        self.assertTrue(torch.equal(noise, noise_before))
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
        with self.assertRaises(ValueError):
            flow.dequantize(gray, noise[:2])

    def test_calls_preserve_input_and_global_rng(self):
        model = flow.new_model().double()
        x = batch(2, 166)
        original = x.clone()
        rng_before = torch.get_rng_state().clone()
        flow.initialize(model, x)
        with torch.no_grad():
            model(x)
            model.inverse(x)
            flow.log_prob(model, x)
            flow.loss(model, x)
        self.assertTrue(torch.equal(x, original))
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))

    def test_invalid_images_and_invalid_initialization_do_not_initialize(self):
        model = flow.new_model()
        for invalid in (torch.zeros(0, 1, 28, 28), torch.zeros(2, 784), torch.zeros(1, 16, 7, 7)):
            with self.assertRaises(ValueError):
                flow.initialize(model, invalid)
        with self.assertRaises(TypeError):
            flow.initialize(model, torch.zeros(1, 1, 28, 28, dtype=torch.int64))
        with self.assertRaises(ValueError):
            flow.initialize(model, torch.full((1, 1, 28, 28), float("nan")))
        self.assertFalse(model.initialized)


if __name__ == "__main__":
    unittest.main(verbosity=2)
