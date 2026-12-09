"""A standalone, exact-density neural spline coupling flow for MNIST fours.

Math references (independently implemented here; no external flow dependency):
  Durkan et al., Neural Spline Flows, https://arxiv.org/abs/1906.04032,
  section 3 / appendix A (rational-quadratic interpolant and quadratic inverse).
  https://github.com/bayesiains/nsf/blob/master/nde/transforms/splines/rational_quadratic.py
  https://github.com/bayesiains/nflows/blob/master/nflows/transforms/splines/rational_quadratic.py

External data and latents both have shape (N, 1, 28, 28). Internal stages are
(N, 4, 14, 14) and (N, 16, 7, 7), with four blocks each. Squeeze and the final
reshape have unit absolute determinant. Each block is ActNorm, a fixed half
channel swap, then a channel-half spline coupling. The swaps make every channel
serve both coupling roles across each four-block stage.

Spline parameters are (..., 23): eight width logits, eight height logits, seven
interior derivative logits. Zero parameters give the identity via a derivative
offset inverse_softplus(1 - 1e-3). Boundary derivatives are exactly one, with
identity tails outside [-3, 3]. Width/height minima are fractions of the interval.
Spline algebra and log determinants use float64; outputs retain the input dtype.
Casts remain in autograd, and the reported Jacobian is the analytic interpolant
Jacobian (as usual, finite precision rounding itself is not a density transform).
Use model.double() for numerical Jacobian/round-trip checks of the full map.

No loaders, optimizers, RNG draws for generation, or automatic data initialization
live here. Call initialize explicitly once, before deepcopying an EMA model.
The runner owns data and randomness: initialization dequant seed 45, training 43,
validation (565) 44, final training NLL (5277) 46, all private CPU generators.
Loss is mean(-log_prob / 784 + log(256)), in nats/dimension; BPD divides by log(2).

Cost per image: 286,264 parameters, 22,679,552 convolution MACs in either direction,
and 3,136 scalar spline evaluations over eight couplings. Float64 bin algebra
materializes eight bins per transformed scalar; target-device timing belongs to
the runner. This module never queries or seeds CUDA.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


NUM_BINS = 8
PARAMETERS_PER_SCALAR = 3 * NUM_BINS - 1
TAIL_BOUND = 3.0
MIN_BIN_WIDTH = 1e-3
MIN_BIN_HEIGHT = 1e-3
MIN_DERIVATIVE = 1e-3
DERIVATIVE_OFFSET = math.log(math.expm1(1.0 - MIN_DERIVATIVE))
DIMENSIONS = 784

CONFIG: dict[str, Any] = {
    "family": "rational_quadratic_spline_coupling",
    "format_version": 1,
    "image_shape": [1, 28, 28],
    "latent_shape": [1, 28, 28],
    "internal_latent_shape": [16, 7, 7],
    "stage_channels": [4, 16],
    "blocks_per_stage": 4,
    "inverse_coupling_steps": 8,
    "conditioner_hidden_channels": 32,
    "num_bins": NUM_BINS,
    "parameters_per_scalar": PARAMETERS_PER_SCALAR,
    "tail_bound": TAIL_BOUND,
    "min_bin_width": MIN_BIN_WIDTH,
    "min_bin_height": MIN_BIN_HEIGHT,
    "min_derivative": MIN_DERIVATIVE,
    "derivative_offset": DERIVATIVE_OFFSET,
    "spline_algebra_dtype": "float64",
    "network_dtype": "float32",
    "permutation": "fixed_half_channel_swap",
    "actnorm_std_floor": 1e-6,
    "initialization_seed": 42,
    "initialization_dequant_seed": 45,
    "training_dequant_seed": 43,
    "validation_dequant_seed": 44,
    "final_train_dequant_seed": 46,
    "training_batch_size": 100,
    "validation_count": 565,
    "final_train_count": 5277,
    "loss_units": "nats_per_dimension_with_log256_bin_correction",
    "trainable_parameters": 286264,
    "convolution_macs_per_image": 22679552,
    "spline_evaluations_per_image": 3136,
}


def squeeze(inputs: Tensor) -> Tensor:
    """Rearrange each 2x2 pixel patch into channels; do not modify inputs."""
    if inputs.ndim != 4 or inputs.shape[2] % 2 or inputs.shape[3] % 2:
        raise ValueError("squeeze requires NCHW with even spatial dimensions")
    n, c, h, w = inputs.shape
    return (inputs.reshape(n, c, h // 2, 2, w // 2, 2)
            .permute(0, 1, 3, 5, 2, 4).reshape(n, 4 * c, h // 2, w // 2))


def unsqueeze(inputs: Tensor) -> Tensor:
    """Invert squeeze exactly, including for noncontiguous inputs."""
    if inputs.ndim != 4 or inputs.shape[1] % 4:
        raise ValueError("unsqueeze requires NCHW with channels divisible by four")
    n, c, h, w = inputs.shape
    return (inputs.reshape(n, c // 4, 2, 2, h, w)
            .permute(0, 1, 4, 2, 5, 3).reshape(n, c // 4, 2 * h, 2 * w))


def _knots(logits: Tensor, minimum: float) -> Tensor:
    fractions = minimum + (1.0 - NUM_BINS * minimum) * logits.softmax(-1)
    # Explicit endpoints avoid a floating-point gap between the spline and tails.
    interior = -TAIL_BOUND + (2.0 * TAIL_BOUND) * fractions.cumsum(-1)[..., :-1]
    edge = torch.full_like(logits[..., :1], TAIL_BOUND)
    return torch.cat((-edge, interior, edge), dim=-1)


def _sqrt_discriminant(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """Double quadratic radical, rejecting invalid values before roundoff repair.

    Only inverse evaluation calls this guard. Its scalar validity check may
    synchronize an accelerator; the training forward path does not call it.
    """
    squared_b = b.to(torch.float64).square()
    four_ac = 4.0 * a.to(torch.float64) * c.to(torch.float64)
    discriminant = squared_b - four_ac
    precision = torch.finfo(torch.float64)
    scale = (squared_b + four_ac.abs()).clamp_min(precision.tiny)
    tolerance = (64.0 * precision.eps) * scale
    valid = (torch.isfinite(discriminant) & torch.isfinite(scale)
             & (discriminant >= -tolerance))
    if not bool(valid.all()):
        raise FloatingPointError("inverse spline discriminant is nonfinite or materially negative")
    return discriminant.clamp_min(0.0).sqrt()


def spline(inputs: Tensor, parameters: Tensor, inverse: bool = False) -> tuple[Tensor, Tensor]:
    """Elementwise monotone RQ map and float64 log absolute derivative.

    parameters.shape must equal inputs.shape + (23,). All spline algebra is
    double, also when the surrounding network and returned values are float32.
    There are no Python loops over tensor elements. Only inverse evaluation has
    a data-dependent host check, rejecting invalid quadratic discriminants.
    """
    if not inputs.is_floating_point() or not parameters.is_floating_point():
        raise TypeError("spline inputs and parameters must be floating point")
    if parameters.shape != inputs.shape + (PARAMETERS_PER_SCALAR,):
        raise ValueError("spline parameters must have inputs.shape + (23,)")
    if inputs.device != parameters.device:
        raise ValueError("spline inputs and parameters must share a device")
    x = inputs.to(torch.float64)
    p = parameters.to(torch.float64)
    xk = _knots(p[..., :NUM_BINS], MIN_BIN_WIDTH)
    yk = _knots(p[..., NUM_BINS:2 * NUM_BINS], MIN_BIN_HEIGHT)
    interior_d = MIN_DERIVATIVE + F.softplus(p[..., 2 * NUM_BINS:] + DERIVATIVE_OFFSET)
    one = torch.ones_like(p[..., :1])
    derivatives = torch.cat((one, interior_d, one), dim=-1)
    # Evaluate tails at the endpoints, then select their identity result. This
    # avoids masked indexing/dynamic shapes and invalid inactive-branch algebra.
    coordinate = x.clamp(-TAIL_BOUND, TAIL_BOUND)
    search_knots = yk if inverse else xk
    index = (coordinate.unsqueeze(-1) >= search_knots[..., 1:]).sum(-1)
    index = index.clamp(max=NUM_BINS - 1).unsqueeze(-1)

    def at(values: Tensor) -> Tensor:
        return values.gather(-1, index).squeeze(-1)

    left_x, left_y = at(xk), at(yk)
    width, height = at(xk[..., 1:] - xk[..., :-1]), at(yk[..., 1:] - yk[..., :-1])
    d0, d1 = at(derivatives), at(derivatives[..., 1:])
    slope = height / width
    curvature = d0 + d1 - 2.0 * slope
    if inverse:
        vertical = coordinate - left_y
        a = vertical * curvature + height * (slope - d0)
        b = height * d0 - vertical * curvature
        c = -slope * vertical
        radical = _sqrt_discriminant(a, b, c)
        # Choose the quadratic root without subtracting nearly equal numbers.
        # When a=0, b is positive and c/q is the exact linear limit. Safe inactive
        # denominators also keep backward/second derivatives free of 0/0.
        negative_b = b < 0.0
        q = -0.5 * (b + torch.where(negative_b, -radical, radical))
        safe_a = torch.where(negative_b, a, torch.ones_like(a))
        theta = torch.where(negative_b, q / safe_a, c / q)
    else:
        theta = (coordinate - left_x) / width

    cross = theta * (1.0 - theta)
    denominator = slope + curvature * cross
    # Write the interpolant as an identity plus a residual. In addition to
    # preserving the RQ formula this makes zero parameters bit-exact identity.
    residual = height * cross * ((d0 - slope) - curvature * theta) / denominator
    if inverse:
        mapped = coordinate + (left_x - left_y) + (width - height) * theta - residual
    else:
        mapped = coordinate + (left_y - left_x) + (height - width) * theta + residual
    derivative_mix = (slope + (d1 - slope) * theta.square()
                      + (d0 - slope) * (1.0 - theta).square())
    logdet = 2.0 * slope.log() + derivative_mix.log() - 2.0 * denominator.log()
    if inverse:
        logdet = -logdet
    # Endpoints belong to the identity branch as well: their prescribed
    # derivative is one, independent of clamp's endpoint subgradient convention.
    inside = (x > -TAIL_BOUND) & (x < TAIL_BOUND)
    outputs = torch.where(inside, mapped, x).to(inputs.dtype)
    return outputs, torch.where(inside, logdet, torch.zeros_like(logdet))


class ActNorm(nn.Module):
    """Per-channel affine transform with explicit once-only data initialization."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.log_scale = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.register_buffer("initialized", torch.tensor(False))
        # Python mirror avoids synchronizing a device scalar on every forward.
        self._is_initialized = False

    @torch.no_grad()
    def initialize(self, batch: Tensor) -> None:
        if self._is_initialized:
            raise RuntimeError("ActNorm is already initialized; reinitialization is forbidden")
        if batch.ndim != 4 or batch.shape[1] != self.bias.shape[1] or batch.shape[0] == 0:
            raise ValueError("ActNorm initialization requires a nonempty matching NCHW batch")
        if not bool(torch.isfinite(batch).all()):
            raise ValueError("ActNorm initialization batch must be finite")
        stats = batch.to(torch.float64)
        mean = stats.mean(dim=(0, 2, 3), keepdim=True)
        std = stats.var(dim=(0, 2, 3), correction=0, keepdim=True).sqrt().clamp_min(1e-6)
        self.bias.copy_(-mean)
        self.log_scale.copy_(-std.log())
        self.initialized.fill_(True)
        self._is_initialized = True

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs) -> None:
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)
        self._is_initialized = bool(self.initialized.item())

    def forward(self, inputs: Tensor, inverse: bool = False) -> tuple[Tensor, Tensor]:
        if not self._is_initialized:
            raise RuntimeError("ActNorm is uninitialized; call initialize(model, batch) explicitly")
        logdet = self.log_scale.to(torch.float64).sum() * inputs.shape[2] * inputs.shape[3]
        if inverse:
            outputs = inputs * (-self.log_scale).exp() - self.bias
            logdet = -logdet
        else:
            outputs = (inputs + self.bias) * self.log_scale.exp()
        return outputs, logdet.expand(inputs.shape[0])


class SplineCoupling(nn.Module):
    """The first channel half conditions an elementwise map of the second half."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels < 2 or channels % 2:
            raise ValueError("coupling requires a positive even number of channels")
        half = channels // 2
        self.conditioner = nn.Sequential(
            nn.Conv2d(half, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 1), nn.SiLU(),
            nn.Conv2d(32, half * PARAMETERS_PER_SCALAR, 3, padding=1),
        )
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    def forward(self, inputs: Tensor, inverse: bool = False) -> tuple[Tensor, Tensor]:
        fixed, transformed = inputs.chunk(2, dim=1)
        n, c, h, w = transformed.shape
        parameters = (self.conditioner(fixed).reshape(n, c, PARAMETERS_PER_SCALAR, h, w)
                      .permute(0, 1, 3, 4, 2))
        outputs, element_logdet = spline(transformed, parameters, inverse=inverse)
        return torch.cat((fixed, outputs), dim=1), element_logdet.flatten(1).sum(1)


class FlowBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.actnorm = ActNorm(channels)
        permutation = torch.arange(channels).roll(channels // 2)
        self.register_buffer("permutation", permutation)
        self.register_buffer("inverse_permutation", permutation.argsort())
        self.coupling = SplineCoupling(channels)

    def forward(self, inputs: Tensor, inverse: bool = False) -> tuple[Tensor, Tensor]:
        if inverse:
            outputs, coupling_logdet = self.coupling(inputs, inverse=True)
            outputs = outputs.index_select(1, self.inverse_permutation)
            outputs, norm_logdet = self.actnorm(outputs, inverse=True)
        else:
            outputs, norm_logdet = self.actnorm(inputs)
            outputs = outputs.index_select(1, self.permutation)
            outputs, coupling_logdet = self.coupling(outputs)
        return outputs, norm_logdet + coupling_logdet


def _validate_image(inputs: Tensor) -> None:
    if inputs.ndim != 4 or inputs.shape[1:] != (1, 28, 28) or inputs.shape[0] == 0:
        raise ValueError("expected nonempty (N, 1, 28, 28) data or external latent")
    if not inputs.is_floating_point():
        raise TypeError("data and latents must be floating point")


class SplineFlow(nn.Module):
    """Eight-block exact-density flow. Construction preserves global CPU RNG."""

    def __init__(self, seed: int = 42) -> None:
        super().__init__()
        self.seed = int(seed)
        # nn.Conv2d initializes with the default CPU generator. Install a private
        # generator's state only within a CPU-only fork; never call manual_seed
        # on torch itself (which would also seed devices).
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(generator.get_state())
            with torch.device("cpu"):
                self.stage1 = nn.ModuleList([FlowBlock(4) for _ in range(4)])
                self.stage2 = nn.ModuleList([FlowBlock(16) for _ in range(4)])
        # The public factory is always float32, regardless of ambient dtype.
        self.float()

    @property
    def initialized(self) -> bool:
        return all(block.actnorm._is_initialized for block in (*self.stage1, *self.stage2))

    def _require_initialized(self) -> None:
        if not self.initialized:
            raise RuntimeError("flow is uninitialized; call initialize(model, batch) explicitly")

    @torch.no_grad()
    def initialize(self, batch: Tensor) -> SplineFlow:
        _validate_image(batch)
        if any(block.actnorm._is_initialized for block in (*self.stage1, *self.stage2)):
            raise RuntimeError("flow initialization is once only; some or all ActNorms are initialized")
        if not bool(torch.isfinite(batch).all()):
            raise ValueError("initialization batch must be finite")
        hidden = squeeze(batch)
        for block in self.stage1:
            block.actnorm.initialize(hidden)
            hidden, _ = block(hidden)
        hidden = squeeze(hidden)
        for block in self.stage2:
            block.actnorm.initialize(hidden)
            hidden, _ = block(hidden)
        return self

    def forward(self, data: Tensor) -> tuple[Tensor, Tensor]:
        _validate_image(data)
        self._require_initialized()
        hidden = squeeze(data)
        logdet = torch.zeros(data.shape[0], dtype=torch.float64, device=data.device)
        for block in self.stage1:
            hidden, contribution = block(hidden)
            logdet = logdet + contribution
        hidden = squeeze(hidden)
        for block in self.stage2:
            hidden, contribution = block(hidden)
            logdet = logdet + contribution
        return hidden.reshape(data.shape[0], 1, 28, 28), logdet

    def inverse(self, latent: Tensor) -> tuple[Tensor, Tensor]:
        _validate_image(latent)
        self._require_initialized()
        hidden = latent.reshape(latent.shape[0], 16, 7, 7)
        logdet = torch.zeros(latent.shape[0], dtype=torch.float64, device=latent.device)
        for block in reversed(self.stage2):
            hidden, contribution = block(hidden, inverse=True)
            logdet = logdet + contribution
        hidden = unsqueeze(hidden)
        for block in reversed(self.stage1):
            hidden, contribution = block(hidden, inverse=True)
            logdet = logdet + contribution
        return unsqueeze(hidden), logdet

    def log_prob(self, data: Tensor) -> Tensor:
        latent, logdet = self(data)
        base = -0.5 * (latent.to(torch.float64).square() + math.log(2.0 * math.pi))
        return base.flatten(1).sum(1) + logdet

def new_model(seed: int = 42) -> SplineFlow:
    """Construct an uninitialized float32 CPU model without global RNG changes."""
    return SplineFlow(seed=seed)


@torch.no_grad()
def initialize(model: SplineFlow, real_dequant_centered_batch: Tensor) -> SplineFlow:
    """Initialize all ActNorms exactly once from the caller's prepared batch."""
    return model.initialize(real_dequant_centered_batch)


def log_prob(model: SplineFlow, data: Tensor) -> Tensor:
    return model.log_prob(data)


def loss(model: SplineFlow, data: Tensor) -> Tensor:
    """Uniform-dequantization upper-bound objective, in nats per dimension."""
    return (-log_prob(model, data) / DIMENSIONS + math.log(256.0)).mean()


def bpd(model: SplineFlow, data: Tensor) -> Tensor:
    return loss(model, data) / math.log(2.0)


def dequantize(gray: Tensor, uniform_noise: Tensor) -> Tensor:
    """Prepare rounded [0,1] grayscale using caller-supplied U[0,1) noise.

    No random draws, device transfers, clamping, or data mutation occur here.
    The runner is responsible for validating/routing its uniform noise bank.
    """
    if gray.shape != uniform_noise.shape or gray.device != uniform_noise.device:
        raise ValueError("grayscale and uniform noise must have matching shapes/devices")
    if not gray.is_floating_point() or not uniform_noise.is_floating_point():
        raise TypeError("grayscale and uniform noise must be floating point")
    return (torch.round(gray * 255.0) + uniform_noise) / 256.0 - 0.5


@torch.no_grad()
def generate(model: SplineFlow, passed_noise: Tensor) -> dict[str, Any]:
    """Invert exactly the supplied latent; return unclipped and display pixels."""
    centered, inverse_logdet = model.inverse(passed_noise)
    terminal = centered + 0.5
    return {
        "terminal": terminal,
        "samples": terminal.clamp(0.0, 1.0),
        "inverse_logdet": inverse_logdet,
        "metadata": {
            "inverse_coupling_steps": 8,
            "latent_shape": [1, 28, 28],
            "terminal_space": "unclipped_pixel",
        },
    }
