"""Scratch 16-level masked categorical diffusion; no pretrained codec.

Educational absorbing-mask adaptation of Austin et al. (2107.03006) and the
posterior/path formulation of Gat et al. (2407.15595), not a reproduction of
their models, full variational objectives, or reference Euler solver.

At time t a pixel is clean with probability t, otherwise MASK. Training uses
masked-pixel posterior cross entropy. Sampling uses 64 parallel reveal steps.
Uniform preassigned reveal times give conditional reveal probability h/(1-t)
for the linear path. Predicted endpoint categories are sampled from a CDF;
previously revealed pixels are never replaced. This is a finite-grid posterior
approximation, not exact simultaneous sampling from the true image joint law.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

LEVELS, MASK, STEPS = 16, 16, 64
CONFIG = {'family': 'absorbing_mask_categorical_diffusion', 'levels': LEVELS,
          'mask_id': MASK, 'patch': 2, 'patch_count': 196, 'pixel_embedding': 32,
          'width': 128, 'heads': 4, 'blocks': 4, 'feedforward': 512,
          'attention': 'explicit bidirectional scaled dot product, no dropout',
          'normalization': 'pre-LayerNorm', 'time': 'continuous t, sinusoidal32 then MLP128',
          'zero_initial_head': True, 'initial_seed': 42,
          'path': 'independent pixel clean with probability t, otherwiseMASK',
          'training_time': 'private CPU uniform[0,1)', 'sampling_steps': STEPS,
          'sampler': 'preassigned uniform reveal times; categorical CDF once per revealed pixel',
          'generation_randomness': 'per-row SHA256 of all784 stored Gaussian float32 bytes -> privateCPU generator; two uniform784 planes',
          'initial_state': 'allMASK16', 'temperature': 1., 'guidance': False,
          'topk_or_rejection': False, 'pretrained_weights': False,
          'metric': 'masked posterior cross entropy, not exact NLL, accuracy, or image quality'}


def _codes(value, allow_mask=True):
    if (not isinstance(value, torch.Tensor) or value.dtype != torch.long or value.ndim != 4
            or tuple(value.shape[1:]) != (1, 28, 28) or not len(value)
            or not bool(((value >= 0) & (value <= (MASK if allow_mask else LEVELS - 1))).all())):
        raise ValueError('Expected nonempty integer N1x28x28 categorical pixels.')
    return value


def quantize(gray):
    if (gray.dtype != torch.float32 or gray.device.type != 'cpu' or gray.ndim != 4
            or tuple(gray.shape[1:]) != (1, 28, 28) or not len(gray)
            or not bool(torch.isfinite(gray).all()) or not bool(((gray >= 0) & (gray <= 1)).all())):
        raise ValueError('Expected finite original CPU float32 grayscale images.')
    if not torch.equal((gray * 255).round() / 255, gray):
        raise ValueError('Require the original 8-bit MNIST pixel grid.')
    return (gray * (LEVELS - 1)).round().long()


def decode(tokens):
    return _codes(tokens, allow_mask=False).float() / (LEVELS - 1)


def corrupt(clean, times, uniforms):
    _codes(clean, allow_mask=False)
    if (times.shape != (len(clean),) or times.dtype != torch.float32
            or times.device != clean.device or uniforms.shape != clean.shape
            or uniforms.dtype != torch.float32 or uniforms.device != clean.device
            or not bool(torch.isfinite(times).all()) or not bool(((times >= 0) & (times <= 1)).all())
            or not bool(torch.isfinite(uniforms).all()) or not bool(((uniforms >= 0) & (uniforms < 1)).all())):
        raise ValueError('Invalid path times or uniforms.')
    return torch.where(uniforms < times[:, None, None, None], clean, torch.full_like(clean, MASK))


def draw_training(clean, rng):
    _codes(clean, allow_mask=False)
    if clean.device.type != 'cpu':
        raise ValueError('Training corruption uses a private CPU stream.')
    times = torch.rand((len(clean),), generator=rng, dtype=torch.float32)
    uniforms = torch.rand(clean.shape, generator=rng, dtype=torch.float32)
    return corrupt(clean, times, uniforms), times


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_attention = nn.LayerNorm(128)
        self.qkv = nn.Linear(128, 384)
        self.projection = nn.Linear(128, 128)
        self.norm_feedforward = nn.LayerNorm(128)
        self.feedforward = nn.Sequential(nn.Linear(128, 512), nn.GELU(), nn.Linear(512, 128))

    def forward(self, x):
        n, length, _ = x.shape
        q, k, v = self.qkv(self.norm_attention(x)).reshape(n, length, 3, 4, 32).permute(2, 0, 3, 1, 4)
        weights = (q @ k.transpose(-1, -2) * (32 ** -.5)).softmax(-1)
        attended = (weights @ v).transpose(1, 2).reshape(n, length, 128)
        x = x + self.projection(attended)
        return x + self.feedforward(self.norm_feedforward(x))


class MaskedTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(17, 32)
        self.input_projection = nn.Linear(128, 128)
        self.position = nn.Parameter(torch.empty(1, 196, 128))
        nn.init.normal_(self.position, 0., .02)
        self.time_mlp = nn.Sequential(nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 128))
        self.blocks = nn.ModuleList([Block() for _ in range(4)])
        self.output_norm = nn.LayerNorm(128)
        self.head = nn.Linear(128, 4 * LEVELS)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, codes, times):
        _codes(codes)
        if (codes.device != self.embedding.weight.device or times.device != codes.device
                or times.shape != (len(codes),) or times.dtype != torch.float32
                or not bool(torch.isfinite(times).all()) or not bool(((times >= 0) & (times <= 1)).all())):
            raise ValueError('Require same-device categorical pixels and continuous float32 times.')
        n = len(codes)
        pixels = self.embedding(codes[:, 0])
        patches = pixels.reshape(n, 14, 2, 14, 2, 32).permute(0, 1, 3, 2, 4, 5).reshape(n, 196, 128)
        frequency = torch.exp(-math.log(10000) * torch.arange(16, device=codes.device, dtype=torch.float32) / 16)
        angle = 1000 * times[:, None] * frequency[None]
        condition = self.time_mlp(torch.cat((angle.cos(), angle.sin()), -1))
        hidden = self.input_projection(patches) + self.position + condition[:, None]
        for block in self.blocks:
            hidden = block(hidden)
        logits = self.head(self.output_norm(hidden)).reshape(n, 14, 14, 2, 2, LEVELS)
        return logits.permute(0, 5, 1, 3, 2, 4).reshape(n, LEVELS, 28, 28)


def new_model():
    generator = torch.Generator(device='cpu').manual_seed(42)
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.set_rng_state(generator.get_state())
        return MaskedTransformer().float()


def loss_parts(logits, target, corrupted):
    _codes(target, allow_mask=False)
    _codes(corrupted)
    if (logits.shape != (len(target), LEVELS, 28, 28) or logits.dtype != torch.float32
            or logits.device != target.device or target.device != corrupted.device):
        raise ValueError('Invalid posterior logits/targets.')
    error = F.cross_entropy(logits, target[:, 0], reduction='none')
    masked = corrupted[:, 0] == MASK
    return (error * masked).sum(), masked.sum()


def generation_streams(noise):
    if (noise.dtype != torch.float32 or noise.device.type != 'cpu' or noise.ndim != 4
            or tuple(noise.shape[1:]) != (1, 28, 28) or not len(noise)
            or not bool(torch.isfinite(noise).all())):
        raise ValueError('Expected passed finite native CPU Gaussian-bank rows.')
    seeds, planes = [], []
    for row in noise:
        digest = hashlib.sha256(row.contiguous().numpy().tobytes()).digest()
        seed = int.from_bytes(digest[:8], 'little') & ((1 << 63) - 1)
        seeds.append(seed)
        planes.append(torch.rand((2, 1, 28, 28), generator=torch.Generator().manual_seed(seed)))
    values = torch.stack(planes)
    return values[:, 0], values[:, 1], torch.tensor(seeds, dtype=torch.long)


def categorical(probabilities, uniforms):
    if (probabilities.shape[:-1] != uniforms.shape or probabilities.shape[-1] != LEVELS
            or not bool(torch.isfinite(probabilities).all())
            or not bool((probabilities >= 0).all())
            or not bool(((uniforms >= 0) & (uniforms < 1)).all())):
        raise ValueError('Invalid categorical probabilities/uniforms.')
    total = probabilities.double().sum(-1, keepdim=True)
    if not bool(torch.allclose(total, torch.ones_like(total), atol=1e-6, rtol=1e-6)):
        raise ValueError('Categorical probabilities must sum to one.')
    cdf = (probabilities.double() / total).cumsum(-1)
    cdf[..., -1] = 1.
    return (uniforms[..., None] >= cdf).sum(-1).clamp(max=LEVELS - 1)


@contextmanager
def evaluating(model):
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.inference_mode():
            yield
    finally:
        for module, training in modes:
            module.training = training


@torch.no_grad()
def generate(model, noise, steps=STEPS):
    if steps != STEPS or type(steps) is not int:
        raise ValueError('The declared sampler uses exactly64 steps.')
    if next(model.parameters()).device.type != 'cpu':
        raise ValueError('Portable generation is CPU only.')
    reveal_uniforms, token_uniforms, seeds = generation_streams(noise)
    tokens = torch.full(noise.shape, MASK, dtype=torch.long)
    counts = []
    with evaluating(model):
        for index in range(STEPS):
            times = torch.full((len(noise),), index / STEPS, dtype=torch.float32)
            probabilities = model(tokens, times).softmax(1).permute(0, 2, 3, 1)
            proposals = categorical(probabilities, token_uniforms[:, 0]).unsqueeze(1)
            reveal = (tokens == MASK) & (reveal_uniforms < (index + 1) / STEPS)
            tokens = torch.where(reveal, proposals, tokens)
            counts.append(reveal.flatten(1).sum(1))
    _codes(tokens, allow_mask=False)
    return {'samples': decode(tokens), 'tokens': tokens, 'revealed_per_step': torch.stack(counts),
            'sampling_seed_ids': seeds, 'metadata': {'steps': STEPS, 'levels': LEVELS, 'initial': 'allMASK16'}}
