"""Conditional MNIST inpainting with a tiny neural cellular automaton.

Educational adaptation of https://distill.pub/2020/growing-ca/ , not a
reproduction: 16 dynamic channels, two fixed observed/mask channels, local
identity/Sobel perception, shared pointwise residual rule and asynchronous
updates. No living-cell mask, clean-image channel, labels or pretrained model.
"""
from __future__ import annotations

from contextlib import contextmanager
import gzip
import hashlib
import math
from pathlib import Path
import struct

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {'dynamic_channels': 16, 'static_channels': 2, 'hidden': 128,
          'perception': 'identity,SobelX/8,SobelY/8; zero padding; depthwise per channel',
          'update': 'state + .1*tanh(shared54->128 ReLU ->16)*Bernoulli(.5)',
          'output': 'channel0 clipped0..1; observed known pixels clamped exactly',
          'clip_derivative': '1 at exact0/1, zero strictly outside; explicit where, same forward hardclip',
          'initial_state': 'observed image +15zero hidden planes',
          'training_steps': [16, 24, 32], 'evaluation_steps': 32, 'stability_steps': 64,
          'training_count': 54000, 'validation_count': 6000, 'pilot_eval_count': 512,
          'monitor_count': 64, 'batch_size': 100, 'updates': 2400,
          'initialization_seed': 42, 'shuffle_seed': 42, 'training_seed': 43,
          'validation_damage_seed': 44, 'validation_update_seed': 45,
          'second_damage_seed': 46, 'second_update_seed': 47,
          'inspection_damage_seed': 48, 'inspection_update_seed': 49,
          'damage': 'one6..10square per image, centered on uniform ink>=.2 pixel; blank fallbackcenter',
          'loss': 'total missing-pixel squared error / actual missing-pixel count',
          'optimizer': 'Adam .001,betas(.9,.999),eps1e-8,noWD; global gradient clip1',
          'learning_rate': '.001 through1200 then cosine to.00001 at2400',
          'gradient_clip': 1., 'official_test_used': False,
          'quality_gate': 'both512tasks missingMSE >=10%betterthan64step harmonic; knownerror0;64stepMSE<=1.25*32step+1e-4',
          'novel_method_claimed': False, 'cpu_threads': 4}
MD5 = {'train-images-idx3-ubyte.gz': 'f68b3c2dcbeaaa9fbdd348bbdeb94873',
       'train-labels-idx1-ubyte.gz': 'd53e105ee54ea40749a09fcbcd1e9432'}


def file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _images(value, name='images', *, cpu=False):
    if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or value.ndim != 4
            or tuple(value.shape[1:]) != (1, 28, 28) or not len(value)
            or (cpu and value.device.type != 'cpu') or not bool(torch.isfinite(value).all())
            or not bool(((value >= 0) & (value <= 1)).all())):
        raise ValueError(f'{name}: expected nonempty finite float32 N1x28x28 in[0,1].')
    return value


def _observations(observed, known):
    _images(observed, 'observed')
    _images(known, 'known')
    if (known.shape != observed.shape or known.device != observed.device
            or not bool(((known == 0) | (known == 1)).all())
            or not bool((observed[known == 0] == 0).all())):
        raise ValueError('Known must be binary, aligned, and observed pixels zero inside holes.')


def initialize(observed, known):
    _observations(observed, known)
    return _initialize_unchecked(observed)


def _initialize_unchecked(observed):
    return torch.cat((observed, torch.zeros((len(observed), 15, 28, 28),
                        dtype=torch.float32, device=observed.device)), 1)


def clip_pixels(values):
    """Hard-clip forward, but explicitly keep derivative1 at exact boundaries.

    This avoids a zero-head dead start on runtimes whose clamp subgradient at
    zero is zero. Strictly out-of-range values still have derivative zero.
    """
    return torch.where(values < 0, torch.zeros_like(values),
                       torch.where(values > 1, torch.ones_like(values), values))


class NeuralCA(nn.Module):
    def __init__(self):
        super().__init__()
        identity = torch.tensor([[0., 0., 0.], [0., 1., 0.], [0., 0., 0.]])
        sobel = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8
        self.register_buffer('perception_kernel', torch.stack((identity, sobel, sobel.T))[:, None].repeat(18, 1, 1, 1))
        self.rule = nn.Sequential(nn.Conv2d(54, 128, 1), nn.ReLU(), nn.Conv2d(128, 16, 1))
        nn.init.zeros_(self.rule[-1].weight)
        nn.init.zeros_(self.rule[-1].bias)

    initialize = staticmethod(initialize)

    def _step(self, state, observed, known, update_mask):
        perception = F.conv2d(torch.cat((state, observed, known), 1), self.perception_kernel,
                              padding=1, groups=18)
        changed = state + .1 * torch.tanh(self.rule(perception)) * update_mask
        output = torch.where(known.bool(), observed, clip_pixels(changed[:, :1]))
        return torch.cat((output, changed[:, 1:]), 1)

    def forward(self, observed, known, updates):
        return rollout(self, observed, known, updates)['output']


def new_model():
    rng = torch.Generator(device='cpu').manual_seed(42)
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.set_rng_state(rng.get_state())
        return NeuralCA().float()


def rollout(model, observed, known, updates, record=()):
    _observations(observed, known)
    if (not isinstance(updates, torch.Tensor) or updates.dtype != torch.bool or updates.ndim != 5
            or not 1 <= len(updates) <= 128 or tuple(updates.shape[1:]) != tuple(observed.shape)
            or updates.device != observed.device or next(model.parameters()).device != observed.device):
        raise ValueError('Expected1..128 aligned same-device bool update-mask steps.')
    record = tuple(record)
    if any(type(s) is not int or not 0 <= s <= len(updates) for s in record) or len(set(record)) != len(record):
        raise ValueError('Snapshot steps must be unique integer indices in0..steps.')
    state, snapshots = _initialize_unchecked(observed), {}
    if 0 in record:
        snapshots[0] = state[:, :1].clone()
    for step, update in enumerate(updates, 1):
        state = model._step(state, observed, known, update)
        if step in record:
            snapshots[step] = state[:, :1].clone()
    return {'output': state[:, :1], 'state': state, 'snapshots': snapshots}


def corrupt(clean, rng):
    _images(clean, 'clean', cpu=True)
    ink = (clean[:, 0].flatten(1) >= .2).float()
    ink[ink.sum(1) == 0, 14 * 28 + 14] = 1
    center = torch.multinomial(ink, 1, generator=rng).flatten()
    size = torch.randint(6, 11, (len(clean),), generator=rng)
    y = torch.minimum((center // 28 - size // 2).clamp_min(0), 28 - size)
    x = torch.minimum((center % 28 - size // 2).clamp_min(0), 28 - size)
    rows, cols = torch.arange(28)[None, :, None], torch.arange(28)[None, None, :]
    hole = ((rows >= y[:, None, None]) & (rows < (y + size)[:, None, None])
            & (cols >= x[:, None, None]) & (cols < (x + size)[:, None, None]))
    known = (~hole[:, None]).float()
    return clean * known, known


def draw_updates(steps, count, rng):
    if type(steps) is not int or not 1 <= steps <= 128 or type(count) is not int or count < 1:
        raise ValueError('Positive image count and1..128steps required.')
    return torch.rand((steps, count, 1, 28, 28), generator=rng, device='cpu') < .5


def masked_errors(pred, clean, known):
    _images(pred, 'prediction')
    _images(clean, 'clean')
    _images(known, 'known')
    if (pred.shape != clean.shape or known.shape != clean.shape
            or pred.device != clean.device or known.device != clean.device
            or not bool(((known == 0) | (known == 1)).all())):
        raise ValueError('Prediction, clean and binary known mask must align.')
    hole = 1 - known.double()
    return ((pred.double() - clean.double()).square() * hole).flatten(1).sum(1), hole.flatten(1).sum(1)


@contextmanager
def evaluating(model):
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.inference_mode():
            yield
    finally:
        for module, mode in modes:
            module.training = mode


def evaluate(model, clean, observed, known, updates, steps=32, batch_size=100):
    if (type(steps) is not int or not 1 <= steps <= len(updates)
            or type(batch_size) is not int or batch_size < 1 or len(clean) != len(observed)
            or updates.shape[1] != len(clean)):
        raise ValueError('Invalid fixed evaluation task, steps or chunk size.')
    _images(clean, 'clean', cpu=True)
    _observations(observed, known)
    device = next(model.parameters()).device
    errors, counts, known_error = [], [], 0.
    with evaluating(model):
        for start in range(0, len(clean), batch_size):
            end = min(start + batch_size, len(clean))
            target, obs, mask = (v[start:end].to(device) for v in (clean, observed, known))
            result = rollout(model, obs, mask, updates[:steps, start:end].to(device))['output']
            sse, count = masked_errors(result, target, mask)
            if bool((count == 0).any()):
                raise ValueError('Each scored image requires a missing region.')
            errors.append(sse.cpu())
            counts.append(count.cpu())
            known_error = max(known_error, float(((result - obs).abs() * mask).max()))
    errors, counts = torch.cat(errors), torch.cat(counts)
    return {'missing_mse': float(errors.sum() / counts.sum()), 'pixel_count': int(counts.sum()),
            'known_max_abs_error': known_error, 'per_image_mse': (errors / counts).tolist()}


def harmonic_fill(observed, known, steps=64):
    _observations(observed, known)
    if type(steps) is not int or steps < 0:
        raise ValueError('Nonnegative integer Jacobi steps required.')
    kernel = observed.new_tensor([[0., .25, 0.], [.25, 0., .25], [0., .25, 0.]])[None, None]
    result = observed.clone()
    for _ in range(steps):
        result = torch.where(known.bool(), observed, F.conv2d(result, kernel, padding=1))
    return result


def train_step(model, optimizer, clean, rng):
    observed, known = corrupt(clean, rng)
    steps = CONFIG['training_steps'][int(torch.randint(3, (1,), generator=rng))]
    updates = draw_updates(steps, len(clean), rng)
    device = next(model.parameters()).device
    observed, known, target = (v.to(device) for v in (observed, known, clean))
    model.train()
    optimizer.zero_grad(set_to_none=True)
    pred = rollout(model, observed, known, updates.to(device))['output']
    loss = ((pred - target).square() * (1 - known)).sum() / (1 - known).sum()
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('Nonfinite objective; optimizer not advanced.')
    loss.backward()
    if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
        raise FloatingPointError('Missing/nonfinite gradient; optimizer not advanced.')
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return {'loss': float(loss.detach()), 'ca_steps': steps}


def _read_idx(path, shape):
    with Path(path).open('rb') as stream:
        if hashlib.file_digest(stream, 'md5').hexdigest() != MD5[Path(path).name]:
            raise ValueError('MNIST archive checksum differs.')
    with gzip.open(path, 'rb') as stream:
        header, dimensions = stream.read(4), stream.read(4 * len(shape))
        payload = stream.read()
    if (header != bytes((0, 0, 8, len(shape))) or struct.unpack('>' + 'I' * len(shape), dimensions) != shape
            or len(payload) != math.prod(shape)):
        raise ValueError('Malformed MNIST IDX archive.')
    return torch.from_numpy(np.frombuffer(payload, dtype=np.uint8).reshape(shape).copy())


def training_batches():
    rng = torch.Generator(device='cpu').manual_seed(42)
    return torch.cat([torch.randperm(54000, generator=rng) for _ in range(5)])[:240000].reshape(2400, 100)


def prepare(root=ROOT):
    data = Path(root) / 'mnist_data'
    clean = _read_idx(data / 'train-images-idx3-ubyte.gz', (60000, 28, 28)).float()[:, None] / 255
    labels = _read_idx(data / 'train-labels-idx1-ubyte.gz', (60000,)).long()
    order = torch.randperm(60000, generator=torch.Generator().manual_seed(42))
    validation_ids, training_ids = order[:6000].clone(), order[6000:].clone()
    val, val_labels = clean[validation_ids], labels[validation_ids]
    indices = torch.cat([torch.nonzero(val_labels[512:] == digit).flatten()[:2] + 512 for digit in range(10)])
    more = torch.tensor([i for i in range(512, 6000) if i not in set(indices.tolist())][:80], dtype=torch.long)
    probe_indices = torch.cat((indices, more))
    tasks = []
    for damage_seed, update_seed in ((44, 45), (46, 47)):
        observed, known = corrupt(val[:512], torch.Generator().manual_seed(damage_seed))
        updates = draw_updates(64, 512, torch.Generator().manual_seed(update_seed))
        tasks.append({'clean': val[:512], 'observed': observed, 'known': known, 'updates': updates})
    probe_clean = val[probe_indices]
    probe_observed, probe_known = corrupt(probe_clean, torch.Generator().manual_seed(48))
    return {'train_clean': clean[training_ids], 'validation_clean': val, 'validation_labels': val_labels,
            'training_ids': training_ids, 'validation_ids': validation_ids, 'batch_indices': training_batches(),
            'tasks': tasks, 'probe_indices': probe_indices, 'probe_clean': probe_clean,
            'probe_labels': val_labels[probe_indices], 'probe_observed': probe_observed, 'probe_known': probe_known,
            'probe_updates': draw_updates(64, 100, torch.Generator().manual_seed(49))}
