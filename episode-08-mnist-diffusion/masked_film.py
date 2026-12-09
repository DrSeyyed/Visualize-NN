"""Lossless full-batch recording of the user-approved masked RAW recipe.

No search, tuning, new data or new noise bank: replay exactly the frozen pilot,
require bit-identical RAW/EMA/Adam/private43 at all 21 existing checkpoints,
and keep every intervening RAW float32 state for the 2400-frame film.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import four_masked_experiment as e

FOLDER = Path(__file__).resolve().parent
OUTPUT = FOLDER / 'code/masked_film_v1'
PROTOTYPE_FREEZE = '29ef611c02d2c1cd32a1931bda25083ac6fe45b9ae7a095d5a62820a4390e10e'
STAGES = (0, 16, 32, 48, 64)


def schema(state):
    result, offset = [], 0
    for name, value in state.items():
        if value.dtype != torch.float32 or value.device.type != 'cpu':
            raise ValueError('Film state must contain only native CPU float32 tensors.')
        stop = offset + value.numel()
        result.append({'name': name, 'shape': list(value.shape), 'start': offset, 'stop': stop})
        offset = stop
    return result


def flatten(state, layout):
    if schema(state) != layout:
        raise ValueError('Parameter names, shapes, order or dtype changed.')
    return np.concatenate([state[row['name']].numpy().reshape(-1) for row in layout])


def unflatten(values, layout):
    if values.dtype != np.float32 or values.ndim != 1 or values.size != layout[-1]['stop']:
        raise ValueError('Invalid lossless parameter vector.')
    return {row['name']: torch.from_numpy(values[row['start']:row['stop']].copy()).reshape(row['shape'])
            for row in layout}


def equal_tree(actual, expected):
    """Exact optimizer/RNG comparison, including scalar tensor dtype and shape."""
    if isinstance(expected, torch.Tensor):
        return (isinstance(actual, torch.Tensor) and actual.shape == expected.shape
                and actual.dtype == expected.dtype
                and torch.equal(actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8)))
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(equal_tree(actual[k], v) for k, v in expected.items())
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(equal_tree(a, b) for a, b in zip(actual, expected))
    return actual == expected


def probe_index(step):
    if type(step) is not int or not 0 <= step <= 2400:
        raise ValueError('Step must be 0..2400.')
    return 0 if step == 0 else (step - 1) // 24


@torch.no_grad()
def reveal_stages(model, noise):
    """Instrument, without changing, the frozen CPU categorical sampler."""
    if next(model.parameters()).device.type != 'cpu':
        raise ValueError('Film sampling is the declared native CPU float32 sampler.')
    reveal_u, token_u, _ = e.method.generation_streams(noise)
    tokens = torch.full(noise.shape, e.method.MASK, dtype=torch.long)
    images = [tokens.clone()]
    with e.method.evaluating(model):
        for index in range(64):
            times = torch.full((len(noise),), index / 64, dtype=torch.float32)
            p = model(tokens, times).softmax(1).permute(0, 2, 3, 1)
            proposed = e.method.categorical(p, token_u[:, 0]).unsqueeze(1)
            reveal = (tokens == 16) & (reveal_u < (index + 1) / 64)
            tokens = torch.where(reveal, proposed, tokens)
            if index + 1 in STAGES:
                images.append(tokens.clone())
    return torch.stack(images, 1).to(torch.uint8)


def _prototype():
    if e.sha(e.OUTPUT / 'freeze.json') != PROTOTYPE_FREEZE:
        raise ValueError('Original approved prototype freeze changed.')
    # Validates producer, source pins, all fixed inputs/states and historical assets.
    e.load_generator('raw')
    return torch.load(e.OUTPUT / 'pilot.pt', map_location=e.cpu_storage, weights_only=True)


def record(*, authorized=False, gpu_released=False):
    if not authorized:
        raise PermissionError('Explicit episode production authorization required.')
    if OUTPUT.exists():
        raise FileExistsError('Never replace a completed or partial recording.')
    e.runtime._require_cuda_release(gpu_released)
    with e.runtime.cuda_runtime(gpu_released=True):
        pilot = _prototype()
        watched = dict(pilot['report']['protected_assets_unchanged'])
        watched.update({str(p): e.sha(p) for p in e.OUTPUT.rglob('*') if p.is_file()})
        watched[str(Path(__file__).resolve())] = e.sha(Path(__file__))
        raw = e.method.new_model().to('cuda:0')
        ema = copy.deepcopy(raw).eval().requires_grad_(False)
        optimizer, rng = e.optimizer_for(raw), torch.Generator().manual_seed(43)
        layout = schema(e.runtime.cpu_clone(raw.state_dict()))
        if layout[-1]['stop'] != 864480:
            raise ValueError('Expected approved 864480-parameter Transformer.')
        OUTPUT.mkdir(exist_ok=False)
        declaration = {'version': 1, 'user_request': 'Approved sample grid; make Episode8 and local video',
            'selection': 'final RAW recipe used in approved final_raw_all100.png, no quality-win claim',
            'historical_quality_gate_retained': True, 'fresh730044_used': False,
            'official_test_used': False, 'prototype_freeze_sha256': PROTOTYPE_FREEZE,
            'sources': {str(FOLDER / n): h for n, h in e.fingerprint()['sources_sha256'].items()},
            'protected': watched, 'layout': layout, 'weights_shape': [2401, layout[-1]['stop']],
            'batch_size': 100, 'fps': 24, 'seconds': 100, 'training_count': 5277,
            'validation_count': 565, 'state_selection': 'RAW',
            'monitor': 'first100 held-out validation rows, same private44 fixed corruption',
            'metric': 'posterior CE nats per MASK pixel, not accuracy or semantic image quality',
            'generation': 'frozen CPU sampler64; existing known100 noise rows; each held24 frames',
            'stages': list(STAGES)}
        e.write_json(OUTPUT / 'declaration.json', declaration)
        weights = np.lib.format.open_memmap(OUTPUT / 'weights.npy', mode='w+', dtype=np.float32,
                                           shape=tuple(declaration['weights_shape']))
        batch_ce = np.full(2401, np.nan, dtype=np.float64)
        monitor_ce = np.empty(2401, dtype=np.float64)
        full_ce = np.full(2401, np.nan, dtype=np.float64)
        state_hashes, checks = [], []
        started = time.perf_counter()

        def save(step):
            state = e.runtime.cpu_clone(raw.state_dict())
            weights[step] = flatten(state, layout)
            state_hashes.append(e.d._state_sha256(state))
            monitor_ce[step] = e.evaluate(raw, *(pilot['validation' + suffix][:100]
                for suffix in ('_tokens', '_corrupted', '_times')))['posterior_ce_nats_per_masked_pixel']
            if step % 120 == 0:
                checkpoint = torch.load(e.OUTPUT / f'checkpoint_{step:04d}.pt',
                                        map_location=e.cpu_storage, weights_only=True)
                if (not equal_tree(state, checkpoint['raw_state'])
                        or not equal_tree(e.runtime.cpu_clone(ema.state_dict()), checkpoint['ema_state'])
                        or not equal_tree(e.runtime.cpu_clone(optimizer.state_dict()), checkpoint['optimizer'])
                        or not torch.equal(rng.get_state(), checkpoint['training_rng_state'])):
                    raise ValueError(f'Exact prototype replay diverged at batch{step}.')
                value = e.evaluate(raw, *(pilot['validation' + s] for s in ('_tokens', '_corrupted', '_times')))
                if value != checkpoint['metric']['raw']:
                    raise ValueError('Full fixed-validation metric diverged.')
                full_ce[step] = value['posterior_ce_nats_per_masked_pixel']
                checks.append({'step': step, 'raw_ema_adam_private43_exact': True,
                               'full_validation_exact': True, 'raw_state_sha256': state_hashes[-1]})
                weights.flush()
                print(f'EXACT RECORD {step}/2400 / CE {value["posterior_ce_nats_per_masked_pixel"]:.6f}'
                      f' / elapsed {time.perf_counter()-started:.1f}s', flush=True)

        save(0)
        for step, indices in enumerate(pilot['batch_indices'], 1):
            optimizer.param_groups[0]['lr'] = e.parent.o.learning_rate(step)
            result = e.train_update(raw, optimizer, pilot['training_tokens'][indices], rng)
            e.parent.o.update_ema(ema, raw)
            batch_ce[step] = result['posterior_ce']
            save(step)
        weights.flush()
        del weights
        np.savez(OUTPUT / 'metrics.npz', batch_ce=batch_ce, monitor_ce=monitor_ce,
                 full_validation_ce=full_ce, probe_indices=np.array([probe_index(i) for i in range(2401)]))
        e.runtime.verify_hashes(watched)
        result = {**declaration, 'state_sha256': state_hashes, 'anchor_checks': checks,
                  'recording_seconds': time.perf_counter() - started,
                  'artifacts': {n: e.sha(OUTPUT / n) for n in ('weights.npy', 'metrics.npz')}}
        e.write_json(OUTPUT / 'recorded.json', result)
        return result


def sample():
    if (OUTPUT / 'recording.json').exists() or (OUTPUT / 'reveal_stages.npy').exists():
        raise FileExistsError('Never replace film sampling evidence.')
    recorded = json.loads((OUTPUT / 'recorded.json').read_text(encoding='utf-8'))
    for name, digest in recorded['artifacts'].items():
        if e.sha(OUTPUT / name) != digest:
            raise ValueError('Recorded weight/metric cache changed.')
    e.runtime.verify_hashes(recorded['protected'])
    with e.runtime.cpu_runtime():
        pilot = _prototype()
        weights = np.load(OUTPUT / 'weights.npy', mmap_mode='r', allow_pickle=False)
        stages = np.lib.format.open_memmap(OUTPUT / 'reveal_stages.npy', mode='w+', dtype=np.uint8,
                                           shape=(2401, 5, 28, 28))
        model = e.method.new_model().eval().requires_grad_(False)
        started = time.perf_counter()
        for step in range(2401):
            state = unflatten(weights[step], recorded['layout'])
            if e.d._state_sha256(state) != recorded['state_sha256'][step]:
                raise ValueError('Per-batch weight hash differs.')
            model.load_state_dict(state, strict=True)
            row = probe_index(step)
            noise = pilot['generation_noise'][row:row + 1]
            result = reveal_stages(model, noise)
            if step in (0, 1, 24, 25, 1200, 2400):
                oracle = e.method.generate(model, noise)
                if not torch.equal(result[:, -1].long(), oracle['tokens']):
                    raise ValueError('Instrumented sampler differs from frozen generator.')
            stages[step] = result[0, :, 0].numpy()
            if step % 120 == 0:
                stages.flush()
                print(f'CPU REVEAL {step}/2400 / {time.perf_counter()-started:.1f}s', flush=True)
        stages.flush()
        del stages
        artifacts = {**recorded['artifacts'], 'reveal_stages.npy': e.sha(OUTPUT / 'reveal_stages.npy')}
        e.runtime.verify_hashes(recorded['protected'])
        result = {**recorded, 'artifacts': artifacts, 'sampling_seconds': time.perf_counter() - started,
                  'sampler_exact_oracle_checks': [0, 1, 24, 25, 1200, 2400],
                  'every_batch_once': True, 'interpolated_states': False}
        e.write_json(OUTPUT / 'recording.json', result)
        return result


def verify_recording(full=True):
    body = json.loads((OUTPUT / 'recording.json').read_text(encoding='utf-8'))
    if (body['weights_shape'] != [2401, 864480] or len(body['state_sha256']) != 2401
            or [c['step'] for c in body['anchor_checks']] != list(range(0, 2401, 120))):
        raise ValueError('Incomplete frame/state evidence.')
    for name, digest in body['artifacts'].items():
        if e.sha(OUTPUT / name) != digest:
            raise ValueError(f'Artifact bytes changed: {name}')
    e.runtime.verify_hashes(body['protected'])
    weights = np.load(OUTPUT / 'weights.npy', mmap_mode='r', allow_pickle=False)
    stages = np.load(OUTPUT / 'reveal_stages.npy', mmap_mode='r', allow_pickle=False)
    metrics = np.load(OUTPUT / 'metrics.npz', allow_pickle=False)
    if (weights.shape != (2401, 864480) or weights.dtype != np.float32
            or stages.shape != (2401, 5, 28, 28) or stages.dtype != np.uint8
            or not np.all(stages[:, 0] == 16) or not np.all(stages[:, -1] < 16)
            or not np.array_equal(metrics['probe_indices'], [probe_index(i) for i in range(2401)])):
        raise ValueError('Malformed states, probes or reveals.')
    for a, b in zip(range(4), range(1, 5)):
        if not np.all((stages[:, a] == 16) | (stages[:, a] == stages[:, b])):
            raise ValueError('Committed pixels were replaced.')
    if full:
        for step in range(2401):
            if e.d._state_sha256(unflatten(weights[step], body['layout'])) != body['state_sha256'][step]:
                raise ValueError('State hash mismatch.')
    return body


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('record', 'sample', 'verify'))
    parser.add_argument('--authorized', action='store_true')
    parser.add_argument('--gpu-released', action='store_true')
    args = parser.parse_args()
    value = (record(authorized=args.authorized, gpu_released=args.gpu_released) if args.phase == 'record'
             else sample() if args.phase == 'sample' else verify_recording())
    print(json.dumps({k: value[k] for k in ('weights_shape', 'artifacts') if k in value}), flush=True)
