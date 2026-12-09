"""Fixed-budget spline-density experiment; no training or device queries on import."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import torch

import diffusion as d
import four_wgan_gp as parent
import four_patch_transformer_cuda as runtime
import four_spline_flow as spline

FOLDER = Path(__file__).resolve().parent
OUTPUT = FOLDER / 'code/fours_spline_flow_v1'
PLAN = FOLDER / 'code/spline_flow_plan.json'
SOURCE_NAMES = ('four_spline_flow.py', 'test_four_spline_flow.py',
                'four_spline_experiment.py', 'test_four_spline_runner.py')
CONFIG = {'experiment': 'fours_spline_flow_v1', 'updates': 2400, 'batch_size': 100,
          'checkpoint_every': 120, 'states': 21, 'training_count': 5277, 'validation_count': 565,
          'objective': 'mean(-log_prob/784+log(256)), uniform-dequantized nats/dim',
          'metric': 'fixed-draw Monte Carlo estimate of uniform-dequantization NLL upper-bound objective, not exact discrete NLL or accuracy',
          'dequantization': '(round(255*original_gray)+uniform)/256-0.5; no binarization',
          'private_cpu_seeds': {'training': 43, 'validation': 44, 'initialization': 45, 'final_training_eval': 46},
          'initialization': 'CPU42 weights; explicit ActNorm on first stored real batch with separate private45',
          'optimizer': 'Adam', 'betas': [.9, .999], 'epsilon': 1e-8, 'weight_decay': 0.,
          'learning_rate': '.001 for1..1200, cosine to1e-5 at2400', 'gradient_clipping': False,
          'ema': .995, 'sampler': 'single inverse composition; all784 stored Gaussian coordinates',
          'terminal': 'raw pixels +0.5 retained; display clamp[0,1] only',
          'generation_seed': 730041, 'generation_count': 100, 'known200_seed': 730043,
          'reserved_seed': 730044, 'reserved_seed_drawn': False, 'selection': 'fixed final RAW and EMA',
          'pretrained_weights': False, 'data_curation': False, 'official_test_used': False,
          'AMP': False, 'TF32': False, 'training_runtime': 'torch2.11.0+cu128, deterministic CUDA'}


def sha(path):
    return parent.p.file_sha256(Path(path))


def fingerprint():
    sources = {name: sha(FOLDER / name) for name in SOURCE_NAMES}
    body = {'sources_sha256': sources, 'config': CONFIG, 'model_config': spline.CONFIG}
    return {**body, 'source_fingerprint': hashlib.sha256(d._json_bytes(body)).hexdigest()}


def verify_plan(expected_sha, source_pins):
    if (not isinstance(expected_sha, str) or len(expected_sha) != 64 or sha(PLAN) != expected_sha
            or not isinstance(source_pins, dict) or set(source_pins) != set(SOURCE_NAMES)):
        raise ValueError('Freeze the exact plan and all four producer/test hashes first.')
    actual = fingerprint()
    if actual['sources_sha256'] != source_pins:
        raise ValueError('Frozen producer/test bytes changed.')
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    if (plan['config'] != CONFIG or plan['model_config'] != spline.CONFIG
            or plan.get('source_pins') != source_pins):
        raise ValueError('Declaration differs from the implementation.')
    return actual


def cpu_storage(storage, location):
    if location != 'cpu':
        raise ValueError('Expected native CPU serialized storage.')
    return storage


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def write_pt(path, value):
    with Path(path).open('xb') as stream:
        torch.save(value, stream)
    # Catch unsupported scalar metadata at the producer, before freezing a cache.
    torch.load(path, map_location=cpu_storage, weights_only=True)


def dequantize(gray, rng):
    if (gray.device.type != 'cpu' or gray.dtype != torch.float32 or gray.ndim != 4
            or tuple(gray.shape[1:]) != (1, 28, 28) or not len(gray)
            or not bool(torch.isfinite(gray).all()) or not bool(((gray >= 0) & (gray <= 1)).all())):
        raise ValueError('Expected finite original CPU grayscale images.')
    byte = (gray * 255).round()
    if not torch.equal(byte / 255, gray):
        raise ValueError('Input is not the original 8-bit MNIST grayscale grid.')
    uniform = torch.rand(gray.shape, generator=rng, dtype=torch.float32, device='cpu')
    return (byte + uniform) / 256 - .5


def prepare():
    ready = parent.prepare()
    inputs = {name: value.clone() for name, value in ready['inputs'].items()}
    inputs['batch_indices'] = inputs['batch_indices'][:2400].clone()
    training, validation = ready['training_gray'], ready['validation_gray']
    inputs['validation_dequantized'] = dequantize(validation, torch.Generator().manual_seed(44))
    inputs['initialization_dequantized'] = dequantize(training[inputs['batch_indices'][0]], torch.Generator().manual_seed(45))
    inputs['training_eval_dequantized'] = dequantize(training, torch.Generator().manual_seed(46))
    protected = dict(ready['protected'])
    # The completed OT experiment is immutable historical evidence, including
    # its metadata-only derivatives and every already-exposed comparison bank.
    for path in (FOLDER / 'code/fours_otcfm_v1').rglob('*'):
        if path.is_file():
            protected[str(path)] = sha(path)
    for name in ('four_otcfm.py', 'test_four_otcfm.py', 'four_ot_assignment.py',
                 'test_four_ot_assignment.py', 'four_otcfm_checkpoint_io.py',
                 'test_four_otcfm_checkpoint_io.py', 'four_otcfm_comparison.py',
                 'test_four_otcfm_comparison.py', 'test_four_otcfm_recorded.py',
                 'four_otcfm_recorded_audit.py', 'code/otcfm_plan.json',
                 'code/otcfm_original_artifacts_sha256.json', 'code/fours_otcfm_recorded_validation_audit.json'):
        protected[str(FOLDER / name)] = sha(FOLDER / name)
    runtime.verify_hashes(protected)
    return {'training_gray': training, 'inputs': inputs, 'protected': protected}


def portable(state):
    model = spline.new_model()
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def evaluate(model, fixed, chunk_size=100):
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('Positive evaluation chunk size required.')
    device = next(model.parameters()).device
    total, count = 0., 0
    with runtime.evaluating(model):
        for start in range(0, len(fixed), chunk_size):
            x = fixed[start:start + chunk_size].to(device)
            lp = spline.log_prob(model, x)
            if lp.shape != (len(x),) or not bool(torch.isfinite(lp).all()):
                raise ValueError('Non-finite or incorrectly shaped density.')
            total += (-lp.double() / 784 + math.log(256)).sum().item()
            count += len(x)
    if not count:
        raise ValueError('Nonempty fixed data required.')
    nats = total / count
    return {'dequantized_nll_upper_bound_nats_per_dim': nats, 'bits_per_dim_bound': nats / math.log(2)}


def new_optimizer(model):
    return torch.optim.Adam(model.parameters(), lr=.001, betas=(.9, .999), eps=1e-8, weight_decay=0.)


def train_update(model, optimizer, gray, rng):
    model.train()
    x = dequantize(gray, rng).to(next(model.parameters()).device)
    optimizer.zero_grad(set_to_none=True)
    loss = (-spline.log_prob(model, x) / 784 + math.log(256)).mean()
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('Non-finite density objective before backward.')
    loss.backward()
    for param in model.parameters():
        if param.grad is None or not bool(torch.isfinite(param.grad).all()):
            raise FloatingPointError('Missing/non-finite gradient before Adam; no update applied.')
    optimizer.step()
    return float(loss.detach())


def run(*, authorized=False, gpu_released=False, plan_sha=None, source_pins=None):
    if not authorized:
        raise PermissionError('Explicit training authorization required.')
    source = verify_plan(plan_sha, source_pins)
    if OUTPUT.exists():
        raise FileExistsError('Never overwrite or rerun an exposed trial: ' + str(OUTPUT))
    runtime._require_cuda_release(gpu_released)
    with runtime.cuda_runtime(gpu_released=True):
        ready = prepare()
        declaration = json.loads(PLAN.read_text(encoding='utf-8'))
        actual_inputs = {k: d._tensor_sha256(v) for k, v in ready['inputs'].items()}
        if (declaration.get('fixed_input_sha256') != actual_inputs
                or declaration.get('initial_batch_indices_sha256') != d._tensor_sha256(ready['inputs']['batch_indices'][0])):
            raise ValueError('Declared fixed split/schedule/dequantization tasks changed before initialization.')
        watched = {**ready['protected'], str(PLAN): plan_sha,
                   **{str(FOLDER / name): digest for name, digest in source_pins.items()}}
        model = spline.new_model().to('cuda:0')
        spline.initialize(model, ready['inputs']['initialization_dequantized'].to('cuda:0'))
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        optimizer, rng = new_optimizer(model), torch.Generator(device='cpu').manual_seed(43)
        report = {**source, 'plan_sha256': plan_sha, 'parameters': sum(p.numel() for p in model.parameters()),
                  'input_sha256': {k: d._tensor_sha256(v) for k, v in ready['inputs'].items()},
                  'protected_assets_unchanged': watched, 'official_test_used': False,
                  'initialization_image_presentations': 100, 'optimizer_image_presentations': 240000,
                  'history': [], 'updates': 2400, 'batch_size': 100}
        OUTPUT.mkdir(exist_ok=False)
        write_json(OUTPUT / 'declaration.json', report)
        write_pt(OUTPUT / 'declared_inputs.pt', ready['inputs'])
        states = {'raw': [], 'ema': []}
        started = time.perf_counter()

        def record(step, training_loss=None):
            if fingerprint() != source:
                raise ValueError('Producer/test source changed after launch.')
            row = {'step': step, 'learning_rate': .001 if not step else parent.o.learning_rate(step),
                   'training_nats_per_dim': training_loss,
                   **{kind: evaluate(value, ready['inputs']['validation_dequantized'])
                      for kind, value in (('raw', model), ('ema', ema))}}
            report['history'].append(row)
            raw, averaged = runtime.cpu_clone(model.state_dict()), runtime.cpu_clone(ema.state_dict())
            for kind, state in (('raw', raw), ('ema', averaged)):
                states[kind].append({'step': step, 'state': state, 'state_sha256': d._state_sha256(state)})
            write_pt(OUTPUT / f'checkpoint_{step:04d}.pt',
                     {'step': step, 'raw_state': raw, 'ema_state': averaged,
                      'optimizer': runtime.cpu_clone(optimizer.state_dict()),
                      'training_rng_state': rng.get_state().clone(), 'metric': row,
                      'source_fingerprint': source['source_fingerprint']})
            print(json.dumps(row), flush=True)

        record(0)
        for step, indices in enumerate(ready['inputs']['batch_indices'], 1):
            optimizer.param_groups[0]['lr'] = parent.o.learning_rate(step)
            loss = train_update(model, optimizer, ready['training_gray'][indices], rng)
            parent.o.update_ema(ema, model)
            if step % 120 == 0:
                record(step, loss)
        torch.cuda.synchronize()
        report['training_and_checkpoints_seconds'] = time.perf_counter() - started
        report['final_training_fixed_task'] = {kind: evaluate(value, ready['inputs']['training_eval_dequantized'])
                                              for kind, value in (('raw', model), ('ema', ema))}
        banks = {}
        for kind in ('raw', 'ema'):
            result = spline.generate(portable(states[kind][-1]['state']), ready['inputs']['generation_noise'])
            for key in ('samples', 'terminal'):
                banks[kind + '_' + key] = result[key]
                report[kind + '_' + key + '_sha256'] = d._tensor_sha256(result[key])
            terminal = result['terminal']
            report[kind + '_display_clipping'] = {'minimum': float(terminal.min()), 'maximum': float(terminal.max()),
                'fraction_outside_01': float(((terminal < 0) | (terminal > 1)).float().mean())}
            parent.p.save_grid(result['samples'], OUTPUT / f'final_{kind}_all100.png',
                               f'SPLINE FLOW final2400 {kind.upper()} / inverse8 / all100')
        report['final_state_sha256'] = {k: v[-1]['state_sha256'] for k, v in states.items()}
        report['total_seconds'] = time.perf_counter() - started
        runtime.verify_hashes(watched)
        if fingerprint() != source:
            raise ValueError('Frozen source changed.')
        write_json(OUTPUT / 'metrics.json', report)
        write_pt(OUTPUT / 'pilot.pt', {'report': report, **ready['inputs'], **banks,
                                      'raw_checkpoints': states['raw'], 'ema_checkpoints': states['ema']})
        write_json(OUTPUT / 'freeze.json', {**source, 'plan_sha256': plan_sha,
                   'pilot_sha256': sha(OUTPUT / 'pilot.pt'), 'metrics_sha256': sha(OUTPUT / 'metrics.json'),
                   'final_state_sha256': report['final_state_sha256']})
        return report


def load_generator(kind='raw'):
    if kind not in ('raw', 'ema'):
        raise ValueError('Choose raw or ema.')
    freeze = json.loads((OUTPUT / 'freeze.json').read_text(encoding='utf-8'))
    if (any(freeze[k] != v for k, v in fingerprint().items()) or sha(PLAN) != freeze['plan_sha256']
            or sha(OUTPUT / 'pilot.pt') != freeze['pilot_sha256']
            or sha(OUTPUT / 'metrics.json') != freeze['metrics_sha256']):
        raise ValueError('Frozen source/plan/cache changed.')
    cache = torch.load(OUTPUT / 'pilot.pt', map_location=cpu_storage, weights_only=True)
    report = cache['report']
    runtime.verify_hashes(report['protected_assets_unchanged'])
    if json.loads((OUTPUT / 'metrics.json').read_text(encoding='utf-8')) != report:
        raise ValueError('Cached metrics changed.')
    for key, expected in report['input_sha256'].items():
        if d._tensor_sha256(cache[key]) != expected:
            raise ValueError('Fixed input changed.')
    for state_kind in ('raw', 'ema'):
        bank = cache[state_kind + '_checkpoints']
        if ([v['step'] for v in bank] != list(range(0, 2401, 120))
                or any(d._state_sha256(v['state']) != v['state_sha256'] for v in bank)
                or bank[-1]['state_sha256'] != freeze['final_state_sha256'][state_kind]):
            raise ValueError('State sequence changed.')
        for name in ('samples', 'terminal'):
            if d._tensor_sha256(cache[state_kind + '_' + name]) != report[state_kind + '_' + name + '_sha256']:
                raise ValueError('Generated bank changed.')
    return portable(cache[kind + '_checkpoints'][-1]['state'])


def benchmark(*, gpu_released=False):
    with runtime.cuda_runtime(gpu_released=gpu_released):
        gray = torch.arange(100 * 784, dtype=torch.float32).reshape(100, 1, 28, 28).remainder(256) / 255
        model = spline.new_model().to('cuda:0')
        spline.initialize(model, dequantize(gray, torch.Generator().manual_seed(45)).to('cuda:0'))
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        optimizer, rng = new_optimizer(model), torch.Generator().manual_seed(43)
        times = []
        torch.cuda.reset_peak_memory_stats()
        for index in range(4):
            torch.cuda.synchronize()
            started = time.perf_counter()
            train_update(model, optimizer, gray, rng)
            parent.o.update_ema(ema, model)
            torch.cuda.synchronize()
            if index:
                times.append(time.perf_counter() - started)
        fixed = dequantize(gray.repeat(6, 1, 1, 1)[:565], torch.Generator().manual_seed(44))
        torch.cuda.synchronize()
        started = time.perf_counter()
        evaluate(model, fixed)
        torch.cuda.synchronize()
        eval_seconds = time.perf_counter() - started
        replay = portable(runtime.cpu_clone(model.state_dict()))
        latent = torch.linspace(-2, 2, 100 * 784).reshape(100, 1, 28, 28)
        started = time.perf_counter()
        result = spline.generate(replay, latent)
        generation_seconds = time.perf_counter() - started
        return {'synthetic_only': True, 'actual_data_loaded': False, 'real_training_updates': 0,
                'warmup_updates': 1, 'timed_updates': 3, 'update_seconds': times,
                'projection_training_seconds': sum(times) / len(times) * 2400,
                'full565_evaluation_seconds': eval_seconds, 'cpu_inverse100_seconds': generation_seconds,
                'parameters': sum(p.numel() for p in model.parameters()),
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                'finite_generated': bool(torch.isfinite(result['terminal']).all())}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--authorized', action='store_true')
    parser.add_argument('--gpu-released', action='store_true')
    parser.add_argument('--plan-sha')
    parser.add_argument('--source-pins', type=json.loads)
    args = parser.parse_args()
    if args.train == args.benchmark:
        parser.error('Choose exactly one of --train or --benchmark.')
    result = (run(authorized=args.authorized, gpu_released=args.gpu_released,
                  plan_sha=args.plan_sha, source_pins=args.source_pins) if args.train
              else benchmark(gpu_released=args.gpu_released))
    print(json.dumps(result, indent=2), flush=True)
