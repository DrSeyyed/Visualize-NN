"""Fixed 2400x100 local masked-diffusion comparison, explicit release only."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import torch

import four_masked_diffusion as method
import four_spline_experiment as previous

d, runtime, parent = previous.d, previous.runtime, previous.parent
sha, write_json, write_pt, cpu_storage = previous.sha, previous.write_json, previous.write_pt, previous.cpu_storage
FOLDER = Path(__file__).resolve().parent
OUTPUT = FOLDER / 'code/fours_masked_diffusion_v1'
PLAN = FOLDER / 'code/masked_diffusion_plan.json'
SOURCE_NAMES = ('four_masked_diffusion.py', 'four_masked_experiment.py',
                'four_masked_comparison.py', 'test_four_masked_diffusion.py')
CONFIG = {'experiment': 'fours_masked_diffusion_v1', 'updates': 2400, 'batch_size': 100,
          'states': 21, 'checkpoint_every': 120, 'training_count': 5277, 'validation_count': 565,
          'representation': 'round(original_gray*15), all original images/occurrences, not binary',
          'objective': 'sum cross entropy at MASK pixels / total MASK count in batch',
          'metric': 'fixed corruption posterior CE nats/masked pixel; not image likelihood or accuracy',
          'time_path': 'CPU private43 uniform t, then independent784 uniforms; visible iff uniform<t',
          'fixed_tasks': 'CPU private44 validation, private46 final training diagnostic',
          'optimizer': 'Adam .001,betas(.9,.999),eps1e-8,noWD,no clipping',
          'lr': 'same constant1..1200 then cosine to1e-5 at2400', 'ema': .995,
          'initialization': 'CPU42, zero logits head, no data-dependent initialization',
          'generation': '64 reveal steps, private hashed per-row streams from existing Gaussian banks',
          'sampler_probability': 'preassigned U reveal time, conditional reveal h/(1-t), one categorical draw per pixel',
          'sampling_temperature': 1., 'known100_seed': 730041, 'known200_seed': 730043,
          'fresh730044_used': False, 'final_selection_rule': 'all final2400 RAW+EMA outputs, no earlier-state substitution',
          'full_published_ELBO_or_reference_solver_claimed': False,
          'pretrained_weights': False, 'training_data_curated': False, 'official_test_used': False,
          'training_runtime': 'Torch2.11.0+cu128 deterministic CUDA float32, noAMP/noTF32'}


def fingerprint():
    body = {'sources_sha256': {name: sha(FOLDER / name) for name in SOURCE_NAMES},
            'config': CONFIG, 'model_config': method.CONFIG}
    return {**body, 'source_fingerprint': hashlib.sha256(d._json_bytes(body)).hexdigest()}


def verify_plan(expected_sha, pins):
    if (not isinstance(expected_sha, str) or len(expected_sha) != 64 or sha(PLAN) != expected_sha
            or not isinstance(pins, dict) or set(pins) != set(SOURCE_NAMES)):
        raise ValueError('Explicit frozen plan and all producer/comparison/test pins required.')
    source = fingerprint()
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    if (source['sources_sha256'] != pins or plan['source_pins'] != pins
            or plan['config'] != CONFIG or plan['model_config'] != method.CONFIG):
        raise ValueError('Frozen source/configuration differs.')
    return source


def prepare():
    ready = previous.prepare()
    inputs = {name: ready['inputs'][name].clone() for name in ('training_ids', 'validation_ids', 'batch_indices', 'generation_noise')}
    clean, _ = d.load_mnist(d.ROOT, 'train')
    inputs['training_tokens'] = method.quantize(ready['training_gray'])
    inputs['validation_tokens'] = method.quantize(clean[inputs['validation_ids']])
    for group, seed in (('validation', 44), ('training', 46)):
        corrupted, times = method.draw_training(inputs[group + '_tokens'], torch.Generator().manual_seed(seed))
        inputs[group + '_corrupted'], inputs[group + '_times'] = corrupted, times
    protected = dict(ready['protected'])
    previous_freeze = previous.OUTPUT / 'freeze.json'
    runtime.verify_hashes({str(previous_freeze): 'f6f307b7640db53bd1e4c0168f63c92f98bb97b015a263b2672a4942dcb57310'})
    freeze = json.loads(previous_freeze.read_text(encoding='utf-8'))
    if any(freeze[k] != v for k, v in previous.fingerprint().items()):
        raise ValueError('Historical spline source/config changed.')
    runtime.verify_hashes({str(previous.OUTPUT / 'pilot.pt'): freeze['pilot_sha256'],
                           str(previous.OUTPUT / 'metrics.json'): freeze['metrics_sha256']})
    for path in previous.OUTPUT.rglob('*'):
        if path.is_file():
            protected[str(path)] = sha(path)
    names = (*previous.SOURCE_NAMES, 'test_four_spline_experiment.py', 'test_four_spline_comparison.py',
             'four_spline_comparison.py', 'four_spline_recorded_audit.py', 'code/spline_flow_plan.json',
             'code/fours_spline_recorded_validation_audit.json', 'code/fours_spline_precision_diagnostic.json')
    for name in names:
        protected[str(FOLDER / name)] = sha(FOLDER / name)
    runtime.verify_hashes(protected)
    return {'inputs': inputs, 'protected': protected}


def portable(state):
    model = method.new_model()
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def evaluate(model, target, corrupted, times, chunk_size=100):
    if type(chunk_size) is not int or chunk_size < 1 or len(target) == 0:
        raise ValueError('Nonempty fixed task and positive chunk size required.')
    device = next(model.parameters()).device
    total, masked_count = 0., 0
    with method.evaluating(model):
        for start in range(0, len(target), chunk_size):
            stop = start + chunk_size
            clean, x, t = target[start:stop].to(device), corrupted[start:stop].to(device), times[start:stop].to(device)
            logits = model(x, t)
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError('Nonfinite posterior logits.')
            # Float32 per-pixel CE, double accumulation weighted by actual masks.
            errors = torch.nn.functional.cross_entropy(logits, clean[:, 0], reduction='none')
            masked = x[:, 0] == method.MASK
            total += (errors.double() * masked).sum().item()
            masked_count += int(masked.sum())
    if not masked_count:
        raise ValueError('Fixed evaluation task contains no masked pixels.')
    return {'posterior_ce_nats_per_masked_pixel': total / masked_count, 'masked_pixel_count': masked_count}


def optimizer_for(model):
    return torch.optim.Adam(model.parameters(), lr=.001, betas=(.9, .999), eps=1e-8, weight_decay=0.)


def train_update(model, optimizer, target, rng):
    corrupted, times = method.draw_training(target, rng)
    device = next(model.parameters()).device
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(corrupted.to(device), times.to(device))
    summed, count = method.loss_parts(logits, target.to(device), corrupted.to(device))
    loss = summed / count.clamp_min(1)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('Nonfinite objective before backward.')
    loss.backward()
    for parameter in model.parameters():
        if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()):
            raise FloatingPointError('Missing/nonfinite gradient before Adam; no update applied.')
    optimizer.step()
    return {'posterior_ce': float(loss.detach()), 'masked_pixel_count': int(count),
            'times_sha256': d._tensor_sha256(times), 'corrupted_sha256': d._tensor_sha256(corrupted)}


def run(*, authorized=False, gpu_released=False, plan_sha=None, source_pins=None):
    if not authorized:
        raise PermissionError('Explicit model-test authorization required.')
    source = verify_plan(plan_sha, source_pins)
    if OUTPUT.exists():
        raise FileExistsError('Never replace or restart an exposed run.')
    runtime._require_cuda_release(gpu_released)
    with runtime.cuda_runtime(gpu_released=True):
        ready = prepare()
        hashes = {k: d._tensor_sha256(v) for k, v in ready['inputs'].items()}
        plan = json.loads(PLAN.read_text(encoding='utf-8'))
        if plan['fixed_input_sha256'] != hashes:
            raise ValueError('Original split/schedule/fixed tasks changed before model initialization.')
        watched = {**ready['protected'], str(PLAN): plan_sha,
                   **{str(FOLDER / k): v for k, v in source_pins.items()}}
        raw = method.new_model().to('cuda:0')
        ema = copy.deepcopy(raw).eval().requires_grad_(False)
        optimizer, rng = optimizer_for(raw), torch.Generator().manual_seed(43)
        report = {**source, 'plan_sha256': plan_sha, 'parameters': sum(p.numel() for p in raw.parameters()),
                  'updates': 2400, 'batch_size': 100, 'image_presentations': 240000,
                  'input_sha256': hashes, 'protected_assets_unchanged': watched,
                  'official_test_used': False, 'history': []}
        OUTPUT.mkdir(exist_ok=False)
        write_json(OUTPUT / 'declaration.json', report)
        write_pt(OUTPUT / 'declared_inputs.pt', ready['inputs'])
        states = {'raw': [], 'ema': []}
        started = time.perf_counter()

        def score(model, group):
            return evaluate(model, *(ready['inputs'][group + suffix] for suffix in ('_tokens', '_corrupted', '_times')))

        def record(step, training=None):
            if fingerprint() != source:
                raise ValueError('Frozen producer/test source changed during the run.')
            row = {'step': step, 'lr': .001 if not step else parent.o.learning_rate(step),
                   'training': training, 'raw': score(raw, 'validation'), 'ema': score(ema, 'validation')}
            report['history'].append(row)
            for kind, model in (('raw', raw), ('ema', ema)):
                state = runtime.cpu_clone(model.state_dict())
                states[kind].append({'step': step, 'state': state, 'state_sha256': d._state_sha256(state)})
            write_pt(OUTPUT / f'checkpoint_{step:04d}.pt', {'step': step,
                'raw_state': states['raw'][-1]['state'], 'ema_state': states['ema'][-1]['state'],
                'optimizer': runtime.cpu_clone(optimizer.state_dict()), 'training_rng_state': rng.get_state().clone(),
                'source_fingerprint': source['source_fingerprint'], 'metric': row})
            print(json.dumps(row), flush=True)

        record(0)
        for step, indices in enumerate(ready['inputs']['batch_indices'], 1):
            optimizer.param_groups[0]['lr'] = parent.o.learning_rate(step)
            training = train_update(raw, optimizer, ready['inputs']['training_tokens'][indices], rng)
            parent.o.update_ema(ema, raw)
            if step % 120 == 0:
                record(step, training)
        torch.cuda.synchronize()
        report['training_and_checkpoints_seconds'] = time.perf_counter() - started
        report['final_training_fixed_task'] = {'raw': score(raw, 'training'), 'ema': score(ema, 'training')}
        # Retain every final state/input before sampler/visual diagnostics.
        write_pt(OUTPUT / 'before_sampling.pt', {'report': report, **ready['inputs'],
                 'raw_checkpoints': states['raw'], 'ema_checkpoints': states['ema']})
        banks = {}
        for kind in ('raw', 'ema'):
            result = method.generate(portable(states[kind][-1]['state']), ready['inputs']['generation_noise'])
            for name in ('samples', 'tokens', 'revealed_per_step', 'sampling_seed_ids'):
                banks[kind + '_' + name] = result[name]
                report[kind + '_' + name + '_sha256'] = d._tensor_sha256(result[name])
            parent.p.save_grid(result['samples'], OUTPUT / f'final_{kind}_all100.png',
                               f'MASKED CATEGORICAL DIFFUSION / final2400 {kind.upper()} / reveal64 / all100')
        parent.p.save_grid(method.decode(ready['inputs']['validation_tokens'][:100]),
                           OUTPUT / 'reference_q16_first100.png', 'Original held-out fours /16 gray levels / no selection')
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
        raise ValueError('Frozen source/plan/cache mismatch.')
    cache = torch.load(OUTPUT / 'pilot.pt', map_location=cpu_storage, weights_only=True)
    report = cache['report']
    runtime.verify_hashes(report['protected_assets_unchanged'])
    if report != json.loads((OUTPUT / 'metrics.json').read_text(encoding='utf-8')):
        raise ValueError('Metric record changed.')
    for name, digest in report['input_sha256'].items():
        if d._tensor_sha256(cache[name]) != digest:
            raise ValueError('Fixed input changed.')
    for state_kind in ('raw', 'ema'):
        bank = cache[state_kind + '_checkpoints']
        if ([x['step'] for x in bank] != list(range(0, 2401, 120))
                or any(d._state_sha256(x['state']) != x['state_sha256'] for x in bank)
                or bank[-1]['state_sha256'] != freeze['final_state_sha256'][state_kind]):
            raise ValueError('State sequence changed.')
        for name in ('samples', 'tokens', 'revealed_per_step', 'sampling_seed_ids'):
            if d._tensor_sha256(cache[state_kind + '_' + name]) != report[state_kind + '_' + name + '_sha256']:
                raise ValueError('Sample evidence changed.')
    return portable(cache[kind + '_checkpoints'][-1]['state'])


def benchmark(*, gpu_released=False):
    with runtime.cuda_runtime(gpu_released=gpu_released):
        clean = torch.arange(100 * 784).reshape(100, 1, 28, 28).remainder(16).long()
        raw = method.new_model().to('cuda:0')
        ema = copy.deepcopy(raw).eval().requires_grad_(False)
        optimizer, rng, times = optimizer_for(raw), torch.Generator().manual_seed(43), []
        torch.cuda.reset_peak_memory_stats()
        for index in range(4):
            torch.cuda.synchronize()
            start = time.perf_counter()
            train_update(raw, optimizer, clean, rng)
            parent.o.update_ema(ema, raw)
            torch.cuda.synchronize()
            if index:
                times.append(time.perf_counter() - start)
        target = clean.repeat(6, 1, 1, 1)[:565]
        x, t = method.draw_training(target, torch.Generator().manual_seed(44))
        torch.cuda.synchronize()
        start = time.perf_counter()
        evaluate(raw, target, x, t)
        torch.cuda.synchronize()
        validation_seconds = time.perf_counter() - start
        cpu = portable(runtime.cpu_clone(raw.state_dict()))
        noise = torch.linspace(-2, 2, 100 * 784).reshape(100, 1, 28, 28)
        start = time.perf_counter()
        result = method.generate(cpu, noise)
        return {'synthetic_only': True, 'actual_data_loaded': False, 'real_training_updates': 0,
                'parameters': sum(p.numel() for p in raw.parameters()), 'update_seconds': times,
                'projected_training_seconds': sum(times) / 3 * 2400, 'validation565_seconds': validation_seconds,
                'cpu_sampling100_seconds': time.perf_counter() - start,
                'valid_final_tokens': bool(((result['tokens'] >= 0) & (result['tokens'] < 16)).all()),
                'peak_allocated_bytes': torch.cuda.max_memory_allocated()}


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
        parser.error('Choose exactly --train or --benchmark.')
    value = (run(authorized=args.authorized, gpu_released=args.gpu_released,
                 plan_sha=args.plan_sha, source_pins=args.source_pins) if args.train
             else benchmark(gpu_released=args.gpu_released))
    print(json.dumps(value, indent=2), flush=True)
