"""Explicit local NCA quality pilot; no movie, upload or old-episode writes."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

import nca

FOLDER = Path(__file__).resolve().parent
OUTPUT = FOLDER / 'code/pilot_v1'
SOURCE_NAMES = ('nca.py', 'pilot.py', 'test_nca.py')


def write_json(path, body):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(body, stream, indent=2, allow_nan=False)
        stream.write('\n')


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(v) for v in value)
    return value


def write_pt(path, body):
    with Path(path).open('xb') as stream:
        torch.save(cpu_tree(body), stream)
    torch.load(path, map_location='cpu', weights_only=True)


def state_hash(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode())
        digest.update(state[name].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def source_pins():
    return {str(FOLDER / name): nca.file_sha(FOLDER / name) for name in SOURCE_NAMES}


def require_gpu(released):
    if not released:
        raise PermissionError('Explicit GPU release required before a device query.')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8' or str(torch.__version__) != '2.11.0+cu128':
        raise RuntimeError('Use declared Torch2.11.0+cu128 and CUBLAS_WORKSPACE_CONFIG=:4096:8.')


@contextmanager
def runtime(released=False):
    require_gpu(released)
    if not torch.cuda.is_available():
        raise RuntimeError('Released CUDA device unavailable.')
    flags = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
             torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))), torch.autocast('cuda', enabled=False):
            yield
    finally:
        torch.set_num_threads(flags[0])
        torch.use_deterministic_algorithms(flags[1], warn_only=flags[2])
        (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
         torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) = flags[3:]


def optimizer_for(model):
    return torch.optim.Adam(model.parameters(), lr=.001, betas=(.9, .999), eps=1e-8, weight_decay=0.)


def learning_rate(step):
    return .001 if step <= 1200 else .00001 + .5 * (.001 - .00001) * (1 + math.cos(math.pi * (step - 1200) / 1200))


def benchmark(released=False):
    with runtime(released):
        clean = torch.zeros(100, 1, 28, 28)
        clean[:, :, 5:23, 12:16] = 1
        clean[:, :, 9:13, 8:21] = 1
        model = nca.new_model().to('cuda:0')
        opt, rng = optimizer_for(model), torch.Generator().manual_seed(43)
        timings = []
        torch.cuda.reset_peak_memory_stats()
        for index in range(4):
            torch.cuda.synchronize()
            started = time.perf_counter()
            row = nca.train_step(model, opt, clean, rng)
            torch.cuda.synchronize()
            timings.append({'steps': row['ca_steps'], 'seconds': time.perf_counter() - started})
        return {'synthetic_only': True, 'real_data_loaded': False, 'real_training_updates': 0,
                'parameters': sum(p.numel() for p in model.parameters()), 'timings': timings,
                'peak_allocated_bytes': torch.cuda.max_memory_allocated()}


def score(model, task, count=None, steps=32):
    count = len(task['clean']) if count is None else count
    return nca.evaluate(model, *(task[k][:count] for k in ('clean', 'observed', 'known')),
                        task['updates'][:, :count], steps=steps)


def baseline(task):
    result = {}
    for name, image in (('damaged', task['observed']),
                        ('harmonic64', nca.harmonic_fill(task['observed'], task['known']))):
        errors, counts = nca.masked_errors(image, task['clean'], task['known'])
        result[name] = {'missing_mse': float(errors.sum() / counts.sum()), 'pixel_count': int(counts.sum())}
    return result


def _font(size=17, bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/' + ('segoeuib.ttf' if bold else 'segoeui.ttf'), size)


def _paste(image, pixels, xy, scale=2):
    values = (pixels.detach().cpu()[0].clamp(0, 1) * 255).round().byte().numpy()
    with Image.fromarray(values) as patch:
        image.paste(patch.resize((28 * scale, 28 * scale), Image.Resampling.NEAREST).convert('RGB'), xy)


def save_previews(ready, probe, harmonic):
    # All 100 fixed probes, in their declared order; no filtering or ranking.
    columns, cell_w, cell_h = 10, 236, 106
    image = Image.new('RGB', (columns * cell_w, 1180), '#111827')
    draw = ImageDraw.Draw(image)
    draw.text((16, 12), 'EPISODE09 / NCA / ALL100 FIXED HELD-OUT DIGITS / RAW final2400', font=_font(27, True), fill='white')
    draw.text((16, 52), 'O: observed damage   H: harmonic local fill   N: neural CA32   T: clean target (scoring/reference only)', font=_font(22), fill='#a9b9d5')
    draw.text((16, 84), 'The model receives only O + known/missing mask. Visible pixels are held fixed. No digit label or clean target enters inference.', font=_font(19), fill='#a9b9d5')
    for i in range(100):
        x, y = i % columns * cell_w, 120 + i // columns * cell_h
        draw.text((x + 4, y), f'{i+1:03d} / digit{int(ready["probe_labels"][i])}', font=_font(15), fill='#d9e3f4')
        for j, (name, pixels) in enumerate(zip(('O', 'H', 'N', 'T'),
                (ready['probe_observed'][i], harmonic[i], probe['output'][i], ready['probe_clean'][i]))):
            _paste(image, pixels, (x + j * 58, y + 23))
            draw.text((x + j * 58 + 20, y + 80), name, font=_font(14), fill='#7dd3fc')
    image.save(OUTPUT / 'all100_heldout_comparison.png')
    steps = (0, 4, 8, 16, 24, 32, 64)
    sheet = Image.new('RGB', (1050, 1010), '#111827')
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 12), 'NCA: two predeclared handwriting styles per digit / snapshots0,4,8,16,24,32,64 then target', font=_font(19, True), fill='white')
    for i in range(20):
        left, top = (i % 2) * 525, 80 + (i // 2) * 92
        draw.text((left + 6, top), f'#{i+1} digit{int(ready["probe_labels"][i])}', font=_font(15), fill='white')
        for column, step in enumerate((*steps, -1)):
            pixels = ready['probe_clean'][i] if step == -1 else probe['snapshots'][step][i]
            _paste(sheet, pixels, (left + 6 + column * 64, top + 20))
            draw.text((left + 12 + column * 64, top + 75), 'T' if step == -1 else str(step), font=_font(13), fill='#a9b9d5')
    sheet.save(OUTPUT / 'first20_repair_trajectories.png')


def run(*, authorized=False, released=False):
    if not authorized:
        raise PermissionError('Explicit NCA pilot authorization required.')
    if OUTPUT.exists():
        raise FileExistsError('Never replace or silently restart an exposed run.')
    pins = source_pins()
    with runtime(released):
        ready = nca.prepare()
        archives = {str(nca.ROOT / 'mnist_data' / name): nca.file_sha(nca.ROOT / 'mnist_data' / name) for name in nca.MD5}
        model = nca.new_model().to('cuda:0')
        opt, rng = optimizer_for(model), torch.Generator().manual_seed(43)
        initial = cpu_tree(model.state_dict())
        layout, offset = [], 0
        learned = set(dict(model.named_parameters()))
        for name, value in initial.items():
            stop = offset + value.numel()
            layout.append({'name': name, 'shape': list(value.shape), 'start': offset, 'stop': stop,
                           'trainable': name in learned})
            offset = stop
        report = {'version': 1, 'config': nca.CONFIG, 'source_sha256': pins, 'archive_sha256': archives,
                  'torch': str(torch.__version__), 'gpu': torch.cuda.get_device_name(0),
                  'trainable_parameters': sum(p.numel() for p in model.parameters()),
                  'state_values_including_fixed_buffers': offset, 'layout': layout,
                  'all_2401_states_recorded': True, 'weights_interpolated': False,
                  'official_test_used': False, 'history': [], 'baselines': [baseline(task) for task in ready['tasks']]}
        OUTPUT.mkdir(exist_ok=False, parents=True)
        write_json(OUTPUT / 'declaration.json', report)
        inputs = {k: v for k, v in ready.items() if k not in ('train_clean', 'validation_clean')}
        write_pt(OUTPUT / 'inputs.pt', inputs)
        weights = np.lib.format.open_memmap(OUTPUT / 'weights.npy', mode='w+', dtype=np.float32, shape=(2401, offset))
        losses, monitor, validation = (np.full(2401, np.nan, dtype=np.float64) for _ in range(3))
        state_hashes, started = [], time.perf_counter()

        def record(step):
            state = cpu_tree(model.state_dict())
            weights[step] = np.concatenate([v.numpy().reshape(-1) for v in state.values()])
            state_hashes.append(state_hash(state))
            monitor[step] = score(model, ready['tasks'][0], count=64)['missing_mse']
            if step % 120 == 0:
                full = score(model, ready['tasks'][0])
                validation[step] = full['missing_mse']
                report['history'].append({'step': step, 'monitor64_mse': float(monitor[step]),
                                          'validation512': full})
                write_pt(OUTPUT / f'checkpoint_{step:04d}.pt', {'step': step, 'state': state,
                         'optimizer': opt.state_dict(), 'training_rng': rng.get_state().clone()})
                weights.flush()
                print(f'NCA {step}/2400 / missing MSE {full["missing_mse"]:.6f} / '
                      f'elapsed {time.perf_counter()-started:.1f}s', flush=True)

        record(0)
        for step, ids in enumerate(ready['batch_indices'], 1):
            opt.param_groups[0]['lr'] = learning_rate(step)
            row = nca.train_step(model, opt, ready['train_clean'][ids], rng)
            losses[step] = row['loss']
            record(step)
        torch.cuda.synchronize()
        report['training_recording_seconds'] = time.perf_counter() - started
        final = []
        for task in ready['tasks']:
            final.append({'ca32': score(model, task), 'ca64': score(model, task, steps=64)})
        report['final_tasks'] = final
        report['quantitative_gate'] = all(
            row['ca32']['missing_mse'] <= .9 * base['harmonic64']['missing_mse']
            and row['ca32']['missing_mse'] < base['damaged']['missing_mse']
            and row['ca32']['known_max_abs_error'] == row['ca64']['known_max_abs_error'] == 0
            and row['ca64']['missing_mse'] <= 1.25 * row['ca32']['missing_mse'] + 1e-4
            for row, base in zip(final, report['baselines']))
        report['visual_review'] = 'PENDING: inspect all100 and all20 trajectories; loss is not semantic accuracy'
        with nca.evaluating(model):
            observed, known, updates = (ready[k].to('cuda:0') for k in
                                       ('probe_observed', 'probe_known', 'probe_updates'))
            long_probe = nca.rollout(model, observed, known, updates, record=(0, 4, 8, 16, 24, 32, 64))
            short_probe = nca.rollout(model, observed, known, updates[:32])
            if not torch.equal(short_probe['output'], long_probe['snapshots'][32]):
                raise ValueError('Same fixed first32 steps did not replay exactly.')
            probe = cpu_tree({**short_probe, 'state64': long_probe['state'],
                              'output64': long_probe['output'], 'output_step': 32,
                              'snapshots': long_probe['snapshots']})
        harmonic = nca.harmonic_fill(ready['probe_observed'], ready['probe_known'])
        write_pt(OUTPUT / 'final.pt', {'state': model.state_dict(), 'probe': probe, 'probe_harmonic': harmonic})
        save_previews(ready, probe, harmonic)
        np.savez(OUTPUT / 'metrics.npz', batch_loss=losses, monitor_mse=monitor, validation_mse=validation)
        weights.flush()
        del weights
        report['state_sha256'] = state_hashes
        report['artifacts'] = {p.name: nca.file_sha(p) for p in OUTPUT.iterdir() if p.is_file() and p.name != 'declaration.json'}
        report['total_seconds'] = time.perf_counter() - started
        for path, digest in {**pins, **archives}.items():
            if nca.file_sha(path) != digest:
                raise ValueError('Frozen source/test/data changed during the pilot.')
        write_json(OUTPUT / 'report.json', report)
        summary = [{'mse32': row['ca32']['missing_mse'], 'mse64': row['ca64']['missing_mse'],
                    'known_error': row['ca32']['known_max_abs_error'],
                    'damaged_mse': base['damaged']['missing_mse'],
                    'harmonic_mse': base['harmonic64']['missing_mse']}
                   for row, base in zip(final, report['baselines'])]
        print(json.dumps({'quantitative_gate': report['quantitative_gate'], 'tasks': summary,
                          'seconds': report['total_seconds']}), flush=True)
        return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--authorized', action='store_true')
    parser.add_argument('--gpu-released', action='store_true')
    args = parser.parse_args()
    if args.train == args.benchmark:
        parser.error('Choose exactly --train or --benchmark.')
    if args.benchmark:
        print(json.dumps(benchmark(args.gpu_released)), flush=True)
    else:
        run(authorized=args.authorized, released=args.gpu_released)
