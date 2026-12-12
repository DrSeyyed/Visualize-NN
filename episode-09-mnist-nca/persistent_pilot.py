"""Separate persistent-training trial, preserving every first-pilot byte."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

import nca
import persistent
import pilot as first

OUTPUT = first.FOLDER / 'code/persistent_v1'
SOURCE_NAMES = (*first.SOURCE_NAMES, 'persistent.py', 'persistent_pilot.py', 'test_persistent.py')
cpu_tree, write_pt, write_json, state_hash = first.cpu_tree, first.write_pt, first.write_json, first.state_hash
score, baseline, runtime = first.score, first.baseline, first.runtime


def source_pins():
    return {str(first.FOLDER / name): nca.file_sha(first.FOLDER / name) for name in SOURCE_NAMES}


def same_inputs(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same_inputs(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same_inputs(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def previews(ready, probe, harmonic):
    image = Image.new('RGB', (2360, 1180), '#111827')
    draw = ImageDraw.Draw(image)
    draw.text((16, 12), 'EPISODE 09 / PERSISTENT NCA / ALL 100 FIXED HELD-OUT DIGITS / RAW final2400', font=first._font(27, True), fill='white')
    draw.text((16, 52), 'O: observed damage   H: harmonic64 fill   N: neural CA32   T: clean target (reference only)', font=first._font(22), fill='#a9b9d5')
    draw.text((16, 84), 'Same split, initializer, occurrence schedule and fixed tasks as first pilot; no sample selection. Known pixels stay fixed.', font=first._font(19), fill='#a9b9d5')
    for i in range(100):
        x, y = i % 10 * 236, 120 + i // 10 * 106
        draw.text((x + 4, y), f'{i+1:03d} / digit {int(ready["probe_labels"][i])}', font=first._font(15), fill='#d9e3f4')
        for j, (name, values) in enumerate(zip(('O', 'H', 'N', 'T'),
                (ready['probe_observed'][i], harmonic[i], probe['output'][i], ready['probe_clean'][i]))):
            first._paste(image, values, (x + j * 58, y + 23))
            draw.text((x + j * 58 + 20, y + 80), name, font=first._font(14), fill='#7dd3fc')
    image.save(OUTPUT / 'all100_heldout_comparison.png')
    sheet = Image.new('RGB', (1050, 1010), '#111827')
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 12), 'Persistent NCA / two fixed styles per digit / steps 0,4,8,16,24,32,64 then target', font=first._font(19, True), fill='white')
    for i in range(20):
        left, top = i % 2 * 525, 80 + i // 2 * 92
        draw.text((left + 6, top), f'#{i+1} digit {int(ready["probe_labels"][i])}', font=first._font(15), fill='white')
        for column, step in enumerate((0, 4, 8, 16, 24, 32, 64, -1)):
            values = ready['probe_clean'][i] if step == -1 else probe['snapshots'][step][i]
            first._paste(sheet, values, (left + 6 + column * 64, top + 20))
            draw.text((left + 12 + column * 64, top + 75), 'T' if step == -1 else str(step), font=first._font(13), fill='#a9b9d5')
    sheet.save(OUTPUT / 'first20_repair_trajectories.png')


def benchmark(released=False):
    with runtime(released):
        clean = torch.zeros(100, 1, 28, 28)
        clean[:, :, 5:23, 12:16] = 1
        clean[:, :, 9:13, 8:21] = 1
        model = nca.new_model().to('cuda:0')
        opt, rng, times = first.optimizer_for(model), torch.Generator().manual_seed(43), []
        torch.cuda.reset_peak_memory_stats()
        for _ in range(5):
            torch.cuda.synchronize()
            start = time.perf_counter()
            row = persistent.train_step(model, opt, clean, rng)
            torch.cuda.synchronize()
            times.append({'steps': row['ca_steps'], 'seconds': time.perf_counter() - start})
        return {'synthetic_only': True, 'real_data_loaded': False, 'real_updates': 0,
                'timings': times, 'peak_allocated_bytes': torch.cuda.max_memory_allocated()}


def run(original_report_sha, *, authorized=False, released=False):
    if not authorized:
        raise PermissionError('Explicit persistence-repair pilot authorization required.')
    if OUTPUT.exists():
        raise FileExistsError('Never replace or silently restart a recorded trial.')
    old_path = first.OUTPUT / 'report.json'
    if (not isinstance(original_report_sha, str) or len(original_report_sha) != 64
            or nca.file_sha(old_path) != original_report_sha):
        raise ValueError('Explicit trusted first-pilot report SHA required.')
    original = json.loads(old_path.read_text(encoding='utf-8'))
    pins = source_pins()
    watched = {str(p): nca.file_sha(p) for p in first.OUTPUT.iterdir() if p.is_file()}
    for path, digest in original['source_sha256'].items():
        if nca.file_sha(path) != digest:
            raise ValueError('A frozen first-pilot source changed.')
    for name, digest in original['artifacts'].items():
        if nca.file_sha(first.OUTPUT / name) != digest:
            raise ValueError('First-pilot evidence changed.')
    with runtime(released):
        ready = nca.prepare()
        inputs = {k: v for k, v in ready.items() if k not in ('train_clean', 'validation_clean')}
        old_inputs = torch.load(first.OUTPUT / 'inputs.pt', map_location='cpu', weights_only=True)
        if not same_inputs(inputs, old_inputs):
            raise ValueError('Split/schedule/scoring/probe tasks are not identical to first pilot.')
        model = nca.new_model().to('cuda:0')
        opt, rng = first.optimizer_for(model), torch.Generator().manual_seed(43)
        report = {'version': 1, 'config': persistent.CONFIG, 'source_sha256': pins,
                  'archive_sha256': original['archive_sha256'], 'first_pilot_sha256': watched,
                  'layout': original['layout'], 'trainable_parameters': 9104,
                  'state_values_including_fixed_buffers': 9590, 'torch': str(torch.__version__),
                  'gpu': torch.cuda.get_device_name(0), 'official_test_used': False,
                  'all_2401_states_recorded': True, 'weights_interpolated': False,
                  'development_updates_preceding_this_run': 2400, 'recorded_updates_this_run': 2400,
                  'same_fixed_inputs_as_first_pilot': True, 'baselines': original['baselines'], 'history': []}
        OUTPUT.mkdir(parents=True, exist_ok=False)
        write_json(OUTPUT / 'declaration.json', report)
        write_pt(OUTPUT / 'inputs.pt', inputs)
        weights = np.lib.format.open_memmap(OUTPUT / 'weights.npy', mode='w+', dtype=np.float32, shape=(2401, 9590))
        losses, monitor, validation = (np.full(2401, np.nan, dtype=np.float64) for _ in range(3))
        hashes, started = [], time.perf_counter()

        def record(step):
            state = cpu_tree(model.state_dict())
            weights[step] = np.concatenate([v.numpy().reshape(-1) for v in state.values()])
            hashes.append(state_hash(state))
            monitor[step] = score(model, ready['tasks'][0], count=64)['missing_mse']
            if step % 120 == 0:
                full = score(model, ready['tasks'][0])
                validation[step] = full['missing_mse']
                report['history'].append({'step': step, 'monitor64_mse': float(monitor[step]), 'validation512': full})
                write_pt(OUTPUT / f'checkpoint_{step:04d}.pt', {'step': step, 'state': state,
                         'optimizer': opt.state_dict(), 'training_rng': rng.get_state().clone()})
                weights.flush()
                print(f'PERSISTENT NCA {step}/2400 / MSE32 {full["missing_mse"]:.6f} / {time.perf_counter()-started:.1f}s', flush=True)

        record(0)
        for step, ids in enumerate(ready['batch_indices'], 1):
            opt.param_groups[0]['lr'] = first.learning_rate(step)
            losses[step] = persistent.train_step(model, opt, ready['train_clean'][ids], rng)['loss']
            record(step)
        torch.cuda.synchronize()
        report['training_recording_seconds'] = time.perf_counter() - started
        final = [{'ca32': score(model, task), 'ca64': score(model, task, steps=64)} for task in ready['tasks']]
        report['final_tasks'] = final
        report['quantitative_gate'] = all(
            row['ca32']['missing_mse'] <= .9 * base['harmonic64']['missing_mse']
            and row['ca32']['missing_mse'] < base['damaged']['missing_mse']
            and row['ca32']['known_max_abs_error'] == row['ca64']['known_max_abs_error'] == 0
            and row['ca64']['missing_mse'] <= 1.25 * row['ca32']['missing_mse'] + 1e-4
            for row, base in zip(final, report['baselines']))
        report['visual_review'] = 'PENDING: all100 comparisons and all20 trajectories required'
        with nca.evaluating(model):
            obs, known, updates = (ready[k].to('cuda:0') for k in ('probe_observed', 'probe_known', 'probe_updates'))
            long = nca.rollout(model, obs, known, updates, record=(0, 4, 8, 16, 24, 32, 64))
            short = nca.rollout(model, obs, known, updates[:32])
            if not torch.equal(short['output'], long['snapshots'][32]):
                raise ValueError('Same32-step prefix diverged.')
            probe = cpu_tree({**short, 'state64': long['state'], 'output64': long['output'],
                              'snapshots': long['snapshots'], 'output_step': 32})
        harmonic = nca.harmonic_fill(ready['probe_observed'], ready['probe_known'])
        write_pt(OUTPUT / 'final.pt', {'state': model.state_dict(), 'probe': probe, 'probe_harmonic': harmonic})
        previews(ready, probe, harmonic)
        np.savez(OUTPUT / 'metrics.npz', batch_loss=losses, monitor_mse=monitor, validation_mse=validation)
        weights.flush()
        del weights
        report['state_sha256'] = hashes
        report['artifacts'] = {p.name: nca.file_sha(p) for p in OUTPUT.iterdir() if p.is_file() and p.name != 'declaration.json'}
        report['total_seconds'] = time.perf_counter() - started
        for path, digest in {**pins, **watched, **report['archive_sha256']}.items():
            if nca.file_sha(path) != digest:
                raise ValueError('A source, first-pilot artifact or archive changed.')
        write_json(OUTPUT / 'report.json', report)
        print(json.dumps({'gate': report['quantitative_gate'], 'tasks': [
            {'mse32': row['ca32']['missing_mse'], 'mse64': row['ca64']['missing_mse']} for row in final],
            'seconds': report['total_seconds']}), flush=True)
        return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--original-report-sha')
    parser.add_argument('--authorized', action='store_true')
    parser.add_argument('--gpu-released', action='store_true')
    args = parser.parse_args()
    if args.train == args.benchmark:
        parser.error('Choose exactly --train or --benchmark.')
    if args.benchmark:
        print(json.dumps(benchmark(args.gpu_released)), flush=True)
    else:
        run(args.original_report_sha, authorized=args.authorized, released=args.gpu_released)
