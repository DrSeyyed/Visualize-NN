"""Post-run source/input/state/measurement audit, without training or new tasks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import nca
import pilot


def unpack(row, layout):
    return {entry['name']: torch.from_numpy(row[entry['start']:entry['stop']].copy()).reshape(entry['shape'])
            for entry in layout}


def same_tree(a, b):
    if isinstance(a, torch.Tensor):
        return (isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape
                and torch.equal(a, b))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same_tree(v, b[k]) for k, v in a.items())
    if type(a) is not type(b):
        return False
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same_tree(x, y) for x, y in zip(a, b))
    return a == b


def run(expected_report_sha, *, released=False):
    path = pilot.OUTPUT / 'report.json'
    destination = pilot.OUTPUT.parent / 'pilot_v1_independent_audit.json'
    if destination.exists():
        raise FileExistsError(destination)
    if not isinstance(expected_report_sha, str) or len(expected_report_sha) != 64 or nca.file_sha(path) != expected_report_sha:
        raise ValueError('Explicit trusted completed-report SHA required before loading tensors.')
    report = json.loads(path.read_text(encoding='utf-8'))
    watched = {str(path): expected_report_sha, **report['source_sha256'], **report['archive_sha256'],
               **{str(pilot.OUTPUT / name): digest for name, digest in report['artifacts'].items()},
               str(Path(__file__)): nca.file_sha(__file__)}
    for name, digest in watched.items():
        if nca.file_sha(name) != digest:
            raise ValueError(f'Artifact/source bytes differ: {name}')
    if report['source_sha256'] != pilot.source_pins() or report['config'] != nca.CONFIG:
        raise ValueError('Exact current model/runner/test/config pins required.')
    started = time.perf_counter()
    with pilot.runtime(released):
        stored = torch.load(pilot.OUTPUT / 'inputs.pt', map_location='cpu', weights_only=True)
        ready = nca.prepare()
        regenerated = {k: v for k, v in ready.items() if k not in ('train_clean', 'validation_clean')}
        if not same_tree(stored, regenerated):
            raise ValueError('Fixed split/schedule/damage/update masks/probe order differ.')
        weights = np.load(pilot.OUTPUT / 'weights.npy', mmap_mode='r', allow_pickle=False)
        if weights.dtype != np.float32 or weights.shape != (2401, 9590):
            raise ValueError('Expected complete float32 RAW9590-value states0..2400.')
        for step in range(2401):
            if pilot.state_hash(unpack(weights[step], report['layout'])) != report['state_sha256'][step]:
                raise ValueError(f'Batch state hash differs:{step}')
        if len(set(report['state_sha256'])) != 2401:
            raise ValueError('A model state was repeated instead of advancing every batch.')
        if not same_tree(unpack(weights[0], report['layout']), nca.new_model().state_dict()):
            raise ValueError('Untrained CPU42 initializer differs.')
        final = torch.load(pilot.OUTPUT / 'final.pt', map_location='cpu', weights_only=True)
        if not same_tree(unpack(weights[-1], report['layout']), final['state']):
            raise ValueError('Final replay state differs from the final predictor.')
        model = nca.new_model().to('cuda:0').eval().requires_grad_(False)
        for entry in report['history']:
            model.load_state_dict(unpack(weights[entry['step']], report['layout']), strict=True)
            metric = pilot.score(model, ready['tasks'][0])
            if metric != entry['validation512']:
                raise ValueError('A recorded512-image checkpoint metric did not recompute exactly.')
        measured = []
        for task, expected, base in zip(ready['tasks'], report['final_tasks'], report['baselines']):
            short, long = pilot.score(model, task), pilot.score(model, task, steps=64)
            if short != expected['ca32'] or long != expected['ca64'] or pilot.baseline(task) != base:
                raise ValueError('Final two-task metrics or baselines did not recompute exactly.')
            # Independent global aggregation of the actual missing pixels.
            total_sse, total_count, known_error = 0., 0, 0.
            with nca.evaluating(model):
                for begin in range(0, 512, 100):
                    end = min(begin + 100, 512)
                    obs, known = (task[k][begin:end].to('cuda:0') for k in ('observed', 'known'))
                    pred = nca.rollout(model, obs, known, task['updates'][:32, begin:end].to('cuda:0'))['output']
                    error = pred.double() - task['clean'][begin:end].to('cuda:0').double()
                    holes = 1 - known.double()
                    total_sse += float((error.square() * holes).sum())
                    total_count += int(holes.sum())
                    known_error = max(known_error, float(((pred - obs).abs() * known).max()))
            if abs(total_sse / total_count - short['missing_mse']) > 1e-14 or known_error != 0:
                raise ValueError('Independent actual-pixel aggregation or anchor invariant differs.')
            measured.append({'ca32_mse': short['missing_mse'], 'ca64_mse': long['missing_mse'],
                             'pixel_count': total_count, 'known_error': known_error})
        obs, known, updates = (ready[k].to('cuda:0') for k in ('probe_observed', 'probe_known', 'probe_updates'))
        with nca.evaluating(model):
            short = nca.rollout(model, obs, known, updates[:32])
            long = nca.rollout(model, obs, known, updates, record=(0, 4, 8, 16, 24, 32, 64))
        if (not same_tree(pilot.cpu_tree(short['state']), final['probe']['state'])
                or not same_tree(pilot.cpu_tree(short['output']), final['probe']['output'])
                or not same_tree(pilot.cpu_tree(long['state']), final['probe']['state64'])
                or not same_tree(pilot.cpu_tree(long['snapshots']), final['probe']['snapshots'])):
            raise ValueError('All100 final repair trajectories failed exact replay.')
    for name, digest in watched.items():
        if nca.file_sha(name) != digest:
            raise ValueError('An audited source/input/artifact changed.')
    result = {'completed_report_sha256': expected_report_sha, 'all_2401_state_hashes': True,
              'all_states_unique': True, 'fixed_inputs_regenerated_exactly': True,
              'all21_checkpoint_metrics_exact': True, 'all100_probe_trajectories_exact': True,
              'independent_missing_pixel_aggregation': True, 'final_tasks': measured,
              'new_training_updates': 0, 'new_damage_or_sampling_tasks': 0, 'official_test_used': False,
              'watched_sha256': watched, 'seconds': time.perf_counter() - started}
    pilot.write_json(destination, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'watched_sha256'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-sha', required=True)
    parser.add_argument('--gpu-released', action='store_true')
    args = parser.parse_args()
    run(args.report_sha, released=args.gpu_released)
