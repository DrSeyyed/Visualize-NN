"""Read-only audit of the completed persistent trial and its fixed tasks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from audit_pilot import same_tree, unpack
import nca
import persistent
import persistent_pilot as trial


def run(expected_sha, released=False):
    path = trial.OUTPUT / 'report.json'
    destination = trial.OUTPUT.parent / 'persistent_v1_independent_audit.json'
    if destination.exists():
        raise FileExistsError(destination)
    if not isinstance(expected_sha, str) or len(expected_sha) != 64 or nca.file_sha(path) != expected_sha:
        raise ValueError('Explicit trusted completed-report SHA required before tensor loading.')
    report = json.loads(path.read_text(encoding='utf-8'))
    if report['config'] != persistent.CONFIG or report['source_sha256'] != trial.source_pins():
        raise ValueError('Exact persistent recipe and producer/test pins required.')
    watched = {str(path): expected_sha, **report['source_sha256'], **report['archive_sha256'],
               **report['first_pilot_sha256'], str(Path(__file__)): nca.file_sha(__file__),
               str(Path(__file__).with_name('audit_pilot.py')): nca.file_sha(Path(__file__).with_name('audit_pilot.py')),
               **{str(trial.OUTPUT / name): digest for name, digest in report['artifacts'].items()}}
    for name, digest in watched.items():
        if nca.file_sha(name) != digest:
            raise ValueError('A source, frozen first-pilot file or artifact changed.')
    started = time.perf_counter()
    with trial.runtime(released):
        stored = torch.load(trial.OUTPUT / 'inputs.pt', map_location='cpu', weights_only=True)
        ready = nca.prepare()
        if not same_tree(stored, {k: v for k, v in ready.items() if k not in ('train_clean', 'validation_clean')}):
            raise ValueError('Split/schedule/fixed damage/update masks/probe order differ.')
        rows = np.load(trial.OUTPUT / 'weights.npy', mmap_mode='r', allow_pickle=False)
        if rows.dtype != np.float32 or rows.shape != (2401, 9590) or len(set(report['state_sha256'])) != 2401:
            raise ValueError('Expected every distinct native float32 state0..2400.')
        for step in range(2401):
            if trial.state_hash(unpack(rows[step], report['layout'])) != report['state_sha256'][step]:
                raise ValueError(f'Named-state hash mismatch at{step}.')
        if not same_tree(unpack(rows[0], report['layout']), nca.new_model().state_dict()):
            raise ValueError('CPU42 initialization differs.')
        final = torch.load(trial.OUTPUT / 'final.pt', map_location='cpu', weights_only=True)
        if not same_tree(unpack(rows[-1], report['layout']), final['state']):
            raise ValueError('Final predictor and film state differ.')
        model = nca.new_model().to('cuda:0').eval().requires_grad_(False)
        for history in report['history']:
            model.load_state_dict(unpack(rows[history['step']], report['layout']), strict=True)
            if trial.score(model, ready['tasks'][0]) != history['validation512']:
                raise ValueError('A recorded512-image checkpoint metric failed exact replay.')
        summary = []
        for task, expected, base in zip(ready['tasks'], report['final_tasks'], report['baselines']):
            short, long = trial.score(model, task), trial.score(model, task, steps=64)
            if short != expected['ca32'] or long != expected['ca64'] or trial.baseline(task) != base:
                raise ValueError('Final metrics or baselines differ.')
            total_sse, count, known_error = 0., 0, 0.
            with nca.evaluating(model):
                for start in range(0, 512, 100):
                    end = min(start + 100, 512)
                    obs, known = (task[k][start:end].to('cuda:0') for k in ('observed', 'known'))
                    pred = nca.rollout(model, obs, known, task['updates'][:32, start:end].to('cuda:0'))['output']
                    error = pred.double() - task['clean'][start:end].to('cuda:0').double()
                    hole = 1 - known.double()
                    total_sse += float((error.square() * hole).sum())
                    count += int(hole.sum())
                    known_error = max(known_error, float(((pred - obs).abs() * known).max()))
            if abs(total_sse / count - short['missing_mse']) > 1e-14 or known_error != 0:
                raise ValueError('Independent missing-pixel aggregation or exact anchor invariant differs.')
            summary.append({'mse32': short['missing_mse'], 'mse64': long['missing_mse'],
                            'pixel_count': count, 'known_error': known_error})
        obs, known, updates = (ready[k].to('cuda:0') for k in ('probe_observed', 'probe_known', 'probe_updates'))
        with nca.evaluating(model):
            short = nca.rollout(model, obs, known, updates[:32])
            long = nca.rollout(model, obs, known, updates, record=(0, 4, 8, 16, 24, 32, 64))
        if (not same_tree(trial.cpu_tree(short['state']), final['probe']['state'])
                or not same_tree(trial.cpu_tree(short['output']), final['probe']['output'])
                or not same_tree(trial.cpu_tree(long['state']), final['probe']['state64'])
                or not same_tree(trial.cpu_tree(long['snapshots']), final['probe']['snapshots'])):
            raise ValueError('All100 final repair trajectories failed exact replay.')
    for name, digest in watched.items():
        if nca.file_sha(name) != digest:
            raise ValueError('An audited artifact/source/input changed.')
    result = {'report_sha256': expected_sha, 'all_2401_named_state_hashes_verified': True,
              'all_states_unique': True, 'fixed_tasks_and_schedule_regenerated_exactly': True,
              'all21_checkpoint_metrics_exact': True, 'both_final32_and64_tasks_exact': True,
              'independent_actual_missing_pixel_aggregation': True, 'all100_probe_trajectories_exact': True,
              'source_data_first_pilot_and_artifacts_unchanged': watched, 'final_tasks': summary,
              'new_training_updates': 0, 'new_damage_or_sampling_tasks': 0, 'official_test_used': False,
              'seconds': time.perf_counter() - started}
    trial.write_json(destination, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'source_data_first_pilot_and_artifacts_unchanged'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-sha', required=True)
    parser.add_argument('--gpu-released', action='store_true')
    args = parser.parse_args()
    run(args.report_sha, args.gpu_released)
