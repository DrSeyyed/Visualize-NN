"""Independent read-only recording audit; only a new audit report is written."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import masked_film as film


def run(*, authorized=False, gpu_released=False):
    if not authorized:
        raise PermissionError('Explicit production-audit release required.')
    destination = film.FOLDER / 'code/masked_film_recorded_validation_audit.json'
    if destination.exists():
        raise FileExistsError(destination)
    e = film.e
    e.runtime._require_cuda_release(gpu_released)
    started = time.perf_counter()
    body = json.loads((film.OUTPUT / 'recorded.json').read_text(encoding='utf-8'))
    watched = {**body['protected'], str(film.OUTPUT / 'recorded.json'): e.sha(film.OUTPUT / 'recorded.json'),
               str(Path(__file__)): e.sha(Path(__file__)),
               **{str(film.OUTPUT / n): h for n, h in body['artifacts'].items()}}
    e.runtime.verify_hashes(watched)
    weights = np.load(film.OUTPUT / 'weights.npy', mmap_mode='r', allow_pickle=False)
    metrics = np.load(film.OUTPUT / 'metrics.npz', allow_pickle=False)
    if (weights.shape != (2401, 864480) or weights.dtype != np.float32
            or metrics['batch_ce'].shape != (2401,) or not np.isnan(metrics['batch_ce'][0])
            or not np.isfinite(metrics['batch_ce'][1:]).all()
            or not np.isfinite(metrics['monitor_ce']).all()
            or not np.array_equal(np.flatnonzero(np.isfinite(metrics['full_validation_ce'])), np.arange(0, 2401, 120))
            or not np.array_equal(metrics['probe_indices'], [film.probe_index(s) for s in range(2401)])):
        raise ValueError('Incomplete or malformed weights, monitor, schedule or validation records.')
    for step in range(2401):
        if not np.isfinite(weights[step]).all():
            raise ValueError('Nonfinite parameter.')
        if e.d._state_sha256(film.unflatten(weights[step], body['layout'])) != body['state_sha256'][step]:
            raise ValueError('Individual batch-state hash differs.')
    results = []
    with e.runtime.cuda_runtime(gpu_released=True):
        pilot = film._prototype()
        model = e.method.new_model().to('cuda:0').eval().requires_grad_(False)
        for step in sorted(set(range(0, 2401, 120)) | {1, 24, 25}):
            model.load_state_dict(film.unflatten(weights[step], body['layout']), strict=True)
            monitor = e.evaluate(model, *(pilot['validation' + s][:100]
                for s in ('_tokens', '_corrupted', '_times')))
            if monitor['posterior_ce_nats_per_masked_pixel'] != metrics['monitor_ce'][step]:
                raise ValueError('Fixed100 monitor recomputation differs.')
            row = {'step': step, 'monitor': monitor}
            if step % 120 == 0:
                full = e.evaluate(model, *(pilot['validation' + s]
                    for s in ('_tokens', '_corrupted', '_times')))
                if (full != pilot['report']['history'][step // 120]['raw']
                        or full['posterior_ce_nats_per_masked_pixel'] != metrics['full_validation_ce'][step]
                        or body['state_sha256'][step] != pilot['raw_checkpoints'][step // 120]['state_sha256']):
                    raise ValueError('Original RAW checkpoint/full565 metric differs.')
                row['full_validation'] = full
            results.append(row)
    e.runtime.verify_hashes(watched)
    report = {'all_2401_state_hashes_verified': True, 'all_21_original_raw_boundaries_exact': True,
              'monitor_recomputations': len(results), 'full_validation_recomputations': 21,
              'all_recomputed_values_exact': True, 'measurements': results, 'watched_unchanged': watched,
              'official_test_loaded': False, 'new_training_updates': 0, 'new_noise_draws': 0,
              'seconds': time.perf_counter() - started}
    e.write_json(destination, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('measurements', 'watched_unchanged')}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--authorized', action='store_true')
    parser.add_argument('--gpu-released', action='store_true')
    args = parser.parse_args()
    run(authorized=args.authorized, gpu_released=args.gpu_released)
