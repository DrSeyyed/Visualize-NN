"""Explicit post-run validation and PNG-cell audit; no training or noise draws."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

import four_otcfm as f
import four_otcfm_checkpoint_io as checkpoint_io
import four_otcfm_comparison as comparison


def run(*, authorized=False, gpu_released=False):
    if not authorized:
        raise PermissionError('Explicit post-run audit release required.')
    f.h._require_cuda_release(gpu_released)
    destination = f.OUTPUT.parent / 'fours_otcfm_recorded_validation_audit.json'
    if destination.exists():
        raise FileExistsError(destination)
    watched = comparison.portable_evidence()
    watched[str(Path(__file__))] = f._sha(__file__)
    watched[str(Path(comparison.__file__))] = f._sha(comparison.__file__)
    completed = json.loads((comparison.KNOWN_OUTPUT / 'complete.json').read_text(encoding='utf-8'))
    watched.update(comparison.validate_known_evidence('icfm_raw', completed['states']['icfm_raw']))
    before = f.h.rng_snapshot(cuda=True)
    started = time.perf_counter()
    scores, cell_count = {}, 0
    with f.h.cpu_runtime(), f.h.cuda_runtime(gpu_released=True), f.h.isolated_rng():
        inputs = comparison.load_checkpoint(f.OUTPUT / 'declared_inputs.pt')
        for variant in f.VARIANTS:
            cache = comparison.load_checkpoint(f.OUTPUT / variant / 'pilot.pt')
            model = f._portable(cache['raw_checkpoints'][0]['state'])
            model._gpu_released = True  # Explicit release was checked before any CUDA use.
            model = model.to('cuda:0')
            for kind in ('raw', 'ema'):
                history = []
                for saved, metric in zip(cache[kind + '_checkpoints'], cache['report']['history'], strict=True):
                    model.load_state_dict(saved['state'], strict=True)
                    actual = f.evaluate(model, inputs, gpu_released=True)
                    if actual != metric[kind]:
                        raise AssertionError((variant, kind, saved['step'], actual, metric[kind]))
                    history.append({'step': saved['step'], **actual})
                scores[variant + '_' + kind] = history
            del model, cache
        evidence = torch.load(comparison.KNOWN_OUTPUT / 'comparison.pt',
                              map_location=checkpoint_io._cpu, weights_only=True)
        for key, samples in evidence['banks'].items():
            for page in (1, 2):
                path = comparison.KNOWN_OUTPUT / f'{key}_page{page}.png'
                with Image.open(path) as image:
                    if image.mode != 'RGB' or image.size != (1120, 1424):
                        raise AssertionError('Unexpected PNG layout')
                    for offset in range(100):
                        index = (page - 1) * 100 + offset
                        pixels = samples[index, 0].mul(255).round().clamp(0, 255).byte().numpy()
                        expected = np.repeat(np.repeat(pixels, 4, axis=0), 4, axis=1)
                        x, y = offset % 10 * 112, offset // 10 * 138 + 64
                        actual = np.asarray(image.crop((x, y, x + 112, y + 112)))
                        if not np.array_equal(actual, np.repeat(expected[:, :, None], 3, axis=2)):
                            raise AssertionError(('PNG cell mismatch', key, index + 1))
                        cell_count += 1
    after = f.h.rng_snapshot(cuda=True)
    if not torch.equal(before['cpu'], after['cpu']) or len(before['cuda']) != len(after['cuda']) or any(
            not torch.equal(a, b) for a, b in zip(before['cuda'], after['cuda'], strict=True)):
        raise AssertionError('Audit changed caller RNG')
    f.h.verify_hashes(watched)
    report = {'completed': True, 'validation_state_task_pairs': 168,
              'all_recorded_validation_metrics_exact': True, 'known_png_cells_exact': cell_count,
              'fixed_tasks_loaded_not_regenerated': True, 'training_updates': 0, 'noise_draws': 0,
              'caller_cpu_cuda_rng_unchanged': True, 'seconds': time.perf_counter() - started,
              'portable_manifest_sha256': comparison.PORTABLE_MANIFEST_SHA,
              'watched_sha256': watched, 'validation_scores': scores}
    comparison.io_helpers.write_json(destination, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('watched_sha256', 'validation_scores')}, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--authorized', action='store_true')
    parser.add_argument('--gpu-released', action='store_true')
    args = parser.parse_args()
    run(authorized=args.authorized, gpu_released=args.gpu_released)
