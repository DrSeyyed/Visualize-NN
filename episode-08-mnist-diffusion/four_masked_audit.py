"""Explicit saved-run metric and image-cell verification; no training/draws."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

import four_masked_experiment as e
import four_masked_comparison as comparison


def check_page(path, samples):
    count = 0
    with Image.open(path) as image:
        if image.mode != 'RGB' or image.size != (1120, 1424):
            raise AssertionError('Unexpected PNG layout.')
        for index, sample in enumerate(samples):
            pixels = sample[0].mul(255).round().clamp(0, 255).byte().numpy()
            expected = np.repeat(np.repeat(pixels, 4, 0), 4, 1)
            x, y = index % 10 * 112, index // 10 * 138 + 64
            if not np.array_equal(np.asarray(image.crop((x, y, x + 112, y + 112))),
                                  np.repeat(expected[:, :, None], 3, 2)):
                raise AssertionError(('PNG cell mismatch', str(path), index + 1))
            count += 1
    return count


def run(*, authorized=False, gpu_released=False):
    if not authorized:
        raise PermissionError('Explicit post-run audit release required.')
    e.runtime._require_cuda_release(gpu_released)
    destination = e.OUTPUT.parent / 'fours_masked_validation_audit.json'
    if destination.exists():
        raise FileExistsError(destination)
    start = time.perf_counter()
    cache = torch.load(e.OUTPUT / 'pilot.pt', map_location=e.cpu_storage, weights_only=True)
    freeze = json.loads((e.OUTPUT / 'freeze.json').read_text(encoding='utf-8'))
    complete = json.loads((comparison.OUTPUT / 'complete.json').read_text(encoding='utf-8'))
    names = {'decision_before_generation.json', 'input_before_generation.pt',
             'all_outputs_before_diagnostics.pt', 'comparison.pt', 'metrics.json',
             *(f'{bank}_page{page}.png' for bank in ('raw', 'ema', 'baseline_gray', 'baseline_q16') for page in (1, 2))}
    if (complete['completed'] is not True or complete['seed'] != 730043 or complete['count'] != 200
            or complete['states'] != freeze['final_state_sha256']
            or complete['comparison_source_sha256'] != e.sha(comparison.__file__)
            or {Path(p).name for p in complete['files_sha256']} != names
            or any(Path(p).parent != comparison.OUTPUT for p in complete['files_sha256'])):
        raise ValueError('Require all four complete banks and their eight PNGs.')
    watched = {**cache['report']['protected_assets_unchanged'], **complete['files_sha256'],
               str(comparison.OUTPUT / 'complete.json'): e.sha(comparison.OUTPUT / 'complete.json'),
               str(Path(__file__)): e.sha(__file__)}
    for name in ('pilot.pt', 'freeze.json', 'metrics.json', 'declared_inputs.pt',
                 'final_raw_all100.png', 'final_ema_all100.png', 'reference_q16_first100.png'):
        watched[str(e.OUTPUT / name)] = e.sha(e.OUTPUT / name)
    e.runtime.verify_hashes(watched)
    before = e.runtime.rng_snapshot(cuda=True)
    scores, cells = {}, 0
    with e.runtime.cuda_runtime(gpu_released=True):
        model = e.load_generator('raw').to('cuda:0')
        for kind in ('raw', 'ema'):
            history = []
            for entry, row in zip(cache[kind + '_checkpoints'], cache['report']['history'], strict=True):
                model.load_state_dict(entry['state'], strict=True)
                score = e.evaluate(model, cache['validation_tokens'], cache['validation_corrupted'], cache['validation_times'])
                if score != row[kind]:
                    raise AssertionError((kind, entry['step'], score, row[kind]))
                history.append({'step': entry['step'], **score})
            training = e.evaluate(model, cache['training_tokens'], cache['training_corrupted'], cache['training_times'])
            if training != cache['report']['final_training_fixed_task'][kind]:
                raise AssertionError('Final training-task diagnostic differs.')
            scores[kind] = {'validation_history': history, 'final_training': training}
        evidence = torch.load(comparison.OUTPUT / 'comparison.pt', map_location=e.cpu_storage, weights_only=True)
        for key, samples in evidence['banks'].items():
            for page in (1, 2):
                cells += check_page(comparison.OUTPUT / f'{key}_page{page}.png', samples[(page - 1) * 100:page * 100])
        cells += check_page(e.OUTPUT / 'reference_q16_first100.png', e.method.decode(cache['validation_tokens'][:100]))
    after = e.runtime.rng_snapshot(cuda=True)
    if not torch.equal(before['cpu'], after['cpu']) or len(before['cuda']) != len(after['cuda']) or any(
            not torch.equal(a, b) for a, b in zip(before['cuda'], after['cuda'], strict=True)):
        raise AssertionError('Audit changed caller RNG.')
    e.runtime.verify_hashes(watched)
    report = {'completed': True, 'all42_validation_records_exact': True,
              'both_final_training_tasks_exact': True, 'comparison_and_reference_png_cells_exact': cells,
              'fixed_tasks_loaded_not_regenerated': True, 'training_updates': 0, 'new_generation_banks': 0,
              'caller_cpu_cuda_rng_preserved': True, 'seconds': time.perf_counter() - start,
              'watched_sha256': watched, 'scores': scores}
    e.write_json(destination, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('watched_sha256', 'scores')}, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--authorized', action='store_true')
    parser.add_argument('--gpu-released', action='store_true')
    args = parser.parse_args()
    run(authorized=args.authorized, gpu_released=args.gpu_released)
