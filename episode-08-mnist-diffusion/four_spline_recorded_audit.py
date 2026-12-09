"""Post-run exact saved-task validation and every known comparison PNG cell."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

import four_spline_experiment as experiment
import four_spline_comparison as comparison


def run(*, authorized=False, gpu_released=False):
    if not authorized:
        raise PermissionError('Explicit saved-run audit authorization required.')
    experiment.runtime._require_cuda_release(gpu_released)
    destination = experiment.OUTPUT.parent / 'fours_spline_recorded_validation_audit.json'
    if destination.exists():
        raise FileExistsError(destination)
    started = time.perf_counter()
    cache = torch.load(experiment.OUTPUT / 'pilot.pt', map_location=experiment.cpu_storage, weights_only=True)
    freeze = json.loads((experiment.OUTPUT / 'freeze.json').read_text(encoding='utf-8'))
    completion = json.loads((comparison.OUTPUT / 'complete.json').read_text(encoding='utf-8'))
    if (not completion['completed'] or completion['seed'] != 730043 or completion['count'] != 200
            or completion['states'] != freeze['final_state_sha256']
            or completion['comparison_source_sha256'] != experiment.sha(comparison.__file__)):
        raise ValueError('Require completed known200 comparison.')
    expected_names = {'comparison.pt', 'metrics.json', 'selection_before_generation.json',
                      'noise_before_generation.pt', 'samples_before_diagnostics.pt',
                      *(f'{bank}_page{page}.png' for bank in ('raw', 'ema', 'baseline') for page in (1, 2))}
    if ({Path(path).name for path in completion['files_sha256']} != expected_names
            or any(Path(path).parent != comparison.OUTPUT for path in completion['files_sha256'])):
        raise ValueError('Require all three banks and their six complete PNG pages.')
    watched = {**cache['report']['protected_assets_unchanged'], **completion['files_sha256'],
               str(comparison.OUTPUT / 'complete.json'): experiment.sha(comparison.OUTPUT / 'complete.json'),
               str(Path(__file__)): experiment.sha(__file__),
               str(Path(comparison.__file__)): experiment.sha(comparison.__file__)}
    for name in ('pilot.pt', 'freeze.json', 'metrics.json', 'declared_inputs.pt'):
        watched[str(experiment.OUTPUT / name)] = experiment.sha(experiment.OUTPUT / name)
    experiment.runtime.verify_hashes(watched)
    before = experiment.runtime.rng_snapshot(cuda=True)
    scores, cells = {}, 0
    with experiment.runtime.cuda_runtime(gpu_released=True):
        # Strict verified loader checks every source, state, fixed input and bank.
        model = experiment.load_generator('raw').to('cuda:0')
        for kind in ('raw', 'ema'):
            history = []
            for entry, row in zip(cache[kind + '_checkpoints'], cache['report']['history'], strict=True):
                model.load_state_dict(entry['state'], strict=True)
                actual = experiment.evaluate(model, cache['validation_dequantized'])
                if actual != row[kind]:
                    raise AssertionError((kind, entry['step'], actual, row[kind]))
                history.append({'step': entry['step'], **actual})
            training = experiment.evaluate(model, cache['training_eval_dequantized'])
            if training != cache['report']['final_training_fixed_task'][kind]:
                raise AssertionError('Final fixed-training density metric differs.')
            scores[kind] = {'validation_history': history, 'final_training': training}
        evidence = torch.load(comparison.OUTPUT / 'comparison.pt', map_location=experiment.cpu_storage, weights_only=True)
        for bank, samples in evidence['banks'].items():
            for page in (1, 2):
                with Image.open(comparison.OUTPUT / f'{bank}_page{page}.png') as image:
                    if image.mode != 'RGB' or image.size != (1120, 1424):
                        raise AssertionError('Unexpected PNG format/layout.')
                    for offset in range(100):
                        pixels = samples[(page - 1) * 100 + offset, 0].mul(255).round().clamp(0, 255).byte().numpy()
                        expected = np.repeat(np.repeat(pixels, 4, 0), 4, 1)
                        x, y = offset % 10 * 112, offset // 10 * 138 + 64
                        actual = np.asarray(image.crop((x, y, x + 112, y + 112)))
                        if not np.array_equal(actual, np.repeat(expected[:, :, None], 3, 2)):
                            raise AssertionError(('PNG mismatch', bank, page, offset + 1))
                        cells += 1
    after = experiment.runtime.rng_snapshot(cuda=True)
    if not torch.equal(before['cpu'], after['cpu']) or len(before['cuda']) != len(after['cuda']) or any(
            not torch.equal(a, b) for a, b in zip(before['cuda'], after['cuda'], strict=True)):
        raise AssertionError('Audit changed caller RNG.')
    experiment.runtime.verify_hashes(watched)
    report = {'completed': True, 'all42_saved_validation_records_exact': True,
              'both_final_training_diagnostics_exact': True, 'known_png_cells_exact': cells,
              'validation_fixed_tasks_loaded_not_regenerated': True, 'training_updates': 0,
              'noise_draws': 0, 'caller_cpu_cuda_rng_preserved': True,
              'seconds': time.perf_counter() - started, 'watched_sha256': watched, 'scores': scores}
    experiment.write_json(destination, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('watched_sha256', 'scores')}, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--authorized', action='store_true')
    parser.add_argument('--gpu-released', action='store_true')
    args = parser.parse_args()
    run(authorized=args.authorized, gpu_released=args.gpu_released)
