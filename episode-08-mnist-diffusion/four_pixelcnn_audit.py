"""Reserved200 audit only after explicit final-state whole100 quality selection.

Writes selection before drawing seed730043. No fitting/filtering/official test.
Preserves binary samples, original B and thresholded B; not matched styles.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import diffusion as d
import pilot_fours as p
import four_quality_audit as q
import four_long_audit as metrics
import four_pixelcnn as candidate

OUTPUT = d.ROOT / d.EPISODE / 'code/fours_pixelcnn_v1/unseen200'
SEED, COUNT = 730043, 200


def binary_copying(samples: torch.Tensor, training_binary: torch.Tensor) -> dict:
    if not bool(((samples == 0) | (samples == 1)).all()) or not bool(((training_binary == 0) | (training_binary == 1)).all()):
        raise ValueError('Exact binary comparisons require binary pixels.')
    nearest = p.nearest_training(samples, training_binary)
    hamming = [round(value * 784) for value in nearest['nearest_training_pixel_mse']]
    return {'nearest_training_hamming': hamming, 'exact_training_image_matches': sum(value == 0 for value in hamming),
            'distinct_binary_images': nearest['unique_8bit_images'],
            'interpretation': 'No exact match does not prove novelty/generalization; no output selection.'}


def verify_full_decisions(model: torch.nn.Module, samples: torch.Tensor, uniforms: torch.Tensor) -> dict:
    """Replay stored raster decisions using parallel teacher logits, no new draw."""
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            probabilities = model(samples).double().sigmoid()
            replay = candidate.bernoulli_quantile(probabilities, uniforms)
            margin = (uniforms - (1 - probabilities)).abs().min().item()
    finally:
        model.train(was_training)
    return {'pixels_checked': samples.numel(), 'differing_decisions': int((replay != samples).sum()),
            'minimum_uniform_threshold_margin': margin,
            'interpretation': 'Full teacher logits on recorded samples; cache/full floating-point rounding can matter at extremely close thresholds.'}


def run(kind: str, reason: str, output: Path = OUTPUT) -> dict:
    if kind not in ('raw', 'ema') or not reason.strip():
        raise ValueError('Choose final RAW/EMA from the complete development bank first.')
    output = output.resolve()
    if output != OUTPUT.resolve():
        raise ValueError('Only the declared PixelCNN unseen200 directory is allowed.')
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rng = torch.get_rng_state().clone()
    selected = candidate.load_generator(kind)
    baseline = q.load_generator('residual', 'raw')
    ready = candidate.prepare()
    watched = [Path(__file__), Path(candidate.__file__), Path(d.__file__), Path(p.__file__),
               Path(q.__file__), Path(metrics.__file__), candidate.OUTPUT / 'pilot.pt',
               candidate.OUTPUT / 'freeze.json', d.ROOT / d.EPISODE / 'code/fours_residual_v1/pilot.pt']
    hashes = {str(path): p.file_sha256(path) for path in watched}
    states = {'selected': d._state_sha256(selected.state_dict()), 'baseline': d._state_sha256(baseline.state_dict())}
    decision = {'candidate': 'fours_pixelcnn_v1', 'state_kind': kind, 'final_update': 2400,
                'reason_selected_before_audit': reason, 'audit_seed': SEED, 'audit_count': COUNT,
                'selected_state_sha256': states['selected'], 'baseline_state_sha256': states['baseline'],
                'representation': 'PixelCNN native binary; B original grayscale and thresholded>=.5 both retained',
                'pairing': 'Same Gaussian bank, not same handwriting-style semantics',
                'official_test_loaded': False, 'training_or_retuning_permitted': False, 'protected_inputs_sha256': hashes}
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'selection_before_audit.json').open('x', encoding='utf-8') as stream:
        json.dump(decision, stream, indent=2, allow_nan=False)
    # First use of the fresh bank follows persisted, exclusive state selection.
    noise = q.audit_noise(SEED)
    actual = selected.generate(noise)
    paired = p.generate(baseline, noise)
    binary_baseline = paired.ge(.5).float()
    for start in (0, 100):
        page = start // 100 + 1
        for name, images, title in (
            ('selected', actual['samples'], f'PIXELCNN C8 {kind.upper()} / native BINARY / all200'),
            ('baseline', paired, 'RESIDUAL B RAW / original GRAYSCALE / all200'),
            ('baseline_binary', binary_baseline, 'RESIDUAL B RAW / THRESHOLDED>=0.5 / all200')):
            q.save_page(images[start:start + 100], output / f'{name}_page{page}.png', title, start + 1, SEED)
    report = {**decision, 'selected_diversity': p.nearest_training(actual['samples'], ready['training_clean']),
              'selected_binary_copying': binary_copying(actual['samples'], ready['inputs']['training_binary']),
              'full_teacher_decision_replay': verify_full_decisions(selected, actual['samples'], actual['uniforms']),
              'baseline_diversity': p.nearest_training(paired, ready['training_clean']),
              'fragmentation': {'selected': metrics.fragmentation(actual['samples']),
                                'baseline_gray': metrics.fragmentation(paired),
                                'baseline_binary': metrics.fragmentation(binary_baseline),
                                'real_binary_validation': metrics.fragmentation(ready['inputs']['validation_binary'])},
              'visual_review': 'PENDING review of every output; none rejected/replaced',
              'warning': 'Connectivity,unique pixels and distances are not semantic quality scores.'}
    if not torch.equal(rng, torch.get_rng_state()):
        raise AssertionError('Audit changed global RNG.')
    for name, model in (('selected', selected), ('baseline', baseline)):
        if d._state_sha256(model.state_dict()) != states[name]:
            raise AssertionError('Inference changed frozen weights/masks.')
    if any(p.file_sha256(Path(path)) != value for path, value in hashes.items()):
        raise AssertionError('A protected input changed.')
    with (output / 'audit.pt').open('xb') as stream:
        torch.save({'report': report, 'generation_noise': noise, 'generation_uniforms': actual['uniforms'],
                    'selected_samples': actual['samples'], 'baseline_samples': paired, 'baseline_binary': binary_baseline}, stream)
    with (output / 'metrics.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    if report['full_teacher_decision_replay']['differing_decisions'] != 0:
        raise AssertionError('Cached/full decisions differ; all audit tensors and measurements were preserved for diagnosis.')
    print('PIXELCNN FRESH200 AUDIT COMPLETE: ' + str(output), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', choices=('raw', 'ema'), required=True)
    parser.add_argument('--reason', required=True)
    args = parser.parse_args()
    run(args.state, args.reason)
