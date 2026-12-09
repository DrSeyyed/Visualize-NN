"""Retain every known-200 spline-flow and baseline sample; no fresh-bank API."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import four_spline_experiment as experiment
import four_spline_flow as spline
import four_quality_audit as baseline_loader
import four_long_audit as measures
import four_pixelcnn_audit as copying
import four_wgan_comparison as io

ROOT = experiment.FOLDER
OUTPUT = experiment.OUTPUT / 'known730043_200'
KNOWN_CACHE = ROOT / 'code/fours_patch_transformer_cuda_v1/fresh730043_200/audit.pt'
KNOWN_SHA = 'a7bd8d23b694e0a1d91f889826c6b77d371cfea0dc1479e2d655578b8f07b207'


def validate_result(result, count):
    if result.get('metadata', {}).get('inverse_coupling_steps') != 8:
        raise ValueError('Expected the declared eight inverse couplings.')
    for name in ('samples', 'terminal'):
        value = result[name]
        if (value.shape != (count, 1, 28, 28) or value.device.type != 'cpu'
                or value.dtype != torch.float32 or value.requires_grad
                or not bool(torch.isfinite(value).all())):
            raise ValueError('Expected finite detached native float32 CPU outputs.')
    if not torch.equal(result['samples'], result['terminal'].clamp(0, 1)):
        raise ValueError('Display must clip only the saved raw terminal.')


def run(*, authorized=False, gpu_released=False):
    if not authorized:
        raise PermissionError('Explicit known-comparison authorization required.')
    if OUTPUT.exists():
        raise FileExistsError('Never replace or redraw exposed comparison output.')
    experiment.runtime._require_cuda_release(gpu_released)
    ready = experiment.parent.prepare()
    experiment.runtime.verify_hashes({str(KNOWN_CACHE): KNOWN_SHA})
    watched = {**ready['protected'], str(KNOWN_CACHE): KNOWN_SHA,
               **{str(ROOT / name): experiment.sha(ROOT / name) for name in experiment.SOURCE_NAMES},
               str(experiment.PLAN): experiment.sha(experiment.PLAN),
               str(Path(__file__)): experiment.sha(__file__),
               str(Path(spline.__file__)): experiment.sha(spline.__file__)}
    for name in ('pilot.pt', 'freeze.json', 'metrics.json', 'declared_inputs.pt',
                 'final_raw_all100.png', 'final_ema_all100.png'):
        path = experiment.OUTPUT / name
        watched[str(path)] = experiment.sha(path)
    before = experiment.runtime.rng_snapshot(cuda=True)
    with experiment.runtime.cpu_runtime(), experiment.runtime.isolated_rng():
        models = {kind: experiment.load_generator(kind) for kind in ('raw', 'ema')}
        states = {kind: experiment.d._state_sha256(model.state_dict()) for kind, model in models.items()}
        baseline = baseline_loader.load_generator('residual', 'raw')
        baseline_state = experiment.d._state_sha256(baseline.state_dict())
        reference = torch.load(KNOWN_CACHE, map_location=experiment.cpu_storage, weights_only=True)
        if (reference['report']['audit_seed'] != 730043
                or reference['report']['baseline_state_sha256'] != baseline_state):
            raise ValueError('Wrong known-bank baseline reference.')
        noise = reference['generation_noise']
        if noise.shape != (200, 1, 28, 28):
            raise ValueError('Expected every one of the 200 exposed starts.')
        decision = {'family': 'spline_density_flow', 'seed': 730043, 'count': 200,
                    'known_development_not_fresh': True, 'states': states,
                    'baseline_state_sha256': baseline_state,
                    'sampling_device': 'cpu', 'sampling_torch': str(torch.__version__),
                    'official_test_used': False, 'training_or_retuning': False,
                    'fresh730044_drawn': False, 'selected_state': None,
                    'input_sha256': experiment.d._tensor_sha256(noise),
                    'warning': 'Identical latent indices do not imply matched handwriting styles.',
                    'protected_inputs_sha256': watched}
        OUTPUT.mkdir(exist_ok=False)
        io.write_json(OUTPUT / 'selection_before_generation.json', decision)
        experiment.write_pt(OUTPUT / 'noise_before_generation.pt', noise)
        generated = {kind: spline.generate(model, noise) for kind, model in models.items()}
        banks = {kind: result['samples'] for kind, result in generated.items()}
        banks['baseline'] = experiment.parent.p.generate(baseline, noise)
        payload = {'decision': decision, 'generation_noise': noise, 'generated': generated, 'banks': banks}
        # Retain all outputs before any finite/quality/diagnostic decision.
        experiment.write_pt(OUTPUT / 'samples_before_diagnostics.pt', payload)
        for value in generated.values():
            validate_result(value, 200)
        if not torch.equal(banks['baseline'], reference['banks']['baseline_gray']):
            raise AssertionError('Frozen B replay differs; every output remains saved.')
        clean, _ = experiment.d.load_mnist(experiment.d.ROOT, 'train')
        training = clean[ready['inputs']['training_ids']]
        report = {**decision,
            'terminal_diagnostics': {kind: {'minimum': float(value['terminal'].min()),
                'maximum': float(value['terminal'].max()),
                'fraction_outside_01': float(((value['terminal'] < 0) | (value['terminal'] > 1)).float().mean())}
                for kind, value in generated.items()},
            'inverse_roundtrip_max_abs': {kind: float((model(generated[kind]['terminal'] - .5)[0] - noise).abs().max())
                                          for kind, model in models.items()},
            'fragmentation': {kind: measures.fragmentation(images) for kind, images in banks.items()},
            'diversity': {kind: experiment.parent.p.nearest_training(images, training) for kind, images in banks.items()},
            'thresholded_copying': {kind: copying.binary_copying(images.ge(.5).float(),
                                         (training >= .5).float()) for kind, images in banks.items()},
            'visual_review': 'PENDING every output; no automatic promotion',
            'metric_warning': 'Density/unique pixels/connectivity are not semantic accuracy or novelty proofs.'}
        for kind, model in models.items():
            if experiment.d._state_sha256(model.state_dict()) != states[kind]:
                raise AssertionError('Generation changed model state.')
        if experiment.d._state_sha256(baseline.state_dict()) != baseline_state:
            raise AssertionError('Generation changed B.')
        experiment.runtime.verify_hashes(watched)
        experiment.write_pt(OUTPUT / 'comparison.pt', {'report': report, 'generation_noise': noise,
                                                       'generated': generated, 'banks': banks})
        io.write_json(OUTPUT / 'metrics.json', report)
        for start in (0, 100):
            for kind, images in banks.items():
                io.save_page(images[start:start + 100], OUTPUT / f'{kind}_page{start // 100 + 1}.png',
                             kind.upper() + ' / spline trial + B / native grayscale / all200', start + 1,
                             'KNOWN730043 DEVELOPMENT; every output in original order, no replacement')
    after = experiment.runtime.rng_snapshot(cuda=True)
    if not torch.equal(before['cpu'], after['cpu']) or len(before['cuda']) != len(after['cuda']) or any(
            not torch.equal(a, b) for a, b in zip(before['cuda'], after['cuda'], strict=True)):
        raise AssertionError('Comparison changed caller RNG; all outputs retained.')
    experiment.runtime.verify_hashes(watched)
    io.write_json(OUTPUT / 'complete.json', {'completed': True, 'seed': 730043, 'count': 200,
        'states': states, 'comparison_source_sha256': experiment.sha(__file__),
        'files_sha256': {str(path): experiment.sha(path) for path in sorted(OUTPUT.iterdir()) if path.is_file()}})
    print('KNOWN SPLINE200 COMPARISON COMPLETE: ' + str(OUTPUT), flush=True)
    print(json.dumps({'fragmentation_at05': {k: v['0.5']['flagged_count'] for k, v in report['fragmentation'].items()},
                      'unique_8bit': {k: v['unique_8bit_images'] for k, v in report['diversity'].items()},
                      'inverse_roundtrip_max_abs': report['inverse_roundtrip_max_abs']}, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--authorized', action='store_true')
    parser.add_argument('--gpu-released', action='store_true')
    args = parser.parse_args()
    run(authorized=args.authorized, gpu_released=args.gpu_released)
