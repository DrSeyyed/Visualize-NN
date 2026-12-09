"""Known-200 development only: masked RAW/EMA, B native and B 16-level."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import four_masked_experiment as e
import four_quality_audit as baseline_loader
import four_long_audit as measures
import four_wgan_comparison as io

OUTPUT = e.OUTPUT / 'known730043_200'
KNOWN_CACHE = e.FOLDER / 'code/fours_patch_transformer_cuda_v1/fresh730043_200/audit.pt'
KNOWN_SHA = 'a7bd8d23b694e0a1d91f889826c6b77d371cfea0dc1479e2d655578b8f07b207'


def validate_result(result, count):
    if result['metadata'] != {'steps': 64, 'levels': 16, 'initial': 'allMASK16'}:
        raise ValueError('Unexpected categorical sampler contract.')
    e.method._codes(result['tokens'], allow_mask=False)
    samples = result['samples']
    if (samples.shape != (count, 1, 28, 28) or samples.device.type != 'cpu'
            or samples.dtype != torch.float32 or samples.requires_grad
            or not bool(torch.isfinite(samples).all())
            or not torch.equal(samples, e.method.decode(result['tokens']))):
        raise ValueError('Samples must be the unmodified 16-level token decoding.')
    if (result['revealed_per_step'].shape != (64, count)
            or not bool((result['revealed_per_step'] >= 0).all())
            or not torch.equal(result['revealed_per_step'].sum(0), torch.full((count,), 784))):
        raise ValueError('Each pixel must be revealed exactly once.')


def run(*, authorized=False, gpu_released=False):
    if not authorized:
        raise PermissionError('Explicit comparison release required.')
    if OUTPUT.exists():
        raise FileExistsError('Never overwrite an exposed comparison.')
    e.runtime._require_cuda_release(gpu_released)
    reference_data = e.parent.prepare()
    e.runtime.verify_hashes({str(KNOWN_CACHE): KNOWN_SHA})
    watched = {**reference_data['protected'], str(KNOWN_CACHE): KNOWN_SHA,
               str(Path(__file__)): e.sha(__file__), str(e.PLAN): e.sha(e.PLAN),
               **{str(e.FOLDER / name): e.sha(e.FOLDER / name) for name in e.SOURCE_NAMES}}
    for name in ('pilot.pt', 'freeze.json', 'metrics.json', 'declared_inputs.pt',
                 'final_raw_all100.png', 'final_ema_all100.png', 'reference_q16_first100.png'):
        watched[str(e.OUTPUT / name)] = e.sha(e.OUTPUT / name)
    before = e.runtime.rng_snapshot(cuda=True)
    with e.runtime.cpu_runtime(), e.runtime.isolated_rng():
        models = {kind: e.load_generator(kind) for kind in ('raw', 'ema')}
        states = {kind: e.d._state_sha256(model.state_dict()) for kind, model in models.items()}
        baseline = baseline_loader.load_generator('residual', 'raw')
        baseline_state = e.d._state_sha256(baseline.state_dict())
        reference = torch.load(KNOWN_CACHE, map_location=e.cpu_storage, weights_only=True)
        if (reference['report']['audit_seed'] != 730043
                or reference['report']['baseline_state_sha256'] != baseline_state):
            raise ValueError('Wrong exposed bank or B reference.')
        noise = reference['generation_noise']
        if noise.shape != (200, 1, 28, 28):
            raise ValueError('Require every one of the 200 exposed rows.')
        decision = {'family': 'masked_categorical_diffusion', 'seed': 730043, 'count': 200,
                    'known_development_not_fresh': True, 'states': states,
                    'baseline_state_sha256': baseline_state, 'sampling_device': 'cpu',
                    'sampling_torch': str(torch.__version__), 'official_test_used': False,
                    'retuning_or_training': False, 'fresh730044_drawn': False,
                    'input_sha256': e.d._tensor_sha256(noise), 'protected_inputs_sha256': watched,
                    'randomness': 'hashed per-row expansion of all784 original Gaussian values; not literal Gaussian corruption',
                    'warning': 'Same row index is not matched handwriting style across different methods.'}
        OUTPUT.mkdir(exist_ok=False)
        io.write_json(OUTPUT / 'decision_before_generation.json', decision)
        e.write_pt(OUTPUT / 'input_before_generation.pt', noise)
        generated = {kind: e.method.generate(model, noise) for kind, model in models.items()}
        banks = {kind: value['samples'] for kind, value in generated.items()}
        banks['baseline_gray'] = e.parent.p.generate(baseline, noise)
        banks['baseline_q16'] = (banks['baseline_gray'] * 15).round() / 15
        e.write_pt(OUTPUT / 'all_outputs_before_diagnostics.pt',
                   {'decision': decision, 'generation_noise': noise, 'generated': generated, 'banks': banks})
        for value in generated.values():
            validate_result(value, 200)
        if not torch.equal(banks['baseline_gray'], reference['banks']['baseline_gray']):
            raise AssertionError('Native B replay differs; all outputs retained.')
        clean, _ = e.d.load_mnist(e.d.ROOT, 'train')
        training = clean[reference_data['inputs']['training_ids']]
        report = {**decision,
                  'fragmentation': {key: measures.fragmentation(images) for key, images in banks.items()},
                  'diversity': {key: e.parent.p.nearest_training(images, training) for key, images in banks.items()},
                  'visual_review': 'PENDING every output; no automatic promotion',
                  'metric_warning': 'Posterior CE, pixel uniqueness and connectivity are not semantic accuracy.'}
        for kind, model in models.items():
            if e.d._state_sha256(model.state_dict()) != states[kind]:
                raise AssertionError('Generation changed a candidate state.')
        if e.d._state_sha256(baseline.state_dict()) != baseline_state:
            raise AssertionError('Generation changed B.')
        e.runtime.verify_hashes(watched)
        e.write_pt(OUTPUT / 'comparison.pt', {'report': report, 'generation_noise': noise,
                                            'generated': generated, 'banks': banks})
        io.write_json(OUTPUT / 'metrics.json', report)
        for start in (0, 100):
            for key, images in banks.items():
                io.save_page(images[start:start + 100], OUTPUT / f'{key}_page{start // 100 + 1}.png',
                             key.upper() + ' / MASKED DIFFUSION + B / all200 / original order', start + 1,
                             'KNOWN730043 development; no removed/replaced outputs; B native and16-level controls')
    after = e.runtime.rng_snapshot(cuda=True)
    if not torch.equal(before['cpu'], after['cpu']) or len(before['cuda']) != len(after['cuda']) or any(
            not torch.equal(a, b) for a, b in zip(before['cuda'], after['cuda'], strict=True)):
        raise AssertionError('Comparison changed caller RNG; evidence retained.')
    e.runtime.verify_hashes(watched)
    io.write_json(OUTPUT / 'complete.json', {'completed': True, 'seed': 730043, 'count': 200,
                  'states': states, 'comparison_source_sha256': e.sha(__file__),
                  'files_sha256': {str(path): e.sha(path) for path in sorted(OUTPUT.iterdir()) if path.is_file()}})
    print('KNOWN MASKED200 COMPARISON COMPLETE: ' + str(OUTPUT), flush=True)
    print(json.dumps({'fragmentation05': {k: v['0.5']['flagged_count'] for k, v in report['fragmentation'].items()},
                      'unique_8bit': {k: v['unique_8bit_images'] for k, v in report['diversity'].items()}}, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--authorized', action='store_true')
    parser.add_argument('--gpu-released', action='store_true')
    args = parser.parse_args()
    run(authorized=args.authorized, gpu_released=args.gpu_released)
