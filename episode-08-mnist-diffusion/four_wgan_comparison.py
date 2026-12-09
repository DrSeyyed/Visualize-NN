"""Unfiltered WGAN development comparison and optional one-shot frozen audit.

Known730043 is already exposed. Fresh730044 is drawn only after an exclusive
durable final-state selection; never train, filter or redraw exposed outputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

import diffusion as d
import pilot_fours as p
import four_quality_audit as q
import four_long_audit as measures
import four_pixelcnn_audit as binary_checks
import four_patch_transformer_cuda as lineage
import four_wgan_gp as candidate

ROOT = lineage.FOLDER
KNOWN_CACHE = ROOT / 'code/fours_patch_transformer_cuda_v1/fresh730043_200/audit.pt'
KNOWN_SHA = 'a7bd8d23b694e0a1d91f889826c6b77d371cfea0dc1479e2d655578b8f07b207'
PLAN = ROOT / 'code/wgan_gp_plan.json'
PLAN_SHA = '05891fbe039faa56876bf1bde5620a5814ad8154bd8d46a5d2e30b54a2dba18f'
KNOWN_OUTPUT = candidate.OUTPUT / 'known730043_200'
FRESH_OUTPUT = candidate.OUTPUT / 'fresh730044_200'
FRESH_SEED, COUNT = 730044, 200


def write_json(path: Path, value: dict) -> None:
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def save_page(samples: torch.Tensor, path: Path, title: str, first: int, note: str) -> None:
    if path.exists():
        raise FileExistsError(path)
    if samples.shape != (100, 1, 28, 28):
        raise ValueError('Exactly100 ordered images per page required.')
    image = Image.new('RGB', (1120, 1424), '#111827')
    draw = ImageDraw.Draw(image)
    draw.text((10, 10), title, fill='white')
    draw.text((10, 26), note, fill='white')
    for offset, sample in enumerate(samples[:, 0]):
        x, y = offset % 10 * 112, offset // 10 * 138 + 44
        draw.text((x + 4, y + 1), str(first + offset), fill='white')
        pixels = sample.mul(255).round().clamp(0, 255).byte().numpy()
        image.paste(Image.fromarray(pixels).resize((112, 112), Image.Resampling.NEAREST), (x, y + 20))
    image.save(path)
    image.close()


def checked_samples(model: torch.nn.Module, noise: torch.Tensor) -> torch.Tensor:
    samples = candidate.generate(model, noise)
    if (not isinstance(samples, torch.Tensor) or samples.shape != (len(noise), 1, 28, 28)
            or samples.device.type != 'cpu' or samples.dtype != torch.float32 or samples.requires_grad
            or not bool(torch.isfinite(samples).all())
            or not bool(((samples >= 0) & (samples <= 1)).all())):
        raise ValueError('Expected CPU float32 native grayscale samples in [0,1].')
    return samples


def fresh_noise_after_selection(output: Path, decision: dict) -> torch.Tensor:
    saved = json.loads((output / 'selection_before_generation.json').read_text(encoding='utf-8'))
    if saved != decision or saved['seed'] != FRESH_SEED or saved['count'] != COUNT:
        raise ValueError('Fresh bank requires identical durable pre-draw decision.')
    if saved['state_kind'] not in ('raw', 'ema') or len(saved['selected_state_sha256']) != 64:
        raise ValueError('Predetermined full final state required.')
    return torch.randn((COUNT, 1, 28, 28), generator=torch.Generator().manual_seed(FRESH_SEED))


def validate_known_evidence(kind: str, state_sha: str) -> dict:
    """A partial metrics file is not completed development evidence."""
    completed = json.loads((KNOWN_OUTPUT / 'complete.json').read_text(encoding='utf-8'))
    report = json.loads((KNOWN_OUTPUT / 'metrics.json').read_text(encoding='utf-8'))
    if (completed.get('completed') is not True or completed.get('mode') != 'known'
            or completed.get('seed') != 730043 or completed.get('count') != COUNT
            or completed.get('states') != report.get('states')
            or set(report.get('states', {})) != {'raw', 'ema'}
            or report['states'][kind] != state_sha
            or report.get('mode') != 'known' or report.get('seed') != 730043
            or report.get('count') != COUNT
            or completed.get('comparison_source_sha256') != p.file_sha256(Path(__file__))):
        raise ValueError('Completed development evidence/state/source does not match final selection.')
    required = {'comparison.pt', 'metrics.json', 'selection_before_generation.json',
                'noise_before_generation.pt', 'samples_before_diagnostics.pt',
                *(f'{bank}_page{page}.png' for bank in ('raw', 'ema', 'baseline') for page in (1, 2))}
    paths = {Path(path).name for path in completed.get('files_sha256', {})}
    if paths != required or any(Path(path).parent != KNOWN_OUTPUT for path in completed['files_sha256']):
        raise ValueError('Development evidence must contain every original bank and all six pages.')
    lineage.verify_hashes(completed['files_sha256'])
    return {'completion_sha256': p.file_sha256(KNOWN_OUTPUT / 'complete.json'),
            'states': completed['states'],
            'files_sha256': {**completed['files_sha256'],
                             str(KNOWN_OUTPUT / 'complete.json'): p.file_sha256(KNOWN_OUTPUT / 'complete.json')}}


def run(mode: str, *, authorized: bool = False, state_kind: str | None = None,
        reason: str = '', expected_state_sha: str = '') -> dict:
    if not authorized:
        raise RuntimeError('Explicit comparison authorization required.')
    if mode not in ('known', 'fresh'):
        raise ValueError('Choose known or fresh comparison.')
    if mode == 'fresh' and (state_kind not in ('raw', 'ema') or not reason.strip()
                            or len(expected_state_sha) != 64):
        raise ValueError('Freeze final RAW/EMA, selection reason and full state hash before fresh audit.')
    output = KNOWN_OUTPUT if mode == 'known' else FRESH_OUTPUT
    if output.exists():
        raise FileExistsError('No overwriting or redrawing exposed comparisons: ' + str(output))
    if mode == 'fresh' and not (KNOWN_OUTPUT / 'complete.json').is_file():
        raise ValueError('Complete whole200 development evidence before final selection.')
    lineage._require_cuda_release(True)
    ready = lineage.prepare()
    lineage.verify_hashes({str(PLAN): PLAN_SHA, str(KNOWN_CACHE): KNOWN_SHA})
    watched = {**ready['protected'], **{str(path): p.file_sha256(path) for path in
               (Path(__file__), Path(candidate.__file__), ROOT / 'test_four_wgan_gp.py',
                candidate.OUTPUT / 'pilot.pt', candidate.OUTPUT / 'freeze.json', PLAN,
                KNOWN_CACHE, Path(q.__file__), Path(measures.__file__), Path(binary_checks.__file__))}}
    before = lineage.rng_snapshot(cuda=True)
    with lineage.cpu_runtime(), lineage.isolated_rng():
        kinds = ('raw', 'ema') if mode == 'known' else (state_kind,)
        models = {kind: candidate.load_generator(kind) for kind in kinds}
        states = {kind: d._state_sha256(model.state_dict()) for kind, model in models.items()}
        if mode == 'fresh' and states[state_kind] != expected_state_sha:
            raise ValueError('Selected generator state changed before the audit.')
        development = validate_known_evidence(state_kind, states[state_kind]) if mode == 'fresh' else None
        if development is not None:
            watched.update(development['files_sha256'])
        baseline = q.load_generator('residual', 'raw')
        baseline_state = d._state_sha256(baseline.state_dict())
        decision = {'candidate': 'from_scratch_convolutional_WGAN_GP',
                    'purpose': 'Known DEVELOPMENT comparison' if mode == 'known' else 'One frozen fresh audit',
                    'mode': mode, 'seed': 730043 if mode == 'known' else FRESH_SEED,
                    'count': COUNT, 'state_kind': 'both' if mode == 'known' else state_kind,
                    'states': states, 'selected_state_sha256': None if mode == 'known' else states[state_kind],
                    'reason_selected_before_draw': reason if mode == 'fresh' else 'Both final states; development only',
                    'generator_updates': 2400, 'critic_updates': 12000,
                    'baseline': 'residual B final2400 RAW DDIM32', 'baseline_state_sha256': baseline_state,
                    'sampling_torch': str(torch.__version__), 'sampling_device': 'cpu',
                    'latent_mapping': 'first128 flattened Gaussian components; no temperature or rejection',
                    'comparison': 'Same Gaussian tensors, not matched handwriting-style identities; training budgets differ',
                    'training_or_retuning_permitted': False, 'official_test_examples_used': False,
                    'completed_development_evidence': development,
                    'protected_inputs_sha256': watched}
        output.mkdir(exist_ok=False)
        write_json(output / 'selection_before_generation.json', decision)
        if mode == 'known':
            old = torch.load(KNOWN_CACHE, map_location='cpu', weights_only=True)
            if old['report']['audit_seed'] != 730043 or old['report']['baseline_state_sha256'] != baseline_state:
                raise ValueError('Wrong already-seen baseline reference.')
            noise = old['generation_noise']
        else:
            noise = fresh_noise_after_selection(output, decision)
        with (output / 'noise_before_generation.pt').open('xb') as stream:
            torch.save(noise, stream)
        banks = {kind: checked_samples(model, noise) for kind, model in models.items()}
        # Recompute B even for known noise; exact saved-B replay is checked below.
        banks['baseline'] = p.generate(baseline, noise)
        if mode == 'known' and not torch.equal(banks['baseline'], old['banks']['baseline_gray']):
            with (output / 'baseline_replay_failure.pt').open('xb') as stream:
                torch.save({'noise': noise, 'banks': banks}, stream)
            raise AssertionError('Frozen B replay differs; outputs retained, do not reinterpret bank.')
        with (output / 'samples_before_diagnostics.pt').open('xb') as stream:
            torch.save({'decision': decision, 'generation_noise': noise,
                        'latents': noise.flatten(1)[:, :128].clone(), 'banks': banks}, stream)
        clean, _ = d.load_mnist(d.ROOT, 'train')
        training = clean[ready['inputs']['training_ids']]
        report = {**decision, 'input_sha256': d._tensor_sha256(noise),
                  'fragmentation': {kind: measures.fragmentation(images) for kind, images in banks.items()},
                  'diversity': {kind: p.nearest_training(images, training) for kind, images in banks.items()},
                  'thresholded_copying': {kind: binary_checks.binary_copying(images.ge(.5).float(),
                                                ready['inputs']['training_binary']) for kind, images in banks.items()},
                  'visual_review': 'PENDING every output; no automatic production promotion',
                  'warning': 'Loss, connectivity, classifier labels and pixel uniqueness do not establish semantic quality or general novelty.'}
        for kind, model in models.items():
            if d._state_sha256(model.state_dict()) != states[kind]:
                raise AssertionError('Inference modified frozen generator; outputs retained.')
        if d._state_sha256(baseline.state_dict()) != baseline_state:
            raise AssertionError('Inference modified frozen baseline; outputs retained.')
        lineage.verify_hashes(watched)
        with (output / 'comparison.pt').open('xb') as stream:
            torch.save({'report': report, 'generation_noise': noise,
                        'latents': noise.flatten(1)[:, :128].clone(), 'banks': banks}, stream)
        write_json(output / 'metrics.json', report)
        for start in (0, 100):
            for kind, images in banks.items():
                note = ('KNOWN seed730043 / DEVELOPMENT, not fresh / ' if mode == 'known' else 'FRESH seed730044 / frozen selection / ')
                save_page(images[start:start + 100], output / f'{kind}_page{start // 100 + 1}.png',
                          kind.upper() + ' / native grayscale / all200 / final2400G,12000D' if kind != 'baseline'
                          else 'BASELINE B / native grayscale / all200 / final2400',
                          start + 1, note + 'original order; no rejected or replaced images')
    after = lineage.rng_snapshot(cuda=True)
    if not torch.equal(before['cpu'], after['cpu']) or len(before['cuda']) != len(after['cuda']) or any(
            not torch.equal(left, right) for left, right in zip(before['cuda'], after['cuda'], strict=True)):
        raise AssertionError('Comparison changed caller RNG; all evidence retained.')
    lineage.verify_hashes(watched)
    write_json(output / 'complete.json', {'completed': True, 'mode': mode,
               'seed': decision['seed'], 'count': COUNT, 'states': states,
               'comparison_source_sha256': p.file_sha256(Path(__file__)),
               'files_sha256': {str(path): p.file_sha256(path) for path in sorted(output.iterdir()) if path.is_file()}})
    print(mode.upper() + ' WGAN200 COMPARISON COMPLETE: ' + str(output), flush=True)
    print(json.dumps({'fragmentation_at05': {kind: value['0.5']['flagged_count']
                      for kind, value in report['fragmentation'].items()},
                      'unique_8bit': {kind: value['unique_8bit_images']
                      for kind, value in report['diversity'].items()}}, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('known', 'fresh'), required=True)
    parser.add_argument('--authorized', action='store_true')
    parser.add_argument('--state', choices=('raw', 'ema'))
    parser.add_argument('--reason', default='')
    parser.add_argument('--state-sha', default='')
    arguments = parser.parse_args()
    run(arguments.mode, authorized=arguments.authorized, state_kind=arguments.state,
        reason=arguments.reason, expected_state_sha=arguments.state_sha)
