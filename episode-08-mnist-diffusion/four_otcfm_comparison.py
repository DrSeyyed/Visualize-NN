"""All-output paired flow-matching development comparison; optional frozen audit.

Known730043 is development only. Fresh730044 requires completed all-bank
evidence and durable final variant/state choice before any noise draw.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import torch

import diffusion as d
import pilot_fours as p
import four_quality_audit as q
import four_long_audit as measures
import four_pixelcnn_audit as binary_checks
import four_patch_transformer_cuda as lineage
import four_wgan_comparison as io_helpers
import four_otcfm as candidate
import four_otcfm_checkpoint_io as checkpoint_io

ROOT = lineage.FOLDER
KNOWN_CACHE = ROOT / 'code/fours_patch_transformer_cuda_v1/fresh730043_200/audit.pt'
KNOWN_SHA = 'a7bd8d23b694e0a1d91f889826c6b77d371cfea0dc1479e2d655578b8f07b207'
PLAN = ROOT / 'code/otcfm_plan.json'
PLAN_SHA = '9cbf38aa653c43941b3059b285eb05879e2c0e733b4dc2bdd989e2142afa521e'
KNOWN_OUTPUT = candidate.OUTPUT / 'known730043_200'
FRESH_OUTPUT = candidate.OUTPUT / 'fresh730044_200'
QUALITY_GATE = candidate.OUTPUT / 'quality_gate.json'
KEYS = ('icfm_raw', 'icfm_ema', 'otcfm_raw', 'otcfm_ema')
FRESH_SEED, COUNT = 730044, 200
PORTABLE_MANIFEST_SHA = '9f50215f7823f1fc32a6be69da22c9fb77bd5ff1b0fe8d16d7f78b56d1ebf0cd'
ORIGINAL_SNAPSHOT = ROOT / 'code/otcfm_original_artifacts_sha256.json'
ORIGINAL_SNAPSHOT_SHA = '8024640b0c549d87d3862e8af25726194d3421229be2bd7ce94a46e1c65ae4c1'


@contextmanager
def plain_checkpoint_load():
    """Single-threaded consumer boundary: narrow globals, restore exactly.

    Lazy PyTorch RNG/dynamo imports register additional distributed classes.
    None is needed to read these tensor/plain-metadata checkpoints. Temporarily
    remove user-added globals; never grant any pickle class an exemption here.
    """
    previous = list(torch.serialization.get_safe_globals())
    torch.serialization.clear_safe_globals()
    try:
        yield
    finally:
        torch.serialization.clear_safe_globals()
        torch.serialization.add_safe_globals(previous)


def load_checkpoint(path):
    with plain_checkpoint_load():
        return checkpoint_io.load(path, manifest_sha256=PORTABLE_MANIFEST_SHA)


def load_generator(variant, state_kind):
    with plain_checkpoint_load():
        return checkpoint_io.load_generator(variant, state_kind, manifest_sha256=PORTABLE_MANIFEST_SHA)


def portable_evidence():
    lineage.verify_hashes({str(ORIGINAL_SNAPSHOT): ORIGINAL_SNAPSHOT_SHA})
    data = checkpoint_io._manifest(PORTABLE_MANIFEST_SHA)
    paths = [Path(checkpoint_io.__file__), ROOT / 'test_four_otcfm_checkpoint_io.py',
             checkpoint_io.ROOT / 'manifest.json', ORIGINAL_SNAPSHOT]
    paths += [checkpoint_io.ROOT / entry['relative'] for entry in data['entries'].values()]
    evidence = {str(path): p.file_sha256(path) for path in paths}
    lineage.verify_hashes({str(checkpoint_io.ROOT / entry['relative']): entry['portable_sha256']
                           for entry in data['entries'].values()})
    return evidence


def checked_generate(model, noise):
    result = candidate.generate(model, noise)
    if not isinstance(result, dict) or result.get('steps') != 64 or result.get('nfe') != 128:
        raise ValueError('Expected declared Heun64 /128NFE sampler metadata.')
    for name in ('samples', 'terminal'):
        value = result[name]
        if (value.shape != (len(noise), 1, 28, 28) or value.device.type != 'cpu'
                or value.dtype != torch.float32 or value.requires_grad
                or not bool(torch.isfinite(value).all())):
            raise ValueError('Expected finite detached CPU float32 samples and raw terminal.')
    if not torch.equal(result['samples'], (result['terminal'].clamp(-1, 1) + 1) / 2):
        raise ValueError('Only final display mapping may clip the retained raw terminal.')
    return result


def validate_known_evidence(key, state_sha):
    completed = json.loads((KNOWN_OUTPUT / 'complete.json').read_text(encoding='utf-8'))
    report = json.loads((KNOWN_OUTPUT / 'metrics.json').read_text(encoding='utf-8'))
    if (completed.get('completed') is not True or completed.get('mode') != 'known'
            or completed.get('seed') != 730043 or completed.get('count') != COUNT
            or completed.get('states') != report.get('states')
            or set(report.get('states', {})) != set(KEYS) or report['states'][key] != state_sha
            or report.get('mode') != 'known' or report.get('seed') != 730043 or report.get('count') != COUNT
            or completed.get('portable_manifest_sha256') != PORTABLE_MANIFEST_SHA
            or report.get('portable_manifest_sha256') != PORTABLE_MANIFEST_SHA
            or completed.get('comparison_source_sha256') != p.file_sha256(Path(__file__))):
        raise ValueError('Completed development record does not match final selected field.')
    names = {'comparison.pt', 'metrics.json', 'selection_before_generation.json',
             'noise_before_generation.pt', 'samples_before_diagnostics.pt',
             *(f'{bank}_page{page}.png' for bank in (*KEYS, 'baseline') for page in (1, 2))}
    if ({Path(path).name for path in completed.get('files_sha256', {})} != names
            or any(Path(path).parent != KNOWN_OUTPUT for path in completed['files_sha256'])):
        raise ValueError('Require all five complete banks and their ten pages.')
    lineage.verify_hashes(completed['files_sha256'])
    return {**completed['files_sha256'],
            str(KNOWN_OUTPUT / 'complete.json'): p.file_sha256(KNOWN_OUTPUT / 'complete.json')}


def fresh_noise_after_selection(output, decision):
    saved = json.loads((output / 'selection_before_generation.json').read_text(encoding='utf-8'))
    if (saved != decision or saved['seed'] != FRESH_SEED or saved['count'] != COUNT
            or saved['selected_key'] not in KEYS or len(saved['selected_state_sha256']) != 64):
        raise ValueError('Identical durable final variant/state choice required before fresh noise.')
    return torch.randn((COUNT, 1, 28, 28), generator=torch.Generator().manual_seed(FRESH_SEED))


def validate_quality_gate(key, state_sha, reason):
    """Only an explicit completed visual review can authorize fresh sampling."""
    gate = json.loads(QUALITY_GATE.read_text(encoding='utf-8'))
    if (gate.get('review_completed') is not True or gate.get('approved_for_fresh_audit') is not True
            or gate.get('all100_per_state_reviewed') is not True
            or gate.get('all200_per_state_and_baseline_reviewed') is not True
            or gate.get('reviewed_generation_seeds') != [730041, 730043]
            or gate.get('selected_key') != key or gate.get('selected_state_sha256') != state_sha
            or gate.get('reason') != reason or not reason.strip()
            or gate.get('portable_manifest_sha256') != PORTABLE_MANIFEST_SHA
            or gate.get('known_completion_sha256') != p.file_sha256(KNOWN_OUTPUT / 'complete.json')):
        raise ValueError('Fresh audit requires an approved completed visual-review record for these exact weights.')
    expected = {candidate.OUTPUT / variant / name for variant in ('icfm', 'otcfm')
                for name in ('pilot.pt', 'freeze.json', 'final_raw_all100.png', 'final_ema_all100.png')}
    artifacts = gate.get('all100_artifacts_sha256', {})
    if {Path(path) for path in artifacts} != expected:
        raise ValueError('Visual-review gate must bind both caches and every RAW/EMA 100-image preview.')
    lineage.verify_hashes(artifacts)
    return {**artifacts, str(QUALITY_GATE): p.file_sha256(QUALITY_GATE)}


def run(mode, *, authorized=False, selected_key=None, reason='', expected_state_sha=''):
    if not authorized:
        raise RuntimeError('Explicit comparison authorization required.')
    if mode not in ('known', 'fresh'):
        raise ValueError('Choose known or fresh comparison.')
    if mode == 'fresh' and (selected_key not in KEYS or not reason.strip() or len(expected_state_sha) != 64):
        raise ValueError('Freeze final variant/state, reason and full state hash first.')
    output = KNOWN_OUTPUT if mode == 'known' else FRESH_OUTPUT
    if output.exists():
        raise FileExistsError('No overwriting or redrawing any exposed comparison: ' + str(output))
    if mode == 'fresh' and not (KNOWN_OUTPUT / 'complete.json').is_file():
        raise ValueError('All development banks must finish before a fresh audit.')
    if mode == 'fresh' and not QUALITY_GATE.is_file():
        raise ValueError('A durable completed visual-review gate must precede any fresh audit.')
    lineage._require_cuda_release(True)
    ready = lineage.prepare()
    lineage.verify_hashes({str(PLAN): PLAN_SHA, str(KNOWN_CACHE): KNOWN_SHA})
    paths = [Path(__file__), Path(candidate.__file__), ROOT / 'test_four_otcfm.py',
             ROOT / 'four_ot_assignment.py', ROOT / 'test_four_ot_assignment.py',
             PLAN, KNOWN_CACHE, Path(io_helpers.__file__), Path(q.__file__),
             Path(measures.__file__), Path(binary_checks.__file__)]
    paths += [candidate.OUTPUT / variant / name for variant in ('icfm', 'otcfm')
              for name in ('pilot.pt', 'freeze.json')]
    watched = {**ready['protected'], **{str(path): p.file_sha256(path) for path in paths},
               **portable_evidence()}
    before = lineage.rng_snapshot(cuda=True)
    with lineage.cpu_runtime(), lineage.isolated_rng():
        keys = KEYS if mode == 'known' else (selected_key,)
        models = {key: load_generator(*key.split('_')) for key in keys}
        states = {key: d._state_sha256(model.state_dict()) for key, model in models.items()}
        if mode == 'fresh' and states[selected_key] != expected_state_sha:
            raise ValueError('Current selected field differs from the predeclared final hash.')
        if mode == 'fresh':
            watched.update(validate_known_evidence(selected_key, states[selected_key]))
            watched.update(validate_quality_gate(selected_key, states[selected_key], reason))
        baseline = q.load_generator('residual', 'raw')
        baseline_state = d._state_sha256(baseline.state_dict())
        decision = {'candidate': 'paired_ICFM_OTCFM', 'mode': mode,
                    'purpose': 'Known DEVELOPMENT' if mode == 'known' else 'One frozen fresh audit',
                    'seed': 730043 if mode == 'known' else FRESH_SEED, 'count': COUNT,
                    'states': states, 'selected_key': selected_key if mode == 'fresh' else None,
                    'selected_state_sha256': states[selected_key] if mode == 'fresh' else None,
                    'reason_selected_before_draw': reason if mode == 'fresh' else 'All four fixed final fields; development only',
                    'updates_per_variant': 2400, 'baseline_state_sha256': baseline_state,
                    'sampling': 'Heun64,128NFE,t0 Gaussian to t1 image,no intermediate clipping',
                    'sampling_torch': str(torch.__version__), 'sampling_device': 'cpu',
                    'portable_manifest_sha256': PORTABLE_MANIFEST_SHA,
                    'comparison': 'Identical initial Gaussian tensors; different generators, not matched handwriting styles',
                    'official_test_examples_used': False, 'training_or_retuning_permitted': False,
                    'protected_inputs_sha256': watched}
        output.mkdir(exist_ok=False)
        io_helpers.write_json(output / 'selection_before_generation.json', decision)
        if mode == 'known':
            old = torch.load(KNOWN_CACHE, map_location='cpu', weights_only=True)
            if old['report']['audit_seed'] != 730043 or old['report']['baseline_state_sha256'] != baseline_state:
                raise ValueError('Wrong known baseline reference.')
            noise = old['generation_noise']
        else:
            noise = fresh_noise_after_selection(output, decision)
        with (output / 'noise_before_generation.pt').open('xb') as stream:
            torch.save(noise, stream)
        generated = {key: checked_generate(model, noise) for key, model in models.items()}
        banks = {key: result['samples'] for key, result in generated.items()}
        banks['baseline'] = p.generate(baseline, noise)
        # Preserve every terminal and rendered image before numerical diagnostics.
        payload = {'decision': decision, 'generation_noise': noise, 'generated': generated, 'banks': banks}
        with (output / 'samples_before_diagnostics.pt').open('xb') as stream:
            torch.save(payload, stream)
        if mode == 'known' and not torch.equal(banks['baseline'], old['banks']['baseline_gray']):
            raise AssertionError('B known replay differs; every generated bank was retained.')
        clean, _ = d.load_mnist(d.ROOT, 'train')
        training = clean[ready['inputs']['training_ids']]
        report = {**decision,
                  'input_sha256': d._tensor_sha256(noise),
                  'terminal_diagnostics': {key: {'min': float(value['terminal'].min()),
                       'max': float(value['terminal'].max()),
                       'outside_normalized_range_fraction': float((value['terminal'].abs() > 1).float().mean())}
                       for key, value in generated.items()},
                  'fragmentation': {key: measures.fragmentation(images) for key, images in banks.items()},
                  'diversity': {key: p.nearest_training(images, training) for key, images in banks.items()},
                  'thresholded_copying': {key: binary_checks.binary_copying(images.ge(.5).float(),
                         ready['inputs']['training_binary']) for key, images in banks.items()},
                  'visual_review': 'PENDING every output; no automatic promotion',
                  'warning': 'Regression loss/connectivity/unique pixels are not semantic accuracy or novelty proofs.'}
        for key, model in models.items():
            if d._state_sha256(model.state_dict()) != states[key]:
                raise AssertionError('Generation modified a frozen field; outputs retained.')
        if d._state_sha256(baseline.state_dict()) != baseline_state:
            raise AssertionError('Generation modified B; outputs retained.')
        lineage.verify_hashes(watched)
        with (output / 'comparison.pt').open('xb') as stream:
            torch.save({'report': report, 'generation_noise': noise, 'generated': generated, 'banks': banks}, stream)
        io_helpers.write_json(output / 'metrics.json', report)
        for start in (0, 100):
            for key, images in banks.items():
                note = ('KNOWN730043 / DEVELOPMENT, not fresh / ' if mode == 'known' else 'FRESH730044 / frozen choice / ')
                io_helpers.save_page(images[start:start + 100], output / f'{key}_page{start // 100 + 1}.png',
                           key.upper() + ' / native grayscale / all200 / fixed final2400', start + 1,
                           note + 'all outputs, original order; no rejected/replaced images')
    after = lineage.rng_snapshot(cuda=True)
    if not torch.equal(before['cpu'], after['cpu']) or len(before['cuda']) != len(after['cuda']) or any(
            not torch.equal(left, right) for left, right in zip(before['cuda'], after['cuda'], strict=True)):
        raise AssertionError('Comparison changed caller RNG; all evidence retained.')
    lineage.verify_hashes(watched)
    io_helpers.write_json(output / 'complete.json', {'completed': True, 'mode': mode,
             'seed': decision['seed'], 'count': COUNT, 'states': states,
             'comparison_source_sha256': p.file_sha256(Path(__file__)),
             'portable_manifest_sha256': PORTABLE_MANIFEST_SHA,
             'files_sha256': {str(path): p.file_sha256(path) for path in sorted(output.iterdir()) if path.is_file()}})
    print(mode.upper() + ' FLOW200 COMPARISON COMPLETE: ' + str(output), flush=True)
    print(json.dumps({'fragmentation_at05': {key: value['0.5']['flagged_count']
                      for key, value in report['fragmentation'].items()},
                      'unique_8bit': {key: value['unique_8bit_images'] for key, value in report['diversity'].items()}}, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('known', 'fresh'), required=True)
    parser.add_argument('--authorized', action='store_true')
    parser.add_argument('--selected', choices=KEYS)
    parser.add_argument('--reason', default='')
    parser.add_argument('--state-sha', default='')
    args = parser.parse_args()
    run(args.mode, authorized=args.authorized, selected_key=args.selected,
        reason=args.reason, expected_state_sha=args.state_sha)
