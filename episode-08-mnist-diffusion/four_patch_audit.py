"""One frozen final-2400 patch model audit; no fitting or sample selection.

The previously unused seed730043 is drawn ONLY after a durable selection record.
All outputs, including failed categorical replays, are retained before failure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import diffusion as d
import pilot_fours as p
import four_quality_audit as q
import four_long_audit as measures
import four_pixelcnn_audit as binary_checks
import four_patch_transformer_cuda as candidate

OUTPUT = candidate.OUTPUT / 'fresh730043_200'
AUDIT_SEED, COUNT = 730043, 200
STATE_KIND = 'raw'
STATE_SHA = 'b093075fdb2f2bd6e54fdba91afc9df95619e15ac98a231fb7e95d0f0f40a739'
PILOT_SHA = '1738bd8bb3ed1c0dd853d105b3f08c7bdb1d47780ed1f2c9fbf04603af270dc9'
REASON = (
    'Selected final2400 RAW before fresh730043 draw. Known100 did not establish '
    'a win over residual B. On already-seen reference730042 all200, both patch '
    'states reduced fragmentation from binary B18/200 to5/200 and looked more '
    'coherent overall; RAW had a small visual preference over EMA and lower '
    'validation CE (.282876853 vs .283230577 nats/patch). Some malformed/7/C-like '
    'outputs remain. This freezes a promising hypothesis for one independent '
    'audit, not a claim of production quality or uniform superiority.'
)


def write_json(path: Path, value: dict) -> None:
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def rng_equal(left: dict, right: dict) -> bool:
    return (torch.equal(left['cpu'], right['cpu']) and
            len(left['cuda']) == len(right['cuda']) and
            all(torch.equal(a, b) for a, b in zip(left['cuda'], right['cuda'], strict=True)))


def draw_after_selection(output: Path, decision: dict) -> torch.Tensor:
    """The single allowed fresh-bank draw is guarded by the persisted freeze."""
    recorded = json.loads((output / 'selection_before_audit.json').read_text(encoding='utf-8'))
    if recorded != decision or decision['audit_seed'] != AUDIT_SEED:
        raise ValueError('Selection must match durable pre-draw record.')
    if decision['selected_state_sha256'] != STATE_SHA or decision['state_kind'] != STATE_KIND:
        raise ValueError('No changing final state after development selection.')
    return q.audit_noise(AUDIT_SEED)


def run(*, authorized: bool = False) -> dict:
    if not authorized:
        raise RuntimeError('Explicit frozen-audit authorization required.')
    if OUTPUT.exists():
        raise FileExistsError('Never redraw/reuse an exposed audit bank: ' + str(OUTPUT))
    candidate._require_cuda_release(True)
    ready = candidate.prepare()
    candidate.verify_hashes({str(candidate.OUTPUT / 'pilot.pt'): PILOT_SHA})
    watched = {**ready['protected'], **{str(path): p.file_sha256(path) for path in
               (Path(__file__), Path(q.__file__), Path(measures.__file__),
                Path(binary_checks.__file__), candidate.OUTPUT / 'pilot.pt',
                candidate.OUTPUT / 'freeze.json',
                candidate.OUTPUT / 'reference730042_200/metrics.json')}}
    before = candidate.rng_snapshot(cuda=True)
    with candidate.cpu_runtime(), candidate.isolated_rng():
        model = candidate.load_generator(STATE_KIND)
        baseline = q.load_generator('residual', 'raw')
        state = d._state_sha256(model.state_dict())
        baseline_state = d._state_sha256(baseline.state_dict())
        if state != STATE_SHA:
            raise ValueError('Selected final2400 RAW weights changed.')
        decision = {
            'candidate': 'lossless_2x2_patch_transformer', 'state_kind': STATE_KIND,
            'selected_state_sha256': state, 'baseline': 'residual B final2400 RAW DDIM32',
            'baseline_state_sha256': baseline_state, 'reason_selected_before_audit': REASON,
            'audit_seed': AUDIT_SEED, 'count': COUNT, 'updates': 2400,
            'sampling_torch': str(torch.__version__), 'sampling_device': 'cpu',
            'sampler': '196 categorical patches; exact inverse CDF; temperature1; no truncation',
            'training_or_retuning_permitted': False, 'official_test_examples_used': False,
            'protected_inputs_sha256': watched,
            'comparison': 'Same Gaussian tensors; different generators, not matched handwriting styles.',
            'candidate_format': 'Native binary images; also compare B thresholded .5, not just gray B.'}
        OUTPUT.mkdir(exist_ok=False)
        write_json(OUTPUT / 'selection_before_audit.json', decision)
        noise = draw_after_selection(OUTPUT, decision)
        if noise.shape != (COUNT, 1, 28, 28) or noise.device.type != 'cpu':
            raise ValueError('Wrong fresh audit noise bank.')
        with (OUTPUT / 'noise_before_generation.pt').open('xb') as stream:
            torch.save(noise, stream)
        generated = candidate.generate(model, noise)
        paired = p.generate(baseline, noise)
        banks = {'selected': generated['samples'], 'baseline_gray': paired,
                 'baseline_binary': paired.ge(.5).float()}
        # Preserve every output before calculating replay/quality diagnostics.
        with (OUTPUT / 'samples_before_verification.pt').open('xb') as stream:
            torch.save({'decision': decision, 'generation_noise': noise,
                        'generated': generated, 'banks': banks}, stream)
        replay = candidate.verify_full_replay(model, generated)
        report = {**decision, 'input_sha256': d._tensor_sha256(noise),
                  'full_teacher_replay': replay,
                  'fragmentation': {name: measures.fragmentation(images) for name, images in banks.items()},
                  'real_binary_validation_fragmentation': measures.fragmentation(ready['inputs']['validation_binary']),
                  'binary_copying': {name: binary_checks.binary_copying(banks[name], ready['inputs']['training_binary'])
                                     for name in ('selected', 'baseline_binary')},
                  'visual_review': 'PENDING all200; no automatic production promotion',
                  'warning': 'Connectivity and exact pixel uniqueness do not prove semantic quality or novelty.'}
        if (d._state_sha256(model.state_dict()) != state or
                d._state_sha256(baseline.state_dict()) != baseline_state):
            raise AssertionError('Inference modified frozen model weights; outputs retained.')
        candidate.verify_hashes(watched)
        with (OUTPUT / 'audit.pt').open('xb') as stream:
            torch.save({'report': report, 'generation_noise': noise,
                        'generated': generated, 'banks': banks}, stream)
        write_json(OUTPUT / 'metrics.json', report)
        for start in (0, 100):
            page = start // 100 + 1
            for name, images in banks.items():
                q.save_page(images[start:start + 100], OUTPUT / f'{name}_page{page}.png',
                            name.upper() + ' / frozen final2400 / all200 / no selection', start + 1, AUDIT_SEED)
    if not rng_equal(before, candidate.rng_snapshot(cuda=True)):
        raise AssertionError('Audit changed caller RNG; outputs retained.')
    candidate.verify_hashes(watched)
    if replay['differing_decisions']:
        raise AssertionError('Full teacher replay failed; every output/diagnostic retained.')
    print('FRESH200 AUDIT COMPLETE: ' + str(OUTPUT), flush=True)
    print(json.dumps({'replay': replay, 'fragmentation': report['fragmentation'],
                      'binary_copying': report['binary_copying']}, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-authorized', action='store_true')
    run(authorized=parser.parse_args().audit_authorized)
