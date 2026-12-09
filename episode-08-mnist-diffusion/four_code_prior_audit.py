"""Fresh200 audit only after whole-development-bank RAW/EMA selection.

Persist the final-state choice before drawing seed730043. No optimizer, fitting,
seed rejection, image cleanup or official test images. The same Gaussian bank
also feeds residual B, but indices do not imply matched handwriting semantics.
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
import four_code_prior as candidate

AUDIT_SEED, AUDIT_COUNT = 730043, 200
OUTPUT = d.ROOT / d.EPISODE / 'code/fours_code_prior_v1/unseen200'


def run(state_kind: str, reason: str, output: Path = OUTPUT) -> dict:
    if state_kind not in ('raw', 'ema') or not reason.strip():
        raise ValueError('Select final RAW/EMA from all development outputs first.')
    output = output.resolve()
    if output != OUTPUT.resolve():
        raise ValueError('Only the declared code-prior unseen200 folder is permitted.')
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rng = torch.get_rng_state().clone()
    selected = candidate.load_generator(state_kind)
    baseline = q.load_generator('residual', 'raw')
    ready = candidate.prepare()  # Original training/validation archives only.
    watched = [Path(__file__), Path(candidate.__file__), Path(d.__file__),
               Path(p.__file__), Path(q.__file__), Path(metrics.__file__),
               candidate.OUTPUT / 'pilot.pt', candidate.OUTPUT / 'freeze.json',
               candidate.CODEC_SOURCE, candidate.CODEC_CACHE,
               d.ROOT / d.EPISODE / 'code/fours_residual_v1/pilot.pt']
    hashes = {str(path): p.file_sha256(path) for path in watched}
    states = {'prior': d._state_sha256(selected.prior.state_dict()),
              'codec': d._state_sha256(selected.codec.state_dict()),
              'baseline': d._state_sha256(baseline.state_dict())}
    decision = {'candidate': 'four_code_prior_v1', 'state_kind': state_kind,
                'final_update': 2400, 'reason_selected_before_audit': reason,
                'selected_state_sha256': states['prior'], 'codec_state_sha256': states['codec'],
                'baseline_state_sha256': states['baseline'],
                'audit_seed': AUDIT_SEED, 'audit_count': AUDIT_COUNT,
                'prior_parameters': sum(value.numel() for value in selected.prior.parameters()),
                'frozen_pretrained_codec_parameters': sum(value.numel() for value in selected.codec.parameters()),
                'sampling': 'BOS-only;49 normal-CDF uniforms from first49 Gaussian values;categorical T1;no filtering',
                'baseline': 'residual B raw2400 DDIM32 on same Gaussian bank;not same-style pairing',
                'official_test_images_loaded': False, 'training_or_retuning_permitted': False,
                'protected_inputs_sha256': hashes}
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'selection_before_audit.json').open('x', encoding='utf-8') as stream:
        json.dump(decision, stream, indent=2, allow_nan=False)
    # Intentionally after persisted choice. No earlier draw of this fresh bank.
    noise = q.audit_noise(AUDIT_SEED)
    actual = selected.generate(noise)
    paired = p.generate(baseline, noise)
    for start in (0, 100):
        page = start // 100 + 1
        q.save_page(actual['samples'][start:start + 100], output / f'selected_page{page}.png',
                    f'CODE PRIOR {state_kind.upper()} / own pretrained VQ decoder / all200', start + 1, AUDIT_SEED)
        q.save_page(paired[start:start + 100], output / f'baseline_page{page}.png',
                    'RESIDUAL B RAW / same fresh Gaussian bank / all200', start + 1, AUDIT_SEED)
    clean, labels = d.load_mnist(d.ROOT, 'train')
    train_ids, val_ids = p.four_split_ids(labels)
    training, validation = clean[train_ids], clean[val_ids]
    report = {**decision,
              'selected_diversity': p.nearest_training(actual['samples'], training),
              'selected_code_copying': candidate.code_copying(actual['codes'], ready['inputs']['training_codes'], train_ids),
              'baseline_diversity': p.nearest_training(paired, training),
              'fragmentation': {'selected': metrics.fragmentation(actual['samples']),
                                'baseline': metrics.fragmentation(paired),
                                'real_validation_fours': metrics.fragmentation(validation)},
              'visual_review': 'PENDING complete200 review;all outputs retained',
              'warning': 'Uniqueness,pixel distance,connectivity and code matches do not establish semantic quality or general novelty.'}
    if not torch.equal(rng, torch.get_rng_state()):
        raise AssertionError('Audit changed global RNG state.')
    for name, network in (('prior', selected.prior), ('codec', selected.codec), ('baseline', baseline)):
        if d._state_sha256(network.state_dict()) != states[name]:
            raise AssertionError('Inference changed frozen parameters.')
    if any(p.file_sha256(Path(path)) != value for path, value in hashes.items()):
        raise AssertionError('A protected input changed.')
    with (output / 'audit.pt').open('xb') as stream:
        torch.save({'report': report, 'generation_noise': noise, 'generation_uniforms': actual['uniforms'],
                    'selected_codes': actual['codes'], 'selected_samples': actual['samples'],
                    'baseline_samples': paired}, stream)
    with (output / 'metrics.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print('CODE PRIOR / FRESH200 AUDIT COMPLETE: ' + str(output), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', choices=('raw', 'ema'), required=True)
    parser.add_argument('--reason', required=True)
    args = parser.parse_args()
    run(args.state, args.reason)
