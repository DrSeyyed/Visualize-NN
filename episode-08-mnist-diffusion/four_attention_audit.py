"""One fresh200 audit after choosing final2400 RAW/EMA on development images.

The reserved730043 bank is drawn only after persisting the state-selection
decision. Every output is retained. No training, filtering or official test data.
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
import four_attention_unet as candidate

AUDIT_SEED, AUDIT_COUNT = 730043, 200
OUTPUT = d.ROOT / d.EPISODE / 'code/fours_attention_unet_v1/unseen200'


def run(state_kind: str, reason: str, output: Path = OUTPUT) -> dict:
    if state_kind not in ('raw', 'ema') or not reason.strip():
        raise ValueError('Select RAW/EMA using the full development bank before this audit.')
    output = output.resolve()
    if output != OUTPUT.resolve():
        raise ValueError('Only the declared Attention U-Net unseen200 folder is permitted.')
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rng = torch.get_rng_state().clone()
    model = candidate.load_generator(state_kind)
    baseline = q.load_generator('residual', 'raw')
    folder = d.ROOT / d.EPISODE
    watched = [Path(__file__), Path(candidate.__file__), Path(d.__file__), Path(p.__file__),
               Path(q.__file__), Path(metrics.__file__), folder / 'four_residual.py',
               folder / 'four_optimized.py', candidate.OUTPUT / 'pilot.pt',
               candidate.OUTPUT / 'freeze.json', folder / 'code/fours_residual_v1/pilot.pt']
    hashes = {str(path): p.file_sha256(path) for path in watched}
    states = {'selected': d._state_sha256(model.state_dict()),
              'baseline': d._state_sha256(baseline.state_dict())}
    decision = {'candidate': 'four_attention_unet_v1', 'state_kind': state_kind,
                'final_update': 2400, 'reason_selected_before_audit': reason,
                'selected_state_sha256': states['selected'], 'baseline_state_sha256': states['baseline'],
                'audit_seed': AUDIT_SEED, 'audit_count': AUDIT_COUNT, 'ddim_steps': 32,
                'baseline': 'residual B raw2400 on identical noise',
                'parameter_count': sum(value.numel() for value in model.parameters()),
                'official_test_loaded': False, 'training_or_retuning_permitted': False,
                'protected_inputs_sha256': hashes}
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'selection_before_audit.json').open('x', encoding='utf-8') as stream:
        json.dump(decision, stream, indent=2, allow_nan=False)
    # Deliberately after the exclusive, persisted selection. No seed search.
    noise = q.audit_noise(AUDIT_SEED)
    selected = p.generate(model, noise)
    paired = p.generate(baseline, noise)
    clean, labels = d.load_mnist(d.ROOT, 'train')
    train_ids, val_ids = p.four_split_ids(labels)
    training, validation = clean[train_ids], clean[val_ids]
    for start in (0, 100):
        page = start // 100 + 1
        q.save_page(selected[start:start + 100], output / f'selected_page{page}.png',
                    f'ATTENTION U-NET / {state_kind.upper()} final2400 / all200 fresh noise',
                    start + 1, AUDIT_SEED)
        q.save_page(paired[start:start + 100], output / f'baseline_page{page}.png',
                    'RESIDUAL B / RAW final2400 / identical fresh noise', start + 1, AUDIT_SEED)
    report = {**decision, 'selected_diversity': p.nearest_training(selected, training),
              'baseline_diversity': p.nearest_training(paired, training),
              'fragmentation': {'selected': metrics.fragmentation(selected),
                                'baseline': metrics.fragmentation(paired),
                                'real_validation_fours': metrics.fragmentation(validation)},
              'visual_review': 'PENDING complete200 review; no filtering or replacements',
              'warning': 'Pixel distances, uniqueness and connectivity do not establish semantic quality or novelty.'}
    if not torch.equal(rng, torch.get_rng_state()):
        raise AssertionError('The audit changed global RNG state.')
    for name, network in (('selected', model), ('baseline', baseline)):
        if d._state_sha256(network.state_dict()) != states[name]:
            raise AssertionError('Inference changed frozen parameters.')
    if any(p.file_sha256(Path(path)) != value for path, value in hashes.items()):
        raise AssertionError('A protected audit input changed.')
    with (output / 'audit.pt').open('xb') as stream:
        torch.save({'report': report, 'generation_noise': noise,
                    'selected_samples': selected, 'baseline_samples': paired}, stream)
    with (output / 'metrics.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print('ATTENTION U-NET / FRESH200 AUDIT COMPLETE: ' + str(output), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', choices=('raw', 'ema'), required=True)
    parser.add_argument('--reason', required=True)
    args = parser.parse_args()
    run(args.state, args.reason)
