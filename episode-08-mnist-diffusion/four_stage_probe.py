"""Fixed, two-network inference diagnostic; not a promoted generative model.

Use B raw2400 at t>=150 and Min-SNR raw2400 below150 to test whether the
weaker high-noise endpoint alone explains the reweighted model's failures.
No training, threshold search, sample filtering, or new noise banks.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

import diffusion as d
import pilot_fours as p
import four_quality_audit as q
import four_minsnr as m

SWITCH = 150
OUTPUT = d.ROOT / d.EPISODE / 'code/fours_stage_probe_v1'


class StageProbe(nn.Module):
    def __init__(self, coarse: nn.Module, fine: nn.Module) -> None:
        super().__init__()
        self.coarse, self.fine = coarse, fine

    def forward_features(self, x_t: torch.Tensor, times: torch.Tensor) -> dict:
        x_t = d._images(x_t)
        times = d._times(times, len(x_t))
        v = torch.empty_like(x_t)
        high = times >= SWITCH
        for mask, model in ((high, self.coarse), (~high, self.fine)):
            if bool(mask.any()):
                v[mask] = model.forward_features(x_t[mask], times[mask])['v_pred']
        alpha = d.SCHEDULE.extract(times, len(x_t))
        return {'v_pred': v, 'noise_pred': (1 - alpha).sqrt() * x_t + alpha.sqrt() * v}


def run(output: Path = OUTPUT) -> dict:
    output = output.resolve()
    if output != OUTPUT.resolve():
        raise ValueError('Only the declared stage diagnostic directory is permitted.')
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    coarse = q.load_generator('residual', 'raw')
    fine = m.load_generator('raw')
    probe = StageProbe(coarse, fine).eval().requires_grad_(False)
    watched = [Path(__file__), Path(d.__file__), Path(p.__file__), Path(q.__file__), Path(m.__file__),
               m.BASE / 'pilot.pt', m.OUTPUT / 'pilot.pt', m.OUTPUT / 'freeze.json']
    hashes = {str(path): p.file_sha256(path) for path in watched}
    before = d._state_sha256(probe.state_dict())
    rng = torch.get_rng_state().clone()
    decision = {'kind': 'fixed two-network diagnostic, not a promoted model',
                'coarse': 'B raw2400', 'fine': 'Min-SNR raw2400', 'switch': SWITCH,
                'coarse_condition': 't>=150', 'generation_seed': 730041,
                'generation_count': 100, 'ddim_steps': 32, 'optimizer_updates': 0,
                'official_test_loaded': False, 'reserved_audit_bank_drawn': False,
                'protected_input_sha256': hashes}
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'declaration.json').open('x', encoding='utf-8') as stream:
        json.dump(decision, stream, indent=2)
    noise = p.declared_noise()
    samples = p.generate(probe, noise)
    p.save_grid(samples, output / 'all100.png',
                'DIAGNOSTIC TWO NETWORKS / B t>=150, MINSNR t<150 / all100 / NOT PROMOTED')
    if not torch.equal(rng, torch.get_rng_state()) or d._state_sha256(probe.state_dict()) != before:
        raise AssertionError('Inference changed RNG or frozen weights.')
    if any(p.file_sha256(Path(path)) != value for path, value in hashes.items()):
        raise AssertionError('A protected input changed.')
    with (output / 'samples.pt').open('xb') as stream:
        torch.save({'report': decision, 'generation_noise': noise, 'samples': samples}, stream)
    print('FIXED STAGE DIAGNOSTIC COMPLETE: ' + str(output), flush=True)
    return decision


if __name__ == '__main__':
    run()
