"""Additional DEVELOPMENT comparison on already-seen reference seed730042.

Not an unseen audit. No weight updates, no selected examples and no new bank.
Both patch states and the frozen B baseline use the same stored200 noise inputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

import diffusion as d
import pilot_fours as p
import four_quality_audit as q
import four_long_audit as measures
import four_pixelcnn_audit as binary_checks
import four_patch_transformer_cuda as candidate

OUTPUT = candidate.OUTPUT / 'reference730042_200'
REFERENCE = d.ROOT / d.EPISODE / 'code/fours_residual_v1/unseen200/audit.pt'
REFERENCE_SHA = '1b753ef2678abd486d668e84d6b03f9772294f3155a4d78579c5602c157f3580'


def save_page(samples: torch.Tensor, path: Path, title: str, first: int) -> None:
    if path.exists():
        raise FileExistsError(path)
    if samples.shape != (100, 1, 28, 28):
        raise ValueError('Exactly100 unselected ordered outputs per page.')
    image = Image.new('RGB', (1120, 1424), '#111827')
    draw = ImageDraw.Draw(image)
    draw.text((10, 10), title, fill='white')
    draw.text((10, 26), 'KNOWN reference730042 / not unseen / all200 original order / no rejected or replaced outputs', fill='white')
    for index, sample in enumerate(samples[:, 0]):
        x, y = index % 10 * 112, index // 10 * 138 + 44
        draw.text((x + 4, y + 1), str(first + index), fill='white')
        pixels = sample.mul(255).round().clamp(0, 255).byte().numpy()
        image.paste(Image.fromarray(pixels).resize((112, 112), Image.Resampling.NEAREST), (x, y + 20))
    image.save(path)
    image.close()


def run() -> dict:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    candidate._require_cuda_release(True)  # Declare the same runtime before CUDA RNG protection.
    if p.file_sha256(REFERENCE) != REFERENCE_SHA:
        raise ValueError('Known historical reference changed.')
    old = torch.load(REFERENCE, map_location='cpu', weights_only=True)
    if (old['report']['audit_seed'] != 730042 or old['report']['candidate'] != 'residual'
            or old['report']['state_kind'] != 'raw' or old['generation_noise'].shape != (200, 1, 28, 28)):
        raise ValueError('Expected the previously inspected B200 reference, not a fresh noise draw.')
    noise = old['generation_noise']
    watched = [Path(__file__), Path(candidate.__file__), Path(q.__file__), REFERENCE,
               candidate.OUTPUT / 'pilot.pt', candidate.OUTPUT / 'freeze.json']
    hashes = {str(path): p.file_sha256(path) for path in watched}
    before = candidate.rng_snapshot(cuda=True)
    with candidate.cpu_runtime(), candidate.isolated_rng():
        ready = candidate.prepare()
        baseline = q.load_generator('residual', 'raw')
        baseline_state = d._state_sha256(baseline.state_dict())
        paired = p.generate(baseline, noise)
        banks = {'baseline_gray': paired, 'baseline_binary': paired.ge(.5).float()}
        generated, replay = {}, {}
        model_states = {}
        for kind in ('raw', 'ema'):
            model = candidate.load_generator(kind)
            model_states[kind] = d._state_sha256(model.state_dict())
            generated[kind] = candidate.generate(model, noise)
            replay[kind] = candidate.verify_full_replay(model, generated[kind])
            banks[kind] = generated[kind]['samples']
            if d._state_sha256(model.state_dict()) != model_states[kind]:
                raise AssertionError('Development inference changed model weights.')
        if d._state_sha256(baseline.state_dict()) != baseline_state:
            raise AssertionError('Development inference changed baseline weights.')
        OUTPUT.mkdir(exist_ok=False)
        for start in (0, 100):
            page = start // 100 + 1
            for name, images in banks.items():
                save_page(images[start:start + 100], OUTPUT / f'{name}_page{page}.png',
                          name.upper() + ' / fixed final2400 / known-reference DEVELOPMENT / all200', start + 1)
        report = {'purpose': 'Additional development comparison, NOT unseen/independent audit',
                  'known_seed': 730042, 'count': 200, 'new_noise_bank_drawn': False,
                  'reserved730043_used': False, 'official_test_examples_used': False,
                  'weights_updated': False, 'states': model_states, 'baseline_state': baseline_state,
                  'sampling_torch': str(torch.__version__), 'sampling_device': 'cpu',
                  'comparison': 'Same Gaussian tensors, different generators; indices do not imply matched handwriting styles.',
                  'input_sha256': d._tensor_sha256(noise), 'protected_inputs_sha256': hashes,
                  'full_teacher_replay': replay,
                  'fragmentation': {name: measures.fragmentation(images) for name, images in banks.items()},
                  'real_binary_validation_fragmentation': measures.fragmentation(ready['inputs']['validation_binary']),
                  'binary_copying': {name: binary_checks.binary_copying(banks[name], ready['inputs']['training_binary'])
                                     for name in ('raw', 'ema', 'baseline_binary')},
                  'visual_review': 'PENDING every output; no production promotion implied',
                  'warning': 'Connectivity, pixel distances and exact matches do not establish semantic quality or general novelty.'}
        candidate.verify_hashes(ready['protected'])
        with (OUTPUT / 'comparison.pt').open('xb') as stream:
            torch.save({'report': report, 'generation_noise': noise, 'banks': banks,
                        'raw_generated': generated['raw'], 'ema_generated': generated['ema']}, stream)
        with (OUTPUT / 'metrics.json').open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    after = candidate.rng_snapshot(cuda=True)
    if not torch.equal(before['cpu'], after['cpu']) or any(not torch.equal(left, right)
            for left, right in zip(before['cuda'], after['cuda'], strict=True)):
        raise AssertionError('Reference comparison changed caller RNG.')
    if any(p.file_sha256(Path(path)) != value for path, value in hashes.items()):
        raise AssertionError('A protected reference input changed.')
    if any(value['differing_decisions'] for value in replay.values()):
        raise AssertionError('Replay failed; every output and diagnostic was retained.')
    print('KNOWN REFERENCE200 DEVELOPMENT COMPARISON COMPLETE: ' + str(OUTPUT), flush=True)
    return report


if __name__ == '__main__':
    run()
