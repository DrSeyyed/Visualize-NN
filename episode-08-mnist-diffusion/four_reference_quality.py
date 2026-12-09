"""Unselected held-out handwriting reference; no model or sampling bank.

Shows the first100 fours in the unchanged seed42 validation order in grayscale
and thresholded form. Never requests the official test archive or trains.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

import diffusion as d
import pilot_fours as p
import four_long_audit as a

OUTPUT = d.ROOT / d.EPISODE / 'code/fours_real_reference_v1'


def save_reference(images: torch.Tensor, ids: torch.Tensor, path: Path, binary: bool) -> None:
    if path.exists():
        raise FileExistsError(path)
    if tuple(images.shape) != (100, 1, 28, 28) or tuple(ids.shape) != (100,):
        raise ValueError('Reference must contain all first100 held-out fours.')
    image = Image.new('RGB', (1120, 1424), '#111827')
    draw = ImageDraw.Draw(image)
    draw.text((10, 10), 'REAL held-out fours / ' + ('binary pixels>=0.5' if binary else 'original grayscale'), fill='white')
    draw.text((10, 26), 'First100 in original validation order; not generated, not selected; source MNIST IDs labelled', fill='white')
    for index, (pixels, source_id) in enumerate(zip(images[:, 0], ids.tolist())):
        x, y = index % 10 * 112, index // 10 * 138 + 44
        draw.text((x + 2, y + 1), f'{index + 1} ID{source_id}', fill='white')
        values = pixels.ge(.5).float() if binary else pixels
        patch = Image.fromarray(values.mul(255).round().clamp(0, 255).byte().numpy())
        image.paste(patch.resize((112, 112), Image.Resampling.NEAREST), (x, y + 20))
    image.save(path)
    image.close()


def run() -> dict:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    torch.set_num_threads(4)
    rng = torch.get_rng_state().clone()
    clean, labels = d.load_mnist(d.ROOT, 'train')
    train_ids, validation_ids = p.four_split_ids(labels)
    gray = clean[validation_ids]
    binary = gray.ge(.5).float()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    save_reference(gray[:100], validation_ids[:100], OUTPUT / 'gray_first100.png', False)
    save_reference(gray[:100], validation_ids[:100], OUTPUT / 'binary_first100.png', True)
    report = {'selection': 'First100 original validation fours; all565 used for connectivity diagnostics',
              'training_count': len(train_ids), 'validation_count': len(validation_ids),
              'reference_source_ids': validation_ids[:100].tolist(),
              'validation_ids_sha256': d._tensor_sha256(validation_ids),
              'grayscale_sha256': d._tensor_sha256(gray), 'binary_sha256': d._tensor_sha256(binary),
              'threshold': .5, 'official_test_loaded': False, 'generative_model_used': False,
              'generation_or_reserved_noise_drawn': False,
              'gray_fragmentation': a.fragmentation(gray), 'binary_fragmentation': a.fragmentation(binary),
              'interpretation': 'Real handwriting reference, not a sample-quality score or excuse for generated artifacts.'}
    if not torch.equal(rng, torch.get_rng_state()):
        raise AssertionError('Reference inspection changed global RNG.')
    with (OUTPUT / 'metrics.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({key: report[key] for key in ('training_count', 'validation_count', 'official_test_loaded')}, indent=2))
    return report


if __name__ == '__main__':
    run()
