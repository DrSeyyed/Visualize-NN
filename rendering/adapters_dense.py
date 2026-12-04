"""Replay the trusted Episode 01 cache directly onto a native 4K scene."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import pickle
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from .native import SIZE, Draw4K, thicken_masks


def load_renderer(root: Path, episode: int = 1):
    if episode != 1:
        raise ValueError('The dense adapter is only for Episode 01.')
    folder = root / 'episode-01-mnist-from-scratch'
    notebook = folder / 'code' / 'visualize_mnist.ipynb'
    cache_path = folder / 'code' / 'verified_run.pkl'
    cells = {cell['id']: ''.join(cell['source']) for cell in json.loads(
        notebook.read_text(encoding='utf-8'))['cells'] if cell['cell_type'] == 'code'}
    ns = {'__name__': '__mnist_native_4k__'}
    for cell_id in ('cell-02', 'cell-06'):
        exec(compile(cells[cell_id], str(notebook) + '#' + cell_id, 'exec'), ns)
    # This pickle is a trusted locally generated run, never a downloaded file.
    with cache_path.open('rb') as stream:
        cached = pickle.load(stream)
    ns.update(cached)
    checkpoints = ns['checkpoints']
    assert len(checkpoints) == 2401 and ns['TOTAL_UPDATES'] == 2400
    for index, checkpoint in enumerate(checkpoints):
        assert checkpoint['step'] == index
        assert checkpoint['batch_size'] == 100 and checkpoint['images_seen'] == index * 100
    for last, saved in zip(checkpoints[-1]['weights'], cached['weights']):
        np.testing.assert_array_equal(last, saved)
    assert abs(ns['test_accuracy'] - .9296) < 1e-12
    exec(compile(cells['cell-09'], str(notebook) + '#cell-09', 'exec'), ns)
    if ns['NATIVE_RASTERIZER'] is None:
        raise RuntimeError('The native curve rasterizer is required for the 4K export.')
    ns['FRAME_SIZE'] = SIZE
    ns['CURVE_STEPS'] = np.linspace(0, 1, 33, dtype=np.float32)
    ns['CURVE_PROFILE'] = 4 * ns['CURVE_STEPS'] * (1 - ns['CURVE_STEPS'])
    groups = (ns['PIXEL_POS'], ns['H1_POS'], ns['H2_POS'], ns['OUT_POS'])
    ns['GAP_GEOMETRY'] = tuple(ns['gap_geometry'](np.asarray(left) * 2, np.asarray(right) * 2)
                               for left, right in zip(groups[:-1], groups[1:]))
    ns['GAP_BENDS'] = tuple(value * 2 for value in ns['GAP_BENDS'])
    original_font = ns['font']

    def font(size, bold, thread_id):
        return original_font((size + 1 if size <= 31 else size) * 2, bold, thread_id)

    ns['font'] = font
    ns['ImageDraw'] = SimpleNamespace(Draw=Draw4K)
    ns['_physical_draw'] = ImageDraw.Draw
    ns['_thicken_masks'] = thicken_masks
    ns['digit_patch'] = lambda pixels, size: Image.fromarray(
        np.clip(np.rint(pixels.reshape(28, 28) * 255), 0, 255).astype(np.uint8)
    ).convert('RGB').resize((round(size * 2), round(size * 2)), Image.Resampling.NEAREST)
    tree = ast.parse(cells['cell-09'])
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == 'draw_connections')
    connections = ast.get_source_segment(cells['cell-09'], node)
    replacements = {
        'strokes = [ImageDraw.Draw(mask) for mask in masks]':
            'strokes = [_physical_draw(mask) for mask in masks]',
        '(8, 27, 160)': '(10, 32, 160)',
        '(14, 51, 175)': '(20, 58, 175)',
        'width=1)': 'width=3)',
        '    for mask, colour in zip(masks, (MUTED, CYAN, CORAL)):':
            '    if native is not None:\n        masks = _thicken_masks(masks)\n'
            '    for mask, colour in zip(masks, (MUTED, CYAN, CORAL)):',
    }
    for old, new in replacements.items():
        assert old in connections, old
        connections = connections.replace(old, new)
    exec(compile(connections, 'dense-4k-connections', 'exec'), ns)
    scene = cells['cell-10']
    old = 'image.paste(digit_patch(pixels, size), (x, y))'
    assert scene.count(old) == 1
    scene = scene.replace(old, 'image.paste(digit_patch(pixels, size), (round(2*x), round(2*y)))')
    scene = scene.replace('VISUALIZE NN   /   MNIST', 'VISUALIZE NN  /  EPISODE 01  /  4K')
    assert 'EPISODE 01' in scene
    exec(compile(scene, 'dense-4k-scene', 'exec'), ns)
    chart = ns['draw_chart']

    def chart_with_validation(draw, box, title, observations, through, maximum, colour, formatter, **kwargs):
        chart(draw, box, title, observations, through, maximum, colour, formatter, **kwargs)
        if maximum == 1.:
            x0, y0, x1, y1 = box
            left, right, top, bottom = x0 + 30, x1 - 30, y0 + 59, y1 - 36
            for checkpoint in checkpoints:
                value = checkpoint.get('full_val_accuracy')
                if value is not None and checkpoint['step'] <= through:
                    x = left + (right - left) * checkpoint['step'] / 2400
                    y = bottom - (bottom - top) * value
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=ns['AMBER'])

    ns['draw_chart'] = chart_with_validation
    tree = ast.parse(cells['cell-16'])
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ('select_video_updates', 'make_film_frame')]
    exec(compile(ast.Module(body=functions, type_ignores=[]), 'dense-4k-film', 'exec'), ns)
    assert ns['select_video_updates'](np.array([c['step'] for c in checkpoints])) == list(range(1, 2401))

    def render(index):
        image = ns['make_film_frame'](index, None, None, 'Weight')
        ns['label'](Draw4K(image), (940, 1037), 'Gold dots: full validation / 6,000 images',
                    19, ns['AMBER'], anchor='ma')
        return image

    return {'render': render, 'checkpoints': checkpoints, 'cache_path': cache_path, 'workers': 3}
