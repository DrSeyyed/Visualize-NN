"""Scale vector coordinates before rasterization, not finished video frames."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from PIL import ImageDraw

SIZE = (3840, 2160)
SCALE = 2


def coordinates(values):
    if isinstance(values, (int, float, np.number)):
        return float(values) * SCALE
    return tuple(coordinates(value) for value in values)


class Draw4K:
    def __init__(self, image):
        assert image.size == SIZE
        self.draw = ImageDraw.Draw(image)

    @staticmethod
    def options(kwargs):
        result = dict(kwargs)
        for key in ('width', 'stroke_width'):
            if key in result:
                result[key] = round(result[key] * SCALE)
        return result

    def text(self, xy, text, **kwargs):
        self.draw.text(coordinates(xy), text, **self.options(kwargs))

    def textbbox(self, xy, text, **kwargs):
        bounds = self.draw.textbbox(coordinates(xy), text, **self.options(kwargs))
        return tuple(value / SCALE for value in bounds)

    def line(self, xy, **kwargs):
        kwargs.setdefault('width', 1)
        self.draw.line(coordinates(xy), **self.options(kwargs))

    def ellipse(self, xy, **kwargs):
        self.draw.ellipse(coordinates(xy), **self.options(kwargs))

    def rectangle(self, xy, **kwargs):
        self.draw.rectangle(coordinates(xy), **self.options(kwargs))

    def rounded_rectangle(self, xy, radius=0, **kwargs):
        self.draw.rounded_rectangle(coordinates(xy), radius=radius * SCALE, **self.options(kwargs))

    def polygon(self, xy, **kwargs):
        self.draw.polygon(coordinates(xy), **self.options(kwargs))

    def arc(self, xy, start, end, **kwargs):
        kwargs.setdefault('width', 1)
        self.draw.arc(coordinates(xy), start, end, **self.options(kwargs))


def thicken_masks(masks):
    """Three-native-pixel strokes, with no 1080p intermediate mask."""
    grown = masks.copy()
    np.maximum(grown[:, 1:, :], masks[:, :-1, :], out=grown[:, 1:, :])
    np.maximum(grown[:, :-1, :], masks[:, 1:, :], out=grown[:, :-1, :])
    np.maximum(grown[:, :, 1:], masks[:, :, :-1], out=grown[:, :, 1:])
    np.maximum(grown[:, :, :-1], masks[:, :, 1:], out=grown[:, :, :-1])
    return grown


def install_scene_scale(module):
    original_font = module.font

    def font(size, bold=False):
        return original_font((size + 1 if size <= 31 else size) * SCALE, bold)

    module.FRAME_SIZE = SIZE
    module.ImageDraw = SimpleNamespace(Draw=Draw4K)
    module.font = font
