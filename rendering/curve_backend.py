"""Reusable native C polyline rasterizer, independent of ignored replay files.

The C implementation and eight-argument ABI are retained from this project's
Episode 02--05 replay rasterizers (``code/*_replay.py``). Curves are rasterized
with max-alpha Bresenham strokes into three sign planes. Compilation writes
only to an OS temporary directory. Importing this module does not compile.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


CURVE_RASTERIZER_SOURCE = r"""
#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static void stroke(uint8_t *mask, int width, int height,
                   int x, int y, int x1, int y1, uint8_t alpha) {
    int dx = x1 > x ? x1 - x : x - x1;
    int dy = y1 > y ? y - y1 : y1 - y;
    int sx = x < x1 ? 1 : -1;
    int sy = y < y1 ? 1 : -1;
    int error = dx + dy;
    for (;;) {
        if ((unsigned)x < (unsigned)width && (unsigned)y < (unsigned)height) {
            uint8_t *pixel = mask + (size_t)y * width + x;
            if (*pixel < alpha) *pixel = alpha;
        }
        if (x == x1 && y == y1) break;
        int twice_error = 2 * error;
        if (twice_error >= dy) { error += dy; x += sx; }
        if (twice_error <= dx) { error += dx; y += sy; }
    }
}

EXPORT void draw_curves(uint8_t *masks, int width, int height,
                        const int32_t *paths, const uint8_t *styles,
                        const uint8_t *alphas, int count, int vertices) {
    const size_t plane = (size_t)width * height;
    for (int i = 0; i < count; ++i) {
        if (styles[i] >= 3) continue;
        uint8_t *mask = masks + plane * styles[i];
        const int32_t *p = paths + (size_t)i * vertices * 2;
        for (int j = 1; j < vertices; ++j, p += 2) {
            stroke(mask, width, height, p[0], p[1], p[2], p[3], alphas[i]);
        }
    }
}
"""


class CurveRasterizer:
    """Checked Python boundary for the project's native curve ABI.

    Keep the DLL and its temporary build directory alive together, including
    on Windows where a loaded DLL cannot be removed during process lifetime.
    There is intentionally no Python or low-resolution raster fallback.
    """

    def __init__(self):
        compiler = next((path for name in ("gcc", "clang", "cc")
                         if (path := shutil.which(name))), None)
        if compiler is None:
            raise RuntimeError("Native curves require a C compiler (gcc, clang, or cc).")
        self.work = tempfile.TemporaryDirectory(prefix="visualize-nn-native-curves-",
                                                 ignore_cleanup_errors=True)
        directory = Path(self.work.name)
        source = directory / "curves.c"
        suffix = ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
        library = directory / ("curves" + suffix)
        source.write_text(CURVE_RASTERIZER_SOURCE, encoding="ascii")
        flags = ["-shared"] if os.name == "nt" else ["-shared", "-fPIC"]
        if sys.platform == "darwin":
            flags = ["-dynamiclib", "-fPIC"]
        try:
            subprocess.run([compiler, "-O3", "-std=c99", *flags, str(source), "-o", str(library)],
                           check=True, capture_output=True, timeout=30)
            self.library = ctypes.CDLL(str(library))
            self.native = self.library.draw_curves
        except (OSError, AttributeError, subprocess.SubprocessError) as error:
            self.work.cleanup()
            detail = getattr(error, "stderr", b"") or b""
            if isinstance(detail, bytes):
                detail = detail.decode("utf-8", errors="replace")
            raise RuntimeError(f"Native C curve rasterizer could not be built: {detail}") from error
        u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
        i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        self.native.argtypes = (u8, ctypes.c_int, ctypes.c_int, i32, u8, u8,
                               ctypes.c_int, ctypes.c_int)
        self.native.restype = None

    def __call__(self, masks, width, height, paths, styles, alphas, count, vertices):
        for name, value, lower in (("width", width, 1), ("height", height, 1),
                                   ("count", count, 0), ("vertices", vertices, 2)):
            if type(value) is not int or not lower <= value <= 2**30:
                raise ValueError(f"Invalid native curve {name}.")
        for name, array, dtype, shape in (
            ("masks", masks, np.uint8, (3, height, width)),
            ("paths", paths, np.int32, (count, vertices * 2)),
            ("styles", styles, np.uint8, (count,)),
            ("alphas", alphas, np.uint8, (count,)),
        ):
            if not isinstance(array, np.ndarray) or array.dtype != dtype:
                raise TypeError(f"Native {name} requires {np.dtype(dtype)} arrays.")
            if array.shape != shape or not array.flags.c_contiguous:
                raise ValueError(f"Invalid native {name} buffer shape or strides.")
        if not masks.flags.writeable or bool(np.any(styles >= 3)):
            raise ValueError("Native masks must be writable and styles must be 0, 1, or 2.")
        # Prevent C integer overflow or effectively unbounded offscreen strokes.
        # The generous limit still permits clipping paths beyond any 4K edge.
        if paths.size and (int(paths.min()) < -1_000_000 or int(paths.max()) > 1_000_000):
            raise ValueError("Native curve coordinates exceed the rasterizer range.")
        self.native(masks, width, height, paths, styles, alphas, count, vertices)


@lru_cache(maxsize=1)
def load_curve_rasterizer() -> CurveRasterizer:
    """Compile once on first use; subsequent adapters share the native code."""
    return CurveRasterizer()
