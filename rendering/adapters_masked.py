"""Native Episode 08 replay of an immutable masked categorical recording.

The producer owns ``code/masked_film_v1/recording.json`` and its three required
artifacts. Version 1 stores a contiguous state_dict-insertion-order layout of
864,480 float32 values, 2,401 exact RAW states (initial state plus every update),
per-state SHA256s, and artifact/source/protected-file SHA256s. ``metrics.npz``
contains batch_ce, monitor_ce, full_validation_ce and probe_indices; only batch
zero and non-checkpoint full-validation entries are NaN. ``reveal_stages.npy``
contains CPU generate snapshots at 0/16/32/48/64 for each state's prescribed
known-noise row, not an animation interpolated between sampled images.

No model import, inference, training, GPU, download, or persistent write occurs
here. The 8,192 curves represent head.weight only. The separate complete atlas
places every recorded coefficient, including biases and norms, in one native
pixel, in the manifest's order, followed by 480 neutral padding pixels.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import native
from .native import Draw4K, SCALE, SIZE


STATE_COUNT, PARAMETER_COUNT, UPDATES = 2401, 864480, 2400
HEAD_SHAPE, HEAD_COUNT = (64, 128), 8192
REVEAL_STEPS = (0, 16, 32, 48, 64)
NOISE_HOLD_FRAMES, NOISE_ROWS = 24, 100
FILM_STANDARD = {"batch_size": 100, "fps": 24, "seconds": 100,
                 "updates": 2400, "checkpoint_every_updates": 1}
HEAD_SCALE, ATLAS_SCALE, EMA_ALPHA = .25, .15, .04
ATLAS_WIDTH, ATLAS_HEIGHT = 960, 901
ATLAS_ORIGIN = (2812, 1166)  # Native pixels: never pass this through Draw4K.
ATLAS_PADDING = ATLAS_WIDTH * ATLAS_HEIGHT - PARAMETER_COUNT
BG, PANEL, BORDER = "#0b101b", "#131c2c", "#29364b"
INK, MUTED = "#f0f4ff", "#a9b9d5"
CYAN, CORAL, VIOLET, GOLD = "#5eead4", "#ff827b", "#bdabff", "#ffc77e"
ZERO_COLOUR, PADDING_COLOUR, MASK_COLOUR = "#26344a", "#18202d", "#51466e"
_SHA = re.compile(r"[0-9a-f]{64}\Z")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _state_sha256(row, layout):
    """Producer's named-state hash: sorted names, then each tensor's C bytes."""
    digest = hashlib.sha256()
    for entry in sorted(layout, key=lambda item: item["name"]):
        digest.update(entry["name"].encode())
        digest.update(memoryview(row[entry["start"]:entry["stop"]]))
    return digest.hexdigest()


def _index(value, *, lower=0, upper=UPDATES):
    if isinstance(value, (bool, np.bool_)):
        raise IndexError("Choose an integer recorded state index.")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise IndexError("Choose an integer recorded state index.") from error
    if not lower <= result <= upper:
        raise IndexError(f"Choose a recorded state from {lower} through {upper}.")
    return result


def _expected_layout():
    """Frozen model's state_dict order, verified against its source/recording.

    PyTorch registers the direct position parameter before child modules.
    Keep this independent of torch and never import the training implementation.
    """
    fields = [("position", (1, 196, 128)), ("embedding.weight", (17, 32)),
              ("input_projection.weight", (128, 128)), ("input_projection.bias", (128,)),
              ("time_mlp.0.weight", (128, 32)), ("time_mlp.0.bias", (128,)),
              ("time_mlp.2.weight", (128, 128)), ("time_mlp.2.bias", (128,))]
    for block in range(4):
        for name, shape in (("norm_attention.weight", (128,)), ("norm_attention.bias", (128,)),
                            ("qkv.weight", (384, 128)), ("qkv.bias", (384,)),
                            ("projection.weight", (128, 128)), ("projection.bias", (128,)),
                            ("norm_feedforward.weight", (128,)), ("norm_feedforward.bias", (128,)),
                            ("feedforward.0.weight", (512, 128)), ("feedforward.0.bias", (512,)),
                            ("feedforward.2.weight", (128, 512)), ("feedforward.2.bias", (128,))):
            fields.append((f"blocks.{block}.{name}", shape))
    fields.extend((("output_norm.weight", (128,)), ("output_norm.bias", (128,)),
                   ("head.weight", HEAD_SHAPE), ("head.bias", (64,))))
    result, offset = [], 0
    for name, shape in fields:
        stop = offset + math.prod(shape)
        result.append({"name": name, "shape": list(shape), "start": offset, "stop": stop})
        offset = stop
    return result


def _validate_manifest(manifest, *, expected_states=STATE_COUNT):
    _require(isinstance(manifest, dict), "Recording must be a JSON object.")
    _require(type(manifest.get("version")) is int and manifest["version"] == 1,
             "Expected recording version 1.")
    _require(isinstance(manifest.get("weights_shape"), list)
             and all(type(dimension) is int for dimension in manifest["weights_shape"])
             and manifest["weights_shape"] == [expected_states, PARAMETER_COUNT],
             f"Expected weights_shape=[{expected_states}, {PARAMETER_COUNT}].")
    layout = manifest.get("layout")
    _require(isinstance(layout, list) and len(layout) == 60, "Expected the complete 60-tensor layout.")
    for entry, expected in zip(layout, _expected_layout()):
        _require(isinstance(entry, dict) and all(entry.get(key) == value for key, value in expected.items())
                 and type(entry.get("start")) is int and type(entry.get("stop")) is int
                 and isinstance(entry.get("shape"), list)
                 and all(type(dimension) is int for dimension in entry["shape"]),
                 "Layout ranges, shapes and state_dict insertion order must match the frozen model.")
    _require(layout[-1]["stop"] == PARAMETER_COUNT, "Layout must cover all 864480 coefficients.")
    hashes = manifest.get("state_sha256")
    _require(isinstance(hashes, list) and len(hashes) == expected_states
             and all(isinstance(value, str) and _SHA.fullmatch(value) for value in hashes),
             "Expected one SHA256 string for every recorded state.")
    _require(len(set(hashes)) == expected_states, "Every RAW state must be unique, including nonadjacent states.")
    artifacts = manifest.get("artifacts")
    _require(isinstance(artifacts, dict) and {"weights.npy", "metrics.npz", "reveal_stages.npy"} <= artifacts.keys(),
             "Required recording artifacts are missing.")
    for group in ("artifacts", "sources", "protected"):
        mapping = manifest.get(group)
        _require(isinstance(mapping, dict), f"Expected a {group} SHA256 mapping.")
        for name, digest in mapping.items():
            _require(isinstance(name, str) and bool(name) and isinstance(digest, str)
                     and _SHA.fullmatch(digest), f"Invalid {group} path/SHA256 entry.")
            if group != "artifacts":
                _require(Path(name).is_absolute(), f"{group} paths must be absolute: {name}")
    for key, value in (("batch_size", 100), ("fps", 24), ("seconds", 100),
                       ("training_count", 5277), ("validation_count", 565),
                       ("state_selection", "RAW"), ("stages", list(REVEAL_STEPS))):
        if key in manifest:
            _require(manifest[key] == value, f"Recorded {key} contradicts the film contract.")


def _recording_files(folder, manifest):
    """Resolve artifact paths inside the recording; validate all protected paths."""
    result = {}
    for group in ("artifacts", "sources", "protected"):
        for name, digest in manifest[group].items():
            if group == "artifacts":
                relative = Path(name)
                _require(not relative.is_absolute() and not relative.drive and ".." not in relative.parts,
                         f"Artifact must be a safe relative filename: {name}")
                path = (folder / relative).resolve()
                _require(path.is_relative_to(folder) and path != folder,
                         f"Artifact escapes recording folder: {name}")
            else:
                path = Path(name).resolve()
            _require(path not in result or result[path] == digest, f"Conflicting hashes for {path}")
            result[path] = digest
    return result


def _verify_files(files):
    for path, expected in files.items():
        _require(path.is_file(), f"Recorded file is missing: {path}")
        _require(_sha256(path) == expected, f"SHA256 mismatch: {path}")


def _stamps(files):
    return {path: (path.stat().st_size, path.stat().st_mtime_ns) for path in files}


def _validate_metrics(metrics, count):
    names = ("batch_ce", "monitor_ce", "full_validation_ce", "probe_indices")
    _require(set(names) <= metrics.keys(), "Missing measured CE or probe arrays.")
    for name in names:
        value = metrics[name]
        _require(isinstance(value, np.ndarray) and value.shape == (count,), f"Invalid {name} shape.")
        if name != "probe_indices":
            _require(value.dtype.kind == "f", f"{name} must be floating point.")
    batch, monitor, full, probes = (metrics[name] for name in names)
    _require(np.isnan(batch[0]) and np.isfinite(batch[1:]).all() and (batch[1:] >= 0).all(),
             "Batch CE must be NaN only at the initial state and measured after every update.")
    _require(np.isfinite(monitor).all() and (monitor >= 0).all(), "Monitor CE must be finite at every state.")
    checkpoints = np.arange(count) % 120 == 0
    _require(np.isfinite(full[checkpoints]).all() and (full[checkpoints] >= 0).all()
             and np.isnan(full[~checkpoints]).all(),
             "Full validation CE must be measured exactly at 0,120,...,2400; no interpolation.")
    expected = np.maximum(0, (np.arange(count) - 1) // NOISE_HOLD_FRAMES)
    _require(probes.dtype.kind in "iu" and np.array_equal(probes, expected),
             "Probe indices must select row 0 at state 0, then (step-1)//24.")
    for value in metrics.values():
        value.flags.writeable = False


def _validate_reveals(stages, probes, count):
    _require(stages.dtype == np.uint8 and stages.shape == (count, 5, 28, 28)
             and stages.flags.c_contiguous, "Expected uint8 reveal_stages[2401,5,28,28].")
    _require((stages <= 16).all() and (stages[:, 0] == 16).all() and (stages[:, -1] < 16).all(),
             "Reveal snapshots require MASK16 initially and categories 0..15 at completion.")
    previous = stages[:, :-1]
    _require(np.all((previous == 16) | (previous == stages[:, 1:])),
             "A revealed pixel must retain its category in every later snapshot.")
    for index in range(1, count):
        if probes[index] == probes[index - 1]:
            _require(np.array_equal(stages[index] == 16, stages[index - 1] == 16),
                     f"Reveal mask changed within the held known-noise row at state {index}.")


@dataclass(frozen=True)
class _Recording:
    path: Path
    manifest: dict
    weights: np.memmap
    metrics: dict
    stages: np.memmap
    files: dict
    cache_sha256: str


def _read_recording(folder, *, expected_states=STATE_COUNT):
    """Private state-count seam permits small honest fixtures, never production shortcuts."""
    folder = Path(folder).resolve()
    path = folder / "recording.json"
    if not path.is_file():
        raise FileNotFoundError(f"Completed masked recording is not available yet: {path}")
    manifest_bytes = path.read_bytes()
    manifest = json.loads(manifest_bytes)
    _validate_manifest(manifest, expected_states=expected_states)
    cache_hash = hashlib.sha256(manifest_bytes).hexdigest()
    files = _recording_files(folder, manifest)
    files[path] = cache_hash
    # Bind rendering code too, without changing the producer's manifest.
    for source in (Path(__file__).resolve(), Path(native.__file__).resolve()):
        _require(source not in files or files[source] == _sha256(source), f"Source hash mismatch: {source}")
        files[source] = _sha256(source)
    before = _stamps(files)
    _verify_files(files)
    weights = np.load(folder / "weights.npy", mmap_mode="r", allow_pickle=False)
    stages = np.load(folder / "reveal_stages.npy", mmap_mode="r", allow_pickle=False)
    _require(isinstance(weights, np.memmap) and weights.dtype == np.dtype("float32")
             and weights.shape == (expected_states, PARAMETER_COUNT) and weights.flags.c_contiguous
             and not weights.flags.writeable, "Expected a read-only float32 weights[2401,864480] memmap.")
    _require(isinstance(stages, np.memmap) and not stages.flags.writeable,
             "Reveal snapshots must be a read-only memmap.")
    for index, expected in enumerate(manifest["state_sha256"]):
        row = weights[index]
        _require(np.isfinite(row).all(), f"Nonfinite parameter at state {index}.")
        _require(_state_sha256(row, manifest["layout"]) == expected, f"State SHA256 mismatch at {index}.")
    with np.load(folder / "metrics.npz", allow_pickle=False) as arrays:
        metrics = {name: arrays[name].copy() for name in arrays.files}
    _validate_metrics(metrics, expected_states)
    _validate_reveals(stages, metrics["probe_indices"], expected_states)
    _require(_stamps(files) == before, "A recording/source/protected file changed while loading.")
    return _Recording(path, manifest, weights, metrics, stages, files, cache_hash)


@lru_cache(maxsize=48)
def font(size, bold=False):
    pixels = round(size * SCALE)
    names = ("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    directory = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" if os.name == "nt" else Path(
        "/usr/share/fonts/truetype/dejavu")
    for name in names:
        for candidate in (directory / name, Path(name)):
            try:
                return ImageFont.truetype(str(candidate), pixels)
            except OSError:
                pass
    return ImageFont.load_default(size=pixels)


def text(draw, xy, value, size=20, colour=INK, bold=False, anchor="la"):
    draw.text(xy, str(value), font=font(size, bold), fill=colour, anchor=anchor)


def _rgb(colour):
    return np.array([int(colour[index:index + 2], 16) for index in (1, 3, 5)], dtype=np.float32)


def signed_colours(values, scale):
    """Fixed signed scale with monotone |weight| brightness; saturation is labeled."""
    values = np.asarray(values, dtype=np.float32)
    strength = np.minimum(1., np.abs(values) / scale) ** .65
    positive, negative, zero = _rgb(CYAN), _rgb(CORAL), _rgb(ZERO_COLOUR)
    colour = np.where((values < 0)[..., None], negative, positive)
    return np.rint(zero + strength[..., None] * (colour - zero)).astype(np.uint8)


def atlas_pixels(values):
    values = np.asarray(values)
    _require(values.shape == (PARAMETER_COUNT,) and np.isfinite(values).all(), "Invalid complete atlas row.")
    pixels = np.empty((ATLAS_WIDTH * ATLAS_HEIGHT, 3), dtype=np.uint8)
    pixels[:] = _rgb(PADDING_COLOUR).astype(np.uint8)
    pixels[:PARAMETER_COUNT] = signed_colours(values, ATLAS_SCALE)
    return pixels.reshape(ATLAS_HEIGHT, ATLAS_WIDTH, 3)


def _token_pixels(tokens):
    palette = np.repeat((np.arange(17, dtype=np.uint16) * 17)[:, None], 3, axis=1).astype(np.uint8)
    palette[16] = _rgb(MASK_COLOUR).astype(np.uint8)
    return palette[tokens]


def _token_patch(image, tokens, xy, size):
    with Image.fromarray(_token_pixels(tokens)) as original:
        with original.resize((round(size * SCALE), round(size * SCALE)), Image.Resampling.NEAREST) as patch:
            image.paste(patch, tuple(round(value * SCALE) for value in xy))


def _panel(draw, box):
    draw.rounded_rectangle(box, radius=16, fill=PANEL, outline=BORDER, width=1)


def _ema(batch):
    result = np.full(len(batch), np.nan, dtype=np.float64)
    if len(batch) > 1:
        result[1] = batch[1]
        for index in range(2, len(batch)):
            result[index] = (1 - EMA_ALPHA) * result[index - 1] + EMA_ALPHA * float(batch[index])
    result.flags.writeable = False
    return result


def head_curve_geometry(weights):
    """All output-major head coefficients, with signed native-resolution bends."""
    values = np.asarray(weights).reshape(HEAD_COUNT)
    source = np.tile(np.arange(128), 64)
    target = np.repeat(np.arange(64), 128)
    t = np.linspace(0., 1., 33, dtype=np.float32)
    left, right = 80., 1336.
    start, stop = 810 + source * (148 / 127), 810 + target * (148 / 63)
    # Positive bends upward, negative downward. Geometry and brightness depend
    # only on the coefficient, with fixed, explicitly saturated scales.
    bend = -36 * np.clip(values / HEAD_SCALE, -1, 1)
    x = np.broadcast_to(left + (right - left) * t, (HEAD_COUNT, len(t)))
    y = start[:, None] * (1 - t) + stop[:, None] * t + bend[:, None] * np.sin(np.pi * t) ** 2
    paths = np.rint(np.stack((x, y), axis=-1) * SCALE).astype(np.int32)
    return paths, signed_colours(values, HEAD_SCALE), source, target


class MaskedReplay:
    """Read-only image/parameter replay; one producer-recorded sample per state."""

    def __init__(self, recording):
        self.recording = recording if isinstance(recording, _Recording) else _read_recording(recording)
        self.weights, self.stages = self.recording.weights, self.recording.stages
        self.metrics = self.recording.metrics
        self.layout = tuple(self.recording.manifest["layout"])
        self.head_entry = next(entry for entry in self.layout if entry["name"] == "head.weight")
        self.batch_ema = _ema(self.metrics["batch_ce"])
        self.best_monitor = np.minimum.accumulate(self.metrics["monitor_ce"])
        self.best_monitor.flags.writeable = False
        all_ce = np.concatenate((self.metrics["monitor_ce"], self.metrics["full_validation_ce"], self.batch_ema))
        self.chart_max = max(1., math.ceil(float(np.nanmax(all_ce)) * 1.08 * 2) / 2)
        self.checkpoints = tuple({
            "step": index, "batch_size": 100, "images_seen": index * 100,
            "batch_ce": None if index == 0 else float(self.metrics["batch_ce"][index]),
            "monitor_ce": float(self.metrics["monitor_ce"][index]),
            "full_validation_ce": (float(self.metrics["full_validation_ce"][index]) if index % 120 == 0 else None),
            "probe_index": int(self.metrics["probe_indices"][index]),
            "state_sha256": self.recording.manifest["state_sha256"][index],
        } for index in range(len(self.weights)))

    def frame_values(self, index, probe=None):
        index = _index(index, upper=len(self.weights) - 1)
        expected_probe = int(self.metrics["probe_indices"][index])
        if probe is not None:
            _require(_index(probe, upper=NOISE_ROWS - 1) == expected_probe,
                     "Only the prescribed recorded noise row is available for this state.")
        entry = self.head_entry
        full_index = index // 120 * 120
        return {"index": index, "probe_index": expected_probe, "weights": self.weights[index],
                "head_weight": self.weights[index, entry["start"]:entry["stop"]].reshape(HEAD_SHAPE),
                "reveal_stages": self.stages[index], "sample": self.stages[index, -1],
                "batch_ce": float(self.metrics["batch_ce"][index]), "batch_ce_ema": float(self.batch_ema[index]),
                "monitor_ce": float(self.metrics["monitor_ce"][index]),
                "best_monitor_ce": float(self.best_monitor[index]),
                "full_validation_step": full_index,
                "full_validation_ce": float(self.metrics["full_validation_ce"][full_index])}

    @staticmethod
    def _generation(image, draw, values):
        _panel(draw, (32, 150, 930, 536))
        text(draw, (56, 167), "FROM MASKS TO A HANDWRITTEN 4", 21, bold=True)
        text(draw, (56, 203), f"Unconditional RAW sample  /  known noise {values['probe_index'] + 1:03d}/100  /  held 24 updates", 15, MUTED)
        _token_patch(image, values["sample"], (56, 248), 240)
        text(draw, (176, 502), "64 / 64  COMPLETE", 16, CYAN, True, anchor="ma")
        for column, step in enumerate(REVEAL_STEPS[:-1]):
            x = 324 + 142 * column
            _token_patch(image, values["reveal_stages"][column], (x, 282), 126)
            text(draw, (x + 63, 423), f"{step} / 64", 16, MUTED, anchor="ma")
        text(draw, (324, 248), "ACTUAL REVEAL SNAPSHOTS", 15, VIOLET, True)
        text(draw, (324, 464), "Frozen CPU generate  /  each frame has its own sample", 14, MUTED)
        draw.rectangle((324, 502, 336, 514), fill=MASK_COLOUR)
        text(draw, (346, 498), "MASK16 = unrevealed  /  16 grayscale categories", 14, MUTED)

    def _metrics_panel(self, draw, index, values):
        _panel(draw, (950, 150, 1888, 536))
        text(draw, (974, 167), "MASKED PIXEL CROSS ENTROPY", 21, bold=True)
        text(draw, (974, 210), f"Live  {values['monitor_ce']:.4f}", 25, CYAN, True)
        text(draw, (1305, 210), f"Best  {values['best_monitor_ce']:.4f}", 25, CYAN, True)
        text(draw, (974, 252), f"Full 565  {values['full_validation_ce']:.4f}  @ {values['full_validation_step']:,}", 17, GOLD)
        ema = "--" if index == 0 else f"{values['batch_ce_ema']:.4f}"
        text(draw, (1445, 252), f"Batch 100 EMA  {ema}", 17, VIOLET)
        left, right, top, bottom = 1034., 1856., 307., 463.
        for fraction in (0., .5, 1.):
            y = bottom - fraction * (bottom - top)
            draw.line(((left, y), (right, y)), fill=BORDER, width=.5)
            text(draw, (1017, y), f"{fraction * self.chart_max:.1f}", 12, MUTED, anchor="rm")
        for step in (0, 1200, 2400):
            x = left + (right - left) * step / UPDATES
            text(draw, (x, 471), f"{step:,}", 12, MUTED, anchor="ma")

        def point(step, value):
            return left + (right - left) * step / UPDATES, bottom - float(value) / self.chart_max * (bottom - top)

        for array, start, colour in ((self.batch_ema, 1, VIOLET), (self.metrics["monitor_ce"], 0, CYAN)):
            points = [point(step, array[step]) for step in range(start, index + 1)]
            if len(points) > 1:
                draw.line(points, fill=colour, width=1.25)
            elif points:
                x, y = points[0]
                draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=colour)
        # Full validation is dots only: there is no measured value between them.
        for step in range(0, index + 1, 120):
            x, y = point(step, self.metrics["full_validation_ce"][step])
            draw.ellipse((x - 2.5, y - 2.5, x + 2.5, y + 2.5), fill=GOLD)
        text(draw, (974, 492), "Monitor: fixed held-out 100", 14, CYAN)
        text(draw, (1324, 492), "Full 565: gold checkpoints", 14, GOLD)
        text(draw, (1655, 492), "Train EMA .04", 14, VIOLET)
        text(draw, (974, 514), "nats / MASK pixel  /  lower CE is not accuracy or image quality", 14, MUTED)

    @staticmethod
    def _architecture(draw):
        boxes = ((56, 181, "28 x 28", "MASK or 0..15"),
                 (209, 389, "17 x 32 embed", "2 x 2 pixel patches"),
                 (417, 622, "196 tokens", "128-wide + position + t"),
                 (650, 922, "4 transformer blocks", "4 heads x 32 / FFN 512"),
                 (950, 1108, "Norm + head", "128 -> 64"),
                 (1136, 1360, "4 x 16 logits", "2 x 2 pixels / patch"))
        for left, right, first, second in boxes:
            draw.rounded_rectangle((left, 639, right, 705), radius=8, fill=BG, outline=BORDER)
            text(draw, ((left + right) / 2, 648), first, 16, INK, True, anchor="ma")
            text(draw, ((left + right) / 2, 678), second, 12, MUTED, anchor="ma")
        for previous, following in zip(boxes[:-1], boxes[1:]):
            start, stop = previous[1] + 4, following[0] - 4
            draw.line(((start, 672), (stop, 672)), fill=GOLD)
            draw.polygon(((stop, 672), (stop - 5, 669), (stop - 5, 675)), fill=GOLD)
        text(draw, (56, 723), "Bidirectional attention + residual paths inside each block  /  the same head is reused at all 196 patches", 15, MUTED)

    def _weights_panel(self, image, draw, values):
        _panel(draw, (32, 556, 1384, 1035))
        text(draw, (56, 574), "8,192 HEAD WEIGHTS  /  128 -> 64", 22, bold=True)
        text(draw, (1360, 581), "Curves show head.weight only", 16, MUTED, anchor="ra")
        self._architecture(draw)
        text(draw, (80, 769), "128 input features", 14, MUTED)
        text(draw, (1336, 769), "64 logits = 4 pixels x 16 categories", 14, MUTED, anchor="ra")
        paths, colours, source, target = head_curve_geometry(values["head_weight"])
        raster = ImageDraw.Draw(image)
        # Drawing every path is intentional; draw small values first so large
        # coefficients remain legible in this dense shared-matrix overview.
        for edge in np.argsort(np.abs(values["head_weight"].reshape(-1)), kind="stable"):
            raster.line([tuple(vertex) for vertex in paths[edge].tolist()], fill=tuple(colours[edge].tolist()), width=1)
        for x, count in ((80, 128), (1336, 64)):
            for unit in range(count):
                y = 810 + unit * 148 / (count - 1)
                draw.ellipse((x - 1.25, y - 1.25, x + 1.25, y + 1.25), fill=INK)
        text(draw, (56, 1003), "Learned coefficients, not activations  /  one curve per head.weight coefficient  /  fixed scale +/-0.25", 15, MUTED)

    @staticmethod
    def _atlas(image, draw, values):
        _panel(draw, (1404, 556, 1888, 1035))
        text(draw, (1416, 560), "COMPLETE PARAMETER ATLAS", 17, bold=True)
        text(draw, (1878, 562), "864,480", 14, CYAN, True, anchor="ra")
        with Image.fromarray(atlas_pixels(values["weights"])) as atlas:
            image.paste(atlas, ATLAS_ORIGIN)  # Exact 960x901; no resize or averaging.

    def film_frame(self, index, probe=None):
        values = self.frame_values(index, probe)
        index = values["index"]
        image = Image.new("RGB", SIZE, BG)
        draw = Draw4K(image)
        text(draw, (32, 18), "VISUALIZE NN / EPISODE 08 / NATIVE 4K", 21, CYAN, True)
        text(draw, (32, 54), "Learning to reveal handwritten 4s", 40, bold=True)
        text(draw, (1888, 24), f"RAW  /  step {index:,} / 2,400", 22, MUTED, anchor="ra")
        text(draw, (1888, 65), f"Batch 100  /  {index * 100:,} images seen  /  24 fps  /  100 s", 18, MUTED, anchor="ra")
        text(draw, (32, 114), "MNIST 4 only  /  5,277 training + 565 held out  /  16 levels + MASK16  /  reveal64", 17, MUTED)
        text(draw, (1888, 114), "864,480 learned parameters  /  one RAW update per film frame", 17, MUTED, anchor="ra")
        self._generation(image, draw, values)
        self._metrics_panel(draw, index, values)
        self._weights_panel(image, draw, values)
        self._atlas(image, draw, values)
        text(draw, (32, 1040), "Curves: head.weight only / cyan +, coral - / signed bend / brightness = magnitude / fixed +/-0.25, saturates; no activations.", 13, MUTED)
        text(draw, (32, 1056), "Atlas: ALL 864,480 coefficients incl. bias + norm / one coefficient per native pixel, insertion order / 480 neutral padding / fixed +/-0.15, saturates.", 13, MUTED)
        draw.rectangle((0, 1077, 1920, 1080), fill=BORDER)
        draw.rectangle((0, 1077, 1920 * index / UPDATES, 1080), fill=CYAN)
        return image

    def frame(self, index, probe=None):
        return self.film_frame(index, probe)


def load_renderer(root: Path, episode: int = 8) -> dict:
    if type(episode) is not int or episode != 8:
        raise ValueError("The masked adapter supports only Episode 08.")
    recording = _read_recording(Path(root) / "episode-08-mnist-diffusion" / "code" / "masked_film_v1")
    replay = MaskedReplay(recording)

    def render(index):
        image = replay.film_frame(_index(index, lower=1, upper=UPDATES))
        _require(image.size == SIZE and image.mode == "RGB", "Expected native 3840x2160 RGB.")
        return image

    def verify():
        _verify_files(recording.files)
        return {"episode": 8, "size": SIZE, "fps": 24, "seconds": 100, "batch_size": 100,
                "frame_count": UPDATES, "checkpoint_count": STATE_COUNT, "frame_schedule": tuple(range(1, UPDATES + 1)),
                "images_seen": 240000, "workers": 1, "state_selection": "RAW", "intro_held_frames": 0,
                "all_state_hashes_verified": True, "unique_state_count": len(set(recording.manifest["state_sha256"])),
                "noise_sequence": tuple(int(value) for value in replay.metrics["probe_indices"][1:]),
                "noise_hold_frames": NOISE_HOLD_FRAMES, "generation_starts": NOISE_ROWS,
                "sampling_steps": 64, "reveal_steps": REVEAL_STEPS, "levels": 16, "mask_id": 16,
                "generation": "producer-recorded frozen CPU generate; one 64-step sample per exact state; existing known100 rows",
                "native_rasterizer": True, "native_resolution": SIZE, "parameter_count": PARAMETER_COUNT,
                "curve_parameter": "head.weight", "curve_count": HEAD_COUNT, "curve_shape": HEAD_SHAPE,
                "curve_scale": HEAD_SCALE, "curve_encoding": "cyan positive / coral negative; signed bend; magnitude brightness; fixed saturation",
                "atlas_coefficient_count": PARAMETER_COUNT, "atlas_size": (ATLAS_WIDTH, ATLAS_HEIGHT),
                "atlas_padding_pixels": ATLAS_PADDING, "atlas_scale": ATLAS_SCALE,
                "atlas_representation": "one actual coefficient per native pixel in state_dict insertion order; includes every bias and norm; no averaging",
                "monitor": "first100 held-out rows / original fixed validation corruption / live and best so far",
                "full_validation_steps": tuple(range(0, UPDATES + 1, 120)), "full_validation_count": 565,
                "training_metric": "measured training batch CE with display-only EMA alpha .04",
                "reported_metric": "masked posterior CE in nats per MASK pixel; not accuracy or image quality",
                "training_count": 5277, "cache_sha256": recording.cache_sha256,
                "artifacts": dict(recording.manifest["artifacts"]),
                "source_sha256": {str(path): digest for path, digest in recording.files.items()}}

    return {"render": render, "checkpoints": replay.checkpoints, "cache_path": recording.path,
            "cache_sha256": recording.cache_sha256, "workers": 1, "replay": replay, "verify": verify}
