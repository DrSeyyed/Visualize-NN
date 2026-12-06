"""Episode 07: inference-only VQ-VAE replay drawn directly at native 4K.

One frame is one recorded completed batch. A held-out probe stays for 24
advancing states. Curves enumerate *unique shared kernel coefficients* once,
not spatial weight uses; the codebook is a separate 32 x 8 component heatmap.
Loading never trains, downloads data, encodes video, or changes source/cache.
"""
from __future__ import annotations

import colorsys
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
import operator
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFont
import torch

from . import curve_backend, native
from .curve_backend import load_curve_rasterizer
from .native import Draw4K, SCALE, SIZE, thicken_masks


FILM_STANDARD = {"batch_size": 100, "fps": 24, "seconds": 100,
                 "updates": 2400, "checkpoint_every_updates": 1}
PROBE_HOLD_FRAMES = 24
WEIGHT_NAMES = ("conv1.weight", "conv2.weight", "project.weight",
                "deconv1.weight", "deconv2.weight")
WEIGHT_COUNTS = (256, 8192, 256, 2048, 256)
STATE_SHAPES = {
    "conv1.weight": (16, 1, 4, 4), "conv1.bias": (16,),
    "conv2.weight": (32, 16, 4, 4), "conv2.bias": (32,),
    "project.weight": (8, 32, 1, 1), "project.bias": (8,),
    "codebook.weight": (32, 8),
    "deconv1.weight": (8, 16, 4, 4), "deconv1.bias": (16,),
    "deconv2.weight": (16, 1, 4, 4), "deconv2.bias": (1,),
}
FEATURE_SHAPES = {"input": (1, 28, 28), "encoder1": (16, 14, 14),
                  "encoder2": (32, 7, 7), "encoded": (8, 7, 7),
                  "quantized": (8, 7, 7), "indices": (7, 7),
                  "decoder1": (16, 14, 14), "reconstruction": (1, 28, 28)}
BG, PANEL, BORDER = "#0b101b", "#131c2c", "#29364b"
INK, MUTED = "#f0f4ff", "#a9b9d5"
CYAN, CORAL, VIOLET, GOLD = "#5eead4", "#ff827b", "#bdabff", "#ffc77e"
# Deterministic code identity, independent of labels, activations and usage.
CODE_COLOURS = tuple(tuple(round(c * 255) for c in colorsys.hsv_to_rgb(
    (i * 0.618033988749895) % 1, .49 + .16 * (i % 2), .83 + .12 * ((i // 2) % 2)))
    for i in range(32))
GRID_ORIGIN, GRID_CELL = (407, 219), 36
HEATMAP_ORIGIN, HEATMAP_CELL = (1310, 651), (23, 11)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _model_module(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Episode 07 model is not available yet: {path}")
    name = "_episode07_native_model_" + hashlib.sha256(
        (str(path) + _sha256(path)).encode("utf-8")).hexdigest()[:20]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import Episode 07 model: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    finally:
        sys.dont_write_bytecode = previous
    return module


def _index(value, *, lower=1, upper=2400):
    if isinstance(value, (bool, np.bool_)):
        raise IndexError("Choose an integer recorded batch index.")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise IndexError("Choose an integer recorded batch index.") from error
    if not lower <= result <= upper:
        raise IndexError(f"Choose an index from {lower} through {upper}.")
    return result


def _metric(value, name, *, high=None, optional=False):
    if optional and value is None:
        return
    _require(isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_))
             and math.isfinite(float(value)) and float(value) >= 0
             and (high is None or float(value) <= high), f"Invalid {name}.")


def usage_statistics(counts):
    """Effective occupied codes, exp(entropy), from raw 32-bin counts."""
    values = np.asarray(counts, dtype=np.float64)
    _require(values.shape == (32,) and bool(np.isfinite(values).all())
             and bool((values >= 0).all()) and float(values.sum()) > 0,
             "Expected 32 nonnegative code counts with positive total.")
    probabilities = values[values > 0] / values.sum()
    return float(np.exp(-np.sum(probabilities * np.log(probabilities)))), int((values > 0).sum())


def usage_label(fraction):
    """Keep rare positive selections visibly distinct from unused codes."""
    return "0%" if fraction == 0 else "<1%" if fraction < .01 else f"{fraction:.0%}"


def _usage(record, prefix, total=None):
    counts = record.get(prefix + "code_counts")
    _require(isinstance(counts, torch.Tensor) and counts.device.type == "cpu"
             and counts.dtype == torch.int64 and tuple(counts.shape) == (32,)
             and bool((counts >= 0).all()), f"Invalid {prefix}code_counts.")
    if total is not None:
        _require(int(counts.sum()) == total, "Monitor usage must count every 7 x 7 position.")
    perplexity, used = usage_statistics(counts.numpy())
    _metric(record.get(prefix + "perplexity"), prefix + "perplexity", high=32.000001)
    _require(math.isclose(float(record[prefix + "perplexity"]), perplexity, rel_tol=2e-5, abs_tol=2e-5)
             and type(record.get(prefix + "codes_used")) is int
             and record[prefix + "codes_used"] == used, "Usage statistics disagree with code counts.")


def _validate_contract(cached, model):
    """Render-specific checks after the model's authoritative load_run audit."""
    _require(isinstance(cached, dict) and cached.get("film_standard") == FILM_STANDARD,
             "Episode 07 requires 2,400 batches of 100 / 24 fps / 100 seconds.")
    _require(isinstance(cached.get("config"), dict) and isinstance(cached.get("data_split"), dict),
             "Missing recorded config/data split.")
    _require(isinstance(cached.get("source_fingerprint"), str) and bool(cached["source_fingerprint"]),
             "Missing model/source fingerprint.")
    expected = model.state_dict()
    _require(set(expected) == set(STATE_SHAPES) and all(
        tuple(expected[name].shape) == shape for name, shape in STATE_SHAPES.items()),
        "Expected the contracted biased convolutional VQVAE and 32 x 8 embedding.")
    _require(sum(p.numel() for p in model.parameters()) == 11337, "Expected 11,337 parameters.")
    for key, count in (("probe_clean", 20), ("monitor_clean", 256)):
        pixels = cached.get(key)
        _require(isinstance(pixels, torch.Tensor) and pixels.device.type == "cpu"
                 and pixels.dtype == torch.float32 and tuple(pixels.shape) in ((count, 784), (count, 1, 28, 28))
                 and not pixels.requires_grad and bool(torch.isfinite(pixels).all())
                 and bool(((pixels >= 0) & (pixels <= 1)).all()), f"Invalid {key}.")
    labels = cached.get("probe_y")
    _require(isinstance(labels, torch.Tensor) and labels.device.type == "cpu"
             and labels.dtype == torch.int64 and tuple(labels.shape) == (20,)
             and bool(((labels >= 0) & (labels < 10)).all())
             and torch.equal(torch.bincount(labels, minlength=10), torch.full((10,), 2)),
             "Expected two held-out probes per digit.")
    checkpoints = cached.get("checkpoints")
    _require(isinstance(checkpoints, list) and len(checkpoints) == 2401,
             "Expected step 0 reference and 2,400 completed batch states.")
    previous = None
    for index, checkpoint in enumerate(checkpoints):
        _require(isinstance(checkpoint, dict) and type(checkpoint.get("step")) is int
                 and checkpoint["step"] == index and type(checkpoint.get("batch_size")) is int
                 and checkpoint["batch_size"] == 100 and type(checkpoint.get("images_seen")) is int
                 and checkpoint["images_seen"] == index * 100, f"Invalid batch metadata at {index}.")
        _metric(checkpoint.get("monitor_mse"), "monitor MSE", high=1)
        for key in ("training_loss", "batch_loss"):
            _require(key in checkpoint, f"Missing {key} at {index}.")
            _metric(checkpoint[key], key, optional=index == 0)
            if index == 0:
                _require(checkpoint[key] is None, "Reference state has no training batch loss.")
        _require("full_val_mse" in checkpoint, "Missing full-validation MSE field.")
        _metric(checkpoint["full_val_mse"], "full-validation MSE", high=1, optional=index % 120 != 0)
        _require((checkpoint["full_val_mse"] is not None) == (index % 120 == 0),
                 "Full validation must be recorded exactly every 120 batches including step 0.")
        _usage(checkpoint, "monitor_", 256 * 49)
        state = checkpoint.get("state")
        _require(isinstance(state, dict) and set(state) == set(expected), "Unexpected model state keys.")
        for name, shape in STATE_SHAPES.items():
            tensor = state[name]
            _require(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu"
                     and tensor.dtype == torch.float32 and tuple(tensor.shape) == shape
                     and not tensor.requires_grad and bool(torch.isfinite(tensor).all()),
                     f"Invalid {name} tensor at checkpoint {index}.")
            if previous is not None:
                _require(tensor.data_ptr() != previous[name].data_ptr(),
                         f"Adjacent checkpoints alias {name}; independent states required.")
        if previous is not None:
            _require(any(not torch.equal(state[k], previous[k]) for k in state),
                     f"Duplicate adjacent checkpoint at {index}.")
        previous = state
    history = cached.get("history")
    _require(isinstance(history, list) and len(history) == 21
             and [item.get("step") for item in history] == list(range(0, 2401, 120)),
             "Expected full-validation history at 0, 120, ..., 2400.")
    for item in history:
        checkpoint = checkpoints[item["step"]]
        _require(item.get("validation_mse") == checkpoint["full_val_mse"]
                 and item.get("training_loss") == checkpoint["training_loss"],
                 "History and checkpoint metrics disagree.")
    metrics = cached.get("test_metrics")
    _require(isinstance(metrics, dict), "Missing final test metrics.")
    _metric(metrics.get("mse"), "test MSE", high=1)
    _metric(metrics.get("psnr_db"), "test PSNR")
    _usage(metrics, "")


@lru_cache(maxsize=48)
def font(size, bold=False):
    pixels = round((size + 1 if size <= 31 else size) * SCALE)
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


def _panel(draw, box):
    draw.rounded_rectangle(box, radius=18, fill=PANEL, outline=BORDER, width=1)


def _rgb(colour):
    return np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)


def signed_colour(value, scale):
    strength = min(1., abs(float(value)) / max(1e-12, float(scale))) ** .65
    return tuple(np.rint(_rgb("#18253a") + strength * (
        _rgb(CORAL if value < 0 else CYAN) - _rgb("#18253a"))).astype(int))


def _digit_patch(image, pixels, xy, size):
    digit = Image.fromarray(np.clip(np.rint(np.asarray(pixels).reshape(28, 28) * 255),
                                   0, 255).astype(np.uint8)).convert("RGB")
    patch = digit.resize((round(size * SCALE), round(size * SCALE)), Image.Resampling.NEAREST)
    image.paste(patch, tuple(round(value * SCALE) for value in xy))
    patch.close()
    digit.close()


class VQVAEReplay:
    """A single mutable inference model, safe for the exporter's workers=1."""

    def __init__(self, model, cached, rasterize):
        self.model, self.rasterize = model.cpu().eval(), rasterize
        self.checkpoints, self.history = cached["checkpoints"], cached["history"]
        self.probe_clean, self.probe_y = cached["probe_clean"], cached["probe_y"]
        self.monitor_clean = cached["monitor_clean"]
        self.test_metrics = dict(cached["test_metrics"])
        self.weight_counts, self.parameter_count, self.bias_count = WEIGHT_COUNTS, 11337, 73
        self.live_monitor_mse = np.array([c["monitor_mse"] for c in self.checkpoints], np.float64)
        self.best_monitor_mse = np.minimum.accumulate(self.live_monitor_mse)
        self.training_objective = np.array([np.nan if c["training_loss"] is None else c["training_loss"]
                                            for c in self.checkpoints], np.float64)
        self.validation_points = tuple((item["step"], item["validation_mse"]) for item in self.history)
        self.monitor_scale = max(1e-6, float(self.live_monitor_mse.max()),
                                 *(value for _, value in self.validation_points)) * 1.08
        self.objective_scale = max(1e-6, float(np.nanmax(self.training_objective))) * 1.08
        self.usage_scale = max(int(c["monitor_code_counts"].max()) for c in self.checkpoints) / (256 * 49)
        self.t = np.linspace(0, 1, 33, dtype=np.float32)
        self.profile = 4 * self.t * (1 - self.t)
        self.bends = (34., 26., 24., 28., 34.)
        # The split between encoded and quantized channels has no learned edge.
        self.positions = tuple(np.array([(x, 818 + (unit - (count - 1) / 2) * spacing)
                                        for unit in range(count)], np.float32)
                               for x, count, spacing in ((74, 1, 0), (240, 16, 10), (464, 32, 5.2),
                                                        (632, 8, 17), (750, 8, 17),
                                                        (948, 16, 10), (1188, 1, 0)))
        self.geometry, self.coefficient_indices = [], []
        for gap, name in enumerate(WEIGHT_NAMES):
            shape = STATE_SHAPES[name]
            indices = np.indices(shape).reshape(4, -1).T
            # Conv: (out, in, ky, kx). Transposed conv: (in, out, ky, kx).
            output, source = (indices[:, 1], indices[:, 0]) if gap >= 3 else (indices[:, 0], indices[:, 1])
            left_layer = gap if gap < 3 else gap + 1
            starts, ends = self.positions[left_layer][source].copy(), self.positions[left_layer + 1][output].copy()
            # Separate 4 x 4 taps at each endpoint; every raw coefficient has a path.
            taps = shape[2] * shape[3]
            offset = (indices[:, 2] * shape[3] + indices[:, 3] - (taps - 1) / 2) * .27
            starts[:, 1] += offset
            ends[:, 1] += offset
            self.geometry.append(starts[:, None, :] + (ends - starts)[:, None, :] * self.t[None, :, None])
            self.coefficient_indices.append(indices)
        self._calibrate_weights()
        self._calibrate_activations()

    def _calibrate_weights(self):
        self.weight_scales = np.full(5, 1e-12, np.float64)
        squares = np.zeros(5, np.float64)
        self.embedding_scale, self.bias_scale = 1e-12, 1e-12
        for index, checkpoint in enumerate(self.checkpoints):
            state = checkpoint["state"]
            self.embedding_scale = max(self.embedding_scale, float(state["codebook.weight"].abs().max()))
            self.bias_scale = max(self.bias_scale, *(float(t.abs().max()) for name, t in state.items()
                                                     if name.endswith(".bias")))
            for gap, name in enumerate(WEIGHT_NAMES):
                weights = state[name].numpy()
                self.weight_scales[gap] = max(self.weight_scales[gap], float(np.abs(weights).max()))
                if index:
                    delta = weights - self.checkpoints[index - 1]["state"][name].numpy()
                    squares[gap] += np.sum(np.square(delta, dtype=np.float64))
        self.motion_scales = np.maximum(np.sqrt(squares / (2400 * np.array(WEIGHT_COUNTS))), 1e-12)

    def _features(self, pixels):
        features = self.model.forward_features(pixels)
        _require(isinstance(features, dict) and set(FEATURE_SHAPES) <= set(features),
                 "forward_features must supply the Episode 07 feature dictionary.")
        for name, shape in FEATURE_SHAPES.items():
            value = features[name]
            _require(isinstance(value, torch.Tensor) and value.device.type == "cpu"
                     and tuple(value.shape) == (len(pixels), *shape)
                     and value.dtype == (torch.int64 if name == "indices" else torch.float32)
                     and bool(torch.isfinite(value).all()), f"Invalid {name} features.")
        _require(torch.equal(features["input"], pixels.reshape(-1, 1, 28, 28)), "Input pixels changed.")
        _require(bool(((features["indices"] >= 0) & (features["indices"] < 32)).all()),
                 "Code indices must be in 0..31.")
        _require(bool(((features["reconstruction"] >= 0) & (features["reconstruction"] <= 1)).all()),
                 "Reconstruction pixels must be in [0, 1].")
        return features

    def _calibrate_activations(self):
        """Fixed pre-calibration using only 20 validation probes, never test data."""
        self.activation_scales = {name: 1e-12 for name in FEATURE_SHAPES if name != "indices"}
        self.activation_scales.update(input=1., reconstruction=1.)
        with torch.inference_mode():
            for index in range(0, 2401, 120):
                self.model.load_state_dict(self.checkpoints[index]["state"], strict=True)
                features = self._features(self.probe_clean)
                if index == 0:
                    self.initial_reconstructions = features["reconstruction"].numpy().copy()
                for name in ("encoder1", "encoder2", "encoded", "quantized", "decoder1"):
                    self.activation_scales[name] = max(self.activation_scales[name], float(features[name].abs().max()))
        self.model.load_state_dict(self.checkpoints[0]["state"], strict=True)

    def frame_schedule(self):
        return np.arange(1, 2401)

    def curve_data(self, checkpoint_index, gap):
        """Every raw coefficient once, in state tensor C order, including zero."""
        index, gap = _index(checkpoint_index), _index(gap, lower=0, upper=4)
        name = WEIGHT_NAMES[gap]
        weights = self.checkpoints[index]["state"][name].numpy().ravel()
        previous = self.checkpoints[index - 1]["state"][name].numpy().ravel()
        magnitude = np.clip(np.abs(weights) / self.weight_scales[gap], 0, 1)
        rate = np.abs(weights - previous) / self.motion_scales[gap]
        opacity = 12 + 64 * magnitude ** .65 + 110 * rate / (1 + rate)
        paths = self.geometry[gap].copy()
        paths[:, :, 1] += (-np.sign(weights) * self.bends[gap] * magnitude ** .46)[:, None] * self.profile
        styles = np.where(weights > 0, 1, np.where(weights < 0, 2, 0)).astype(np.uint8)
        return (np.rint(paths * SCALE).astype(np.int32).reshape(len(weights), -1),
                styles, np.clip(opacity, 0, 255).astype(np.uint8))

    def frame_values(self, checkpoint_index, probe_index):
        index, probe = _index(checkpoint_index, lower=0), _index(probe_index, lower=0, upper=19)
        checkpoint = self.checkpoints[index]
        self.model.load_state_dict(checkpoint["state"], strict=True)
        with torch.inference_mode():
            features = {name: value[0].numpy().copy() for name, value in self._features(
                self.probe_clean[probe:probe + 1]).items() if name in FEATURE_SHAPES}
        clean = self.probe_clean[probe].numpy().reshape(-1).copy()
        initial = self.initial_reconstructions[probe].copy()
        return {"features": features, "clean": clean, "probe_index": probe,
                "digit": int(self.probe_y[probe]), "initial_reconstruction": initial,
                "probe_mse": float(np.mean((features["reconstruction"].reshape(-1) - clean) ** 2)),
                "initial_mse": float(np.mean((initial.reshape(-1) - clean) ** 2)),
                "indices": features["indices"],
                "code_colours": np.array(CODE_COLOURS, np.uint8)[features["indices"]],
                "embedding": checkpoint["state"]["codebook.weight"].numpy().copy(),
                "monitor_mse": checkpoint["monitor_mse"],
                "best_monitor_mse": float(self.best_monitor_mse[index]),
                "training_loss": checkpoint["training_loss"], "batch_loss": checkpoint["batch_loss"],
                "monitor_perplexity": checkpoint["monitor_perplexity"],
                "monitor_codes_used": checkpoint["monitor_codes_used"],
                "monitor_code_counts": checkpoint["monitor_code_counts"].numpy().copy()}

    def _flow(self, image, draw, values):
        _panel(draw, (32, 145, 1118, 550))
        for x, title, subtitle in ((66, "CLEAN INPUT", "28 x 28 / held-out digit"),
                                   (407, "7 x 7 DISCRETE CODES", "Nearest of 32 learned 8D vectors"),
                                   (850, "RECONSTRUCTION", f"Probe MSE {values['probe_mse']:.5f}")):
            text(draw, (x, 163), title, 21, bold=True)
            text(draw, (x, 197), subtitle, 16, MUTED)
        _digit_patch(image, values["clean"], (66, 241), 196)
        _digit_patch(image, values["features"]["reconstruction"], (850, 241), 196)
        for row in range(7):
            for col in range(7):
                x, y = GRID_ORIGIN[0] + col * GRID_CELL, GRID_ORIGIN[1] + row * GRID_CELL
                colour = tuple(values["code_colours"][row, col])
                draw.rounded_rectangle((x, y, x + GRID_CELL - 2, y + GRID_CELL - 2), radius=3, fill=colour)
                text(draw, (x + 17, y + 17), f"{values['indices'][row, col]:02d}", 15, BG, True, anchor="mm")
        for left, right, label in ((282, 385, "encode"), (680, 824, "lookup / decode")):
            draw.line((left, 339, right, 339), fill=MUTED, width=1.5)
            draw.polygon(((right, 339), (right - 7, 335), (right - 7, 343)), fill=MUTED)
            text(draw, ((left + right) / 2, 308), label, 14, MUTED, anchor="ma")
        text(draw, (66, 451), f"Digit {values['digit']} / probe {values['probe_index'] + 1:02d} of 20", 17, MUTED)
        text(draw, (407, 478), "Colours identify codes / never digit classes", 15, MUTED)
        text(draw, (850, 451), "Clean input -> clean target", 16, MUTED)
        # Fixed complete palette; identity persists through every frame.
        for code, colour in enumerate(CODE_COLOURS):
            x, y = 65 + (code % 16) * 64, 504 + (code // 16) * 23
            draw.rounded_rectangle((x, y, x + 17, y + 17), radius=3, fill=colour)
            text(draw, (x + 23, y + 8), f"{code:02d}", 11, MUTED, anchor="lm")

    def _plot(self, draw, box, series, index, ymax, markers=()):
        left, top, right, bottom = box
        for fraction in (0., .5, 1.):
            y = bottom - fraction * (bottom - top)
            draw.line((left, y, right, y), fill=BORDER, width=1)
            text(draw, (left - 7, y), f"{fraction * ymax:.2f}", 11, MUTED, anchor="rm")
        def coordinate(step, value):
            return left + step / 2400 * (right - left), bottom - value / ymax * (bottom - top)
        for observations, colour, width in series:
            points = [coordinate(step, value) for step, value in enumerate(observations[:index + 1])
                      if math.isfinite(value)]
            if len(points) >= 2:
                draw.line(points, fill=colour, width=width)
        for step, value in markers:
            if step <= index:
                x, y = coordinate(step, value)
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=GOLD)
        text(draw, (left, bottom + 7), "0", 11, MUTED)
        text(draw, (right, bottom + 7), "2,400 batches", 11, MUTED, anchor="ra")

    def _metrics(self, draw, index, values):
        _panel(draw, (1138, 145, 1888, 550))
        text(draw, (1162, 165), "RECONSTRUCTION MSE", 21, bold=True)
        text(draw, (1162, 202), f"Best {values['best_monitor_mse']:.5f}", 31, CYAN, True)
        text(draw, (1162, 251), f"Live {values['monitor_mse']:.5f}", 20, MUTED)
        text(draw, (1560, 165), "TOTAL OBJECTIVE / EMA", 19, bold=True)
        loss, batch = values["training_loss"], values["batch_loss"]
        text(draw, (1560, 205), "--" if loss is None else f"{loss:.5f}", 30, VIOLET, True)
        text(draw, (1560, 251), "Batch --" if batch is None else f"Batch {batch:.5f}", 18, MUTED)
        self._plot(draw, (1206, 307, 1494, 432),
                   ((self.live_monitor_mse, MUTED, 1), (self.best_monitor_mse, CYAN, 2.5)),
                   index, self.monitor_scale, self.validation_points)
        self._plot(draw, (1604, 307, 1858, 432), ((self.training_objective, VIOLET, 2),),
                   index, self.objective_scale)
        text(draw, (1162, 471), "Fixed 256-image monitor / lower MSE is better", 16, MUTED)
        if index == 2400:
            text(draw, (1162, 503), f"Final test MSE {self.test_metrics['mse']:.5f} / {self.test_metrics['codes_used']}/32 codes", 18, CYAN, True)
        else:
            text(draw, (1162, 503), "Gold dots: full-validation MSE every 120 batches", 16, GOLD)
        text(draw, (1560, 471), "MSE + codebook + commitment", 15, MUTED)
        text(draw, (1560, 503), "Usage perplexity is separate below", 15, MUTED)

    def _weights(self, image, draw, index, values):
        _panel(draw, (32, 568, 1228, 1040))
        text(draw, (56, 588), "THE LEARNED KERNELS", 23, bold=True)
        text(draw, (56, 626), "11,008 curves / every shared coefficient once / no spatial copies", 17, MUTED)
        masks = np.zeros((3, SIZE[1], SIZE[0]), np.uint8)
        for gap, count in enumerate(WEIGHT_COUNTS):
            paths, styles, alphas = self.curve_data(index, gap)
            self.rasterize(masks, SIZE[0], SIZE[1], paths, styles, alphas, count, len(self.t))
        masks = thicken_masks(masks)
        for mask, colour in zip(masks, (MUTED, CYAN, CORAL)):
            image.paste(colour, (0, 0), Image.fromarray(mask))
        # Each node is a feature channel; its fill is the actual spatial mean.
        names = ("input", "encoder1", "encoder2", "encoded", "quantized", "decoder1", "reconstruction")
        for positions, name in zip(self.positions, names):
            activity = values["features"][name].mean(axis=(1, 2))
            for (x, y), value in zip(positions, activity):
                draw.ellipse((x - 3.7, y - 3.7, x + 3.7, y + 3.7),
                             fill=signed_colour(value, self.activation_scales[name]), outline=MUTED, width=.6)
        for gap, x, title in ((0, 157, "CONV 1"), (1, 352, "CONV 2"), (2, 548, "PROJECT"),
                              (3, 849, "DECONV 1"), (4, 1068, "DECONV 2")):
            text(draw, (x, 670), title, 14, bold=True, anchor="ma")
            text(draw, (x, 694), f"{WEIGHT_COUNTS[gap]:,} values", 12, MUTED, anchor="ma")
        for x, label in ((74, "1 x 28²"), (240, "16 x 14²"), (464, "32 x 7²"),
                          (632, "8 x 7²"), (750, "8 x 7²"), (948, "16 x 14²"), (1188, "1 x 28²")):
            text(draw, (x, 935), label, 11, MUTED, anchor="ma")
        text(draw, (691, 730), "VQ", 18, GOLD, True, anchor="ma")
        # A dashed neutral lookup boundary never masquerades as learned weights.
        for y in range(763, 866, 12):
            draw.line((691, y, 691, y + 6), fill=BORDER, width=1)
        text(draw, (691, 892), "lookup", 12, GOLD, anchor="ma")
        text(draw, (56, 970), "+ positive", 16, CYAN)
        text(draw, (180, 970), "- negative", 16, CORAL)
        text(draw, (319, 970), "Bend: magnitude / brightness: magnitude + batch change", 16, MUTED)
        # Biases are actual parameters, shown separately from the kernel paths.
        biases = np.concatenate([self.checkpoints[index]["state"][name].numpy()
                                 for name in STATE_SHAPES if name.endswith(".bias")])
        text(draw, (56, 1009), "73 biases", 12, MUTED, anchor="lm")
        for unit, value in enumerate(biases):
            x = 157 + unit * 10
            draw.rectangle((x, 1002, x + 7, 1016), fill=signed_colour(value, self.bias_scale))
        text(draw, (1203, 1009), "Nodes: channel means", 12, MUTED, anchor="rm")

    def _codebook(self, draw, index, values):
        _panel(draw, (1248, 568, 1888, 1040))
        text(draw, (1272, 588), "CODEBOOK / 32 x 8", 22, bold=True)
        text(draw, (1570, 584), f"Perplexity {values['monitor_perplexity']:.2f}", 25, GOLD, True)
        text(draw, (1272, 626), "Components 1-8 / signed values", 15, MUTED)
        text(draw, (1570, 626), f"{values['monitor_codes_used']}/32 codes / fixed monitor usage", 15, MUTED)
        fractions = values["monitor_code_counts"] / (256 * 49)
        for code, vector in enumerate(values["embedding"]):
            y = HEATMAP_ORIGIN[1] + code * HEATMAP_CELL[1]
            draw.rectangle((1273, y, 1283, y + 9), fill=CODE_COLOURS[code])
            text(draw, (1301, y + 5), f"{code:02d}", 8, MUTED, anchor="rm")
            for component, value in enumerate(vector):
                x = HEATMAP_ORIGIN[0] + component * HEATMAP_CELL[0]
                draw.rectangle((x, y, x + 21, y + 9), fill=signed_colour(value, self.embedding_scale))
            draw.rectangle((1570, y + 1, 1827, y + 9), fill="#1c2940")
            width = 257 * fractions[code] / max(self.usage_scale, 1e-12)
            if width:
                draw.rectangle((1570, y + 1, 1570 + width, y + 9), fill=CODE_COLOURS[code])
            text(draw, (1862, y + 5), usage_label(fractions[code]), 8, MUTED, anchor="rm")
        text(draw, (1272, 1016), f"256 components / signed scale ±{self.embedding_scale:.2f}", 11, MUTED, anchor="lm")
        text(draw, (1570, 1016), f"Fixed bar maximum {self.usage_scale:.0%}", 11, MUTED, anchor="lm")

    def film_frame(self, checkpoint_index, probe_index):
        index = _index(checkpoint_index)
        values = self.frame_values(index, probe_index)
        image = Image.new("RGB", SIZE, BG)
        draw = Draw4K(image)
        text(draw, (36, 19), "VISUALIZE NN / EPISODE 07 / 4K", 22, CYAN, True)
        text(draw, (34, 57), "Learning a visual vocabulary", 43, bold=True)
        text(draw, (1888, 23), f"Frame / batch {index:,} / 2,400", 23, MUTED, anchor="ra")
        text(draw, (1888, 61), f"100 images / batch  |  {index * 100:,} images seen", 18, MUTED, anchor="ra")
        text(draw, (1888, 98), "11,337 parameters = 11,008 kernel values + 256 code components + 73 biases", 16, MUTED, anchor="ra")
        self._flow(image, draw, values)
        self._metrics(draw, index, values)
        self._weights(image, draw, index, values)
        self._codebook(draw, index, values)
        if index == 2400:
            footer = (f"Final test MSE {self.test_metrics['mse']:.5f}  /  "
                      f"{self.test_metrics['codes_used']}/32 codes  /  perplexity {self.test_metrics['perplexity']:.2f}")
        else:
            footer = (f"Live monitor: {values['monitor_codes_used']}/32 codes  /  "
                      f"perplexity {values['monitor_perplexity']:.2f}  /  usage diversity, not reconstruction quality")
        text(draw, (1888, 1055), footer, 14, MUTED, anchor="rm")
        text(draw, (34, 1055), "One probe / 24 advancing batches  |  32 x 8 heatmap: embedding components, not image patches", 13, MUTED, anchor="lm")
        if index <= 3 * FILM_STANDARD["fps"]:
            _panel(draw, (287, 291, 811, 416))
            text(draw, (311, 311), "One frame = one completed batch", 24, bold=True)
            text(draw, (311, 351), "49 positions choose from 32 learned vectors", 19, CYAN)
            text(draw, (311, 385), "Same digit for 24 frames / model keeps advancing", 16, MUTED)
        draw.rectangle((0, 1072, 1919, 1079), fill=BORDER)
        draw.rectangle((0, 1072, max(0, 1920 * index / 2400 - .5), 1079), fill=CYAN)
        return image

    def frame(self, checkpoint_index, probe_index=None):
        """Convenience hook with the production one-second probe schedule."""
        index = _index(checkpoint_index)
        return self.film_frame(index, ((index - 1) // PROBE_HOLD_FRAMES) % 20
                               if probe_index is None else probe_index)


def load_renderer(root: Path, episode: int = 7) -> dict:
    """Return the same render/checkpoints/cache_path/workers/verify API as Ep6."""
    if type(episode) is not int or episode != 7:
        raise ValueError("The VQ-VAE adapter supports only Episode 07.")
    root = Path(root).resolve()
    folder = root / "episode-07-mnist-vqvae"
    model_path, cache_path = folder / "vqvae.py", folder / "code" / "verified_run.pt"
    film_path = root / "film_standard.json"
    source_paths = (model_path, film_path, cache_path, Path(__file__).resolve(),
                    Path(curve_backend.__file__).resolve(), Path(native.__file__).resolve())
    before = {str(path): _sha256(path) for path in source_paths if path.is_file()}
    module = _model_module(model_path)
    cached = module.load_run(cache_path)
    _require(json.loads(film_path.read_text(encoding="utf-8")) == FILM_STANDARD, "Shared film standard changed.")
    _require(cached.get("source_fingerprint") == module.source_fingerprint(root), "Source fingerprint mismatch.")
    with torch.random.fork_rng(devices=[]):
        model = module._new_model().cpu().eval()
    _require(isinstance(model, module.VQVAE), "_new_model must return VQVAE.")
    _validate_contract(cached, model)
    source_hashes = {str(path): _sha256(path) for path in source_paths}
    _require(before == source_hashes, "A source or cache changed during replay loading.")
    replay = VQVAEReplay(model, cached, load_curve_rasterizer())
    schedule = tuple(range(1, 2401))
    probes = tuple(((index - 1) // PROBE_HOLD_FRAMES) % 20 for index in schedule)

    def render(index):
        index = _index(index)
        image = replay.film_frame(index, probes[index - 1])
        _require(image.size == SIZE and image.mode == "RGB", "Expected native 3840 x 2160 RGB.")
        return image

    def verify():
        _require(all(_sha256(path) == source_hashes[str(path)] for path in source_paths),
                 "A source or cache changed after replay loading.")
        return {"episode": 7, "size": SIZE, "fps": 24, "seconds": 100, "batch_size": 100,
                "frame_count": 2400, "checkpoint_count": len(replay.checkpoints),
                "frame_schedule": schedule, "probe_sequence": probes, "probe_hold_frames": 24,
                "intro_held_frames": 0, "workers": 1, "weight_counts": WEIGHT_COUNTS,
                "learned_weight_count": 11264, "kernel_coefficient_count": 11008,
                "embedding_component_count": 256, "parameter_count": 11337, "bias_count": 73,
                "native_rasterizer": True, "native_stroke_pixels": 3,
                "weight_order": "Conv (out,in,ky,kx); ConvTranspose (in,out,ky,kx); C row-major",
                "weight_representation": "one curve per unique shared kernel coefficient; 256 embedding cells; 73 bias cells",
                "weight_scales": tuple(map(float, replay.weight_scales)),
                "motion_scales": tuple(map(float, replay.motion_scales)),
                "embedding_scale": replay.embedding_scale, "usage_scale": replay.usage_scale,
                "motion_calibration": "whole-run RMS of all adjacent-batch coefficient deltas",
                "activation_scales": dict(replay.activation_scales),
                "activation_calibration": "20 held-out validation probes at 0,120,...,2400; no test data",
                "code_colours": CODE_COLOURS, "source_fingerprint": cached["source_fingerprint"],
                "cache_sha256": source_hashes[str(cache_path)], "source_sha256": dict(source_hashes),
                "test_metrics": dict(replay.test_metrics)}

    return {"render": render, "checkpoints": cached["checkpoints"], "cache_path": cache_path,
            "cache_sha256": source_hashes[str(cache_path)], "workers": 1, "replay": replay, "verify": verify}
