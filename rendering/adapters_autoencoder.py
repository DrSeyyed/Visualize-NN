"""Episode 06 weight/reconstruction replay, rasterized directly at native 4K.

Only the tracked, inference-safe ``autoencoder.py`` supplies the model and
validated local cache loader. No training, dataset download, encoding, audio,
or publishing is performed. Every film frame advances one completed batch;
the same fixed-noise probe is held for 24 advancing batch states.
"""
from __future__ import annotations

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
LAYER_SIZES = (784, 32, 16, 32, 784)
WEIGHT_NAMES = tuple(f"layers.{i}.weight" for i in range(4))
WEIGHT_COUNTS = (25088, 512, 512, 25088)
PROBE_HOLD_FRAMES = 24
BG, PANEL, BORDER = "#0b101b", "#131c2c", "#29364b"
INK, MUTED = "#f0f4ff", "#a9b9d5"
CYAN, CORAL, VIOLET, GOLD = "#5eead4", "#ff827b", "#bdabff", "#ffc77e"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _model_module(path: Path):
    """Import the tracked model by filepath without writing to its directory."""
    if not path.is_file():
        raise FileNotFoundError(f"Episode 06 model is not available yet: {path}")
    name = "_episode06_native_model_" + hashlib.sha256(
        (str(path) + _sha256(path)).encode("utf-8")).hexdigest()[:20]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import Episode 06 model: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # Supports model definitions using dataclasses.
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


def _metric(value, name, *, optional=False):
    if optional and value is None:
        return
    _require(isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_))
             and math.isfinite(float(value)) and 0 <= float(value) <= 1,
             f"Invalid {name}; expected finite pixel MSE in [0, 1].")


def _validate_contract(cached, model):
    """Check rendering assumptions in addition to the model's own load_run QA."""
    _require(isinstance(cached, dict), "load_run must return a validated run dictionary.")
    _require(cached.get("film_standard") == FILM_STANDARD,
             "Episode 06 requires 2,400 batches of 100 / 24 fps / 100 seconds.")
    _require(isinstance(cached.get("source_fingerprint"), str) and bool(cached["source_fingerprint"]),
             "Missing validated model/source fingerprint.")
    _require(isinstance(cached.get("config"), dict), "Missing recorded training config.")
    expected = model.state_dict()
    shapes = {name: shape for i, (a, b) in enumerate(zip(LAYER_SIZES[:-1], LAYER_SIZES[1:]))
              for name, shape in ((f"layers.{i}.weight", (b, a)), (f"layers.{i}.bias", (b,)))}
    _require(set(expected) == set(shapes) and all(tuple(expected[k].shape) == shape
                                                for k, shape in shapes.items()),
             "Expected four biased linear layers, 784 -> 32 -> 16 -> 32 -> 784.")
    _require(sum(p.numel() for p in model.parameters()) == 52064,
             "Expected 51,200 weights and 864 biases.")
    checkpoints = cached.get("checkpoints")
    _require(isinstance(checkpoints, list) and len(checkpoints) == 2401,
             "Expected the initial reference plus 2,400 completed batch states.")
    for index, checkpoint in enumerate(checkpoints):
        _require(isinstance(checkpoint, dict) and type(checkpoint.get("step")) is int
                 and checkpoint["step"] == index and type(checkpoint.get("batch_size")) is int
                 and checkpoint["batch_size"] == 100 and type(checkpoint.get("images_seen")) is int
                 and checkpoint["images_seen"] == index * 100,
                 f"Invalid batch metadata at checkpoint {index}.")
        for key in ("monitor_mse", "training_loss", "batch_loss"):
            _require(key in checkpoint, f"Checkpoint {index} is missing {key}.")
            _metric(checkpoint[key], f"checkpoint {index} {key}",
                    optional=index == 0 and key != "monitor_mse")
        _metric(checkpoint.get("full_val_mse"), f"checkpoint {index} full_val_mse", optional=True)
        state = checkpoint.get("state")
        _require(isinstance(state, dict) and set(state) == set(expected),
                 f"Checkpoint {index} state keys do not match the tracked model.")
        for name, shape in shapes.items():
            tensor = state[name]
            _require(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu"
                     and tensor.dtype == torch.float32 and tuple(tensor.shape) == shape
                     and not tensor.requires_grad,
                     f"Invalid CPU float32 tensor {name} at checkpoint {index}.")
    for key, count in (("probe_clean", 20), ("probe_noisy", 20),
                       ("monitor_clean", 256), ("monitor_noisy", 256)):
        pixels = cached.get(key)
        _require(isinstance(pixels, torch.Tensor) and pixels.device.type == "cpu"
                 and pixels.dtype == torch.float32 and tuple(pixels.shape) == (count, 784)
                 and bool(torch.isfinite(pixels).all())
                 and bool(((pixels >= 0) & (pixels <= 1)).all()), f"Invalid fixed {key} pixels.")
    labels = cached.get("probe_y")
    _require(isinstance(labels, torch.Tensor) and labels.device.type == "cpu"
             and labels.dtype == torch.int64 and tuple(labels.shape) == (20,)
             and bool(((labels >= 0) & (labels <= 9)).all()), "Invalid fixed probe labels.")
    history = cached.get("history")
    _require(isinstance(history, list) and all(isinstance(item, dict) for item in history),
             "Missing full-validation history.")
    steps = [item.get("step") for item in history]
    _require(steps in (list(range(0, 2401, 120)), list(range(120, 2401, 120)))
             and all(type(step) is int for step in steps),
             "Full-validation history must cover every 120 batches.")
    for item in history:
        checkpoint = checkpoints[item["step"]]
        _metric(item.get("validation_mse"), "full-validation MSE")
        _require(item.get("training_loss") == checkpoint["training_loss"],
                 "Validation history and checkpoint training MSE disagree.")
        if checkpoint.get("full_val_mse") is not None:
            _require(item["validation_mse"] == checkpoint["full_val_mse"],
                     "Validation history and checkpoint full-validation MSE disagree.")
    metrics = cached.get("test_metrics")
    _require(isinstance(metrics, dict), "Missing final test metrics.")
    for key in ("mse", "noisy_mse"):
        _metric(metrics.get(key), f"final test {key}")


@lru_cache(maxsize=48)
def font(size, bold=False):
    """Physical-resolution fonts paired with Draw4K's logical coordinates."""
    pixels = round((size + 1 if size <= 31 else size) * SCALE)
    names = ("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    for name in names:
        directory = (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" if os.name == "nt"
                     else Path("/usr/share/fonts/truetype/dejavu"))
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


def _activity_colour(value, scale, hue=VIOLET):
    strength = min(1., abs(float(value)) / max(1e-12, float(scale))) ** .65
    return tuple(np.rint(_rgb("#18253a") + strength * (
        _rgb(CORAL if value < 0 else hue) - _rgb("#18253a"))).astype(int))


def _digit_patch(image, pixels, xy, size):
    """The only resize site: a 28x28 digit, nearest-neighbor at native size."""
    digit = Image.fromarray(np.clip(np.rint(np.asarray(pixels).reshape(28, 28) * 255),
                                   0, 255).astype(np.uint8)).convert("RGB")
    patch = digit.resize((round(size * SCALE), round(size * SCALE)), Image.Resampling.NEAREST)
    image.paste(patch, tuple(round(value * SCALE) for value in xy))
    patch.close()
    digit.close()


def _index(value, *, lower=1, upper=2400):
    if isinstance(value, (bool, np.bool_)):
        raise IndexError("Choose an integer completed batch from 1 through 2400.")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise IndexError("Choose an integer completed batch from 1 through 2400.") from error
    if not lower <= result <= upper:
        raise IndexError(f"Choose an index from {lower} through {upper}.")
    return result


class AutoencoderReplay:
    """Single-worker replay; model state changes only to recorded checkpoints."""

    def __init__(self, model, cached, rasterize):
        self.model, self.rasterize = model, rasterize
        self.checkpoints, self.history = cached["checkpoints"], cached["history"]
        self.probe_noisy, self.probe_clean, self.probe_y = (
            cached[name] for name in ("probe_noisy", "probe_clean", "probe_y"))
        self.monitor_noisy, self.monitor_clean = cached["monitor_noisy"], cached["monitor_clean"]
        self.test_metrics = dict(cached["test_metrics"])
        self.weight_counts, self.parameter_count, self.bias_count = WEIGHT_COUNTS, 52064, 864
        self.steps = np.arange(2401)
        self.live_monitor_mse = np.array([c["monitor_mse"] for c in self.checkpoints], dtype=np.float64)
        self.best_monitor_mse = np.minimum.accumulate(self.live_monitor_mse)
        self.train_mse = np.array([np.nan if c["training_loss"] is None else c["training_loss"]
                                  for c in self.checkpoints], dtype=np.float64)
        validation = {item["step"]: item["validation_mse"] for item in self.history}
        validation.update({c["step"]: c["full_val_mse"] for c in self.checkpoints
                           if c.get("full_val_mse") is not None})
        self.validation_points = tuple(sorted(validation.items()))
        self.monitor_scale = max(1e-6, float(self.live_monitor_mse.max()),
                                 *(value for _, value in self.validation_points)) * 1.08
        self.train_scale = max(1e-6, float(np.nanmax(self.train_mse))) * 1.08
        self.positions = (
            np.array([(80 + 8 * col, 314 + 8 * row) for row in range(28) for col in range(28)], np.float32),
            np.array([(500, 270 + 11.2 * unit) for unit in range(32)], np.float32),
            np.array([(736, 306 + 18 * unit) for unit in range(16)], np.float32),
            np.array([(972, 270 + 11.2 * unit) for unit in range(32)], np.float32),
            np.array([(1176 + 8 * col, 314 + 8 * row) for row in range(28) for col in range(28)], np.float32),
        )
        self.bends = (44., 32., 32., 44.)
        self.t = np.linspace(0, 1, 33, dtype=np.float32)
        self.profile = 4 * self.t * (1 - self.t)
        self.geometry = []
        for left, right in zip(self.positions[:-1], self.positions[1:]):
            # Torch Linear stores (out, in): flattened input index varies fastest.
            starts = np.tile(left, (len(right), 1))
            ends = np.repeat(right, len(left), axis=0)
            self.geometry.append(starts[:, None, :] + (ends - starts)[:, None, :] * self.t[None, :, None])
        self._calibrate_weights()
        self._calibrate_activations()

    def _calibrate_weights(self):
        """Whole-run scales, using every weight/delta without a motion cache."""
        self.weight_scales = np.zeros(4, np.float64)
        squares = np.zeros(4, np.float64)
        for index, checkpoint in enumerate(self.checkpoints):
            for gap, name in enumerate(WEIGHT_NAMES):
                weights = checkpoint["state"][name].numpy()
                maximum = float(np.abs(weights).max())
                _require(math.isfinite(maximum), f"Non-finite recorded weights at batch {index}.")
                self.weight_scales[gap] = max(self.weight_scales[gap], maximum)
                if index:
                    delta = weights - self.checkpoints[index - 1]["state"][name].numpy()
                    squares[gap] += np.sum(np.square(delta, dtype=np.float64))
        self.weight_scales = np.maximum(self.weight_scales, 1e-12)
        self.motion_scales = np.maximum(np.sqrt(squares / (2400 * np.array(WEIGHT_COUNTS))), 1e-12)
        _require(bool(np.isfinite(self.motion_scales).all()), "Non-finite recorded batch motion.")

    def _features(self, pixels):
        values = self.model.forward_features(pixels)
        _require(isinstance(values, (list, tuple)) and len(values) == 5,
                 "forward_features must return input, encoder, latent, decoder, reconstruction.")
        for value, size in zip(values, LAYER_SIZES):
            _require(isinstance(value, torch.Tensor) and value.device.type == "cpu"
                     and tuple(value.shape) == (len(pixels), size)
                     and bool(torch.isfinite(value).all()), "Invalid model activation vector.")
        _require(torch.equal(values[0], pixels.flatten(1)),
                 "The network input must be the cached noisy image, without normalization changes.")
        _require(bool(((values[-1] >= 0) & (values[-1] <= 1)).all()),
                 "Reconstruction pixels must be in [0, 1].")
        return values

    def _calibrate_activations(self):
        """Fixed maxima over every full-validation checkpoint and all 20 probes."""
        self.activation_scales = np.ones(5, np.float64)
        self.activation_scales[1:4] = 1e-12
        with torch.inference_mode():
            for index in range(0, 2401, 120):
                self.model.load_state_dict(self.checkpoints[index]["state"], strict=True)
                features = self._features(self.probe_noisy)
                if index == 0:
                    self.initial_reconstructions = features[-1].numpy().copy()
                for layer in range(1, 4):
                    self.activation_scales[layer] = max(self.activation_scales[layer],
                                                        float(features[layer].abs().max()))
        self.model.load_state_dict(self.checkpoints[0]["state"], strict=True)

    def frame_schedule(self):
        return np.arange(1, 2401)

    def curve_data(self, checkpoint_index, gap):
        """All edges in Torch (out, in) order; native int32 path coordinates."""
        checkpoint_index = _index(checkpoint_index)
        gap = _index(gap, lower=0, upper=3)
        name = WEIGHT_NAMES[gap]
        weights = self.checkpoints[checkpoint_index]["state"][name].numpy().ravel()
        previous = self.checkpoints[checkpoint_index - 1]["state"][name].numpy().ravel()
        magnitude = np.clip(np.abs(weights) / self.weight_scales[gap], 0, 1)
        rate = np.abs(weights - previous) / self.motion_scales[gap]
        opacity = 12 + 64 * magnitude ** .65 + 110 * rate / (1 + rate)
        paths = self.geometry[gap].copy()
        paths[:, :, 1] += (-np.sign(weights) * self.bends[gap] * magnitude ** .46)[:, None] * self.profile
        native_paths = np.rint(paths * SCALE).astype(np.int32).reshape(len(weights), -1)
        styles = np.where(weights > 0, 1, np.where(weights < 0, 2, 0)).astype(np.uint8)
        return native_paths, styles, np.clip(opacity, 0, 255).astype(np.uint8)

    def frame_values(self, checkpoint_index, probe_index):
        checkpoint_index = _index(checkpoint_index, lower=0)
        probe_index = _index(probe_index, lower=0, upper=19)
        checkpoint = self.checkpoints[checkpoint_index]
        self.model.load_state_dict(checkpoint["state"], strict=True)
        with torch.inference_mode():
            features = tuple(value[0].numpy().copy() for value in self._features(
                self.probe_noisy[probe_index:probe_index + 1]))
        clean = self.probe_clean[probe_index].numpy().copy()
        initial = self.initial_reconstructions[probe_index]
        return {"features": features, "clean": clean, "probe_index": probe_index,
                "digit": int(self.probe_y[probe_index]), "initial_reconstruction": initial,
                "probe_mse": float(np.mean((features[-1] - clean) ** 2)),
                "noisy_mse": float(np.mean((features[0] - clean) ** 2)),
                "initial_mse": float(np.mean((initial - clean) ** 2)),
                "monitor_mse": checkpoint["monitor_mse"],
                "best_monitor_mse": float(self.best_monitor_mse[checkpoint_index]),
                "training_loss": checkpoint["training_loss"]}

    def _network(self, image, draw, index, values):
        _panel(draw, (32, 150, 1440, 700))
        for x, title, subtitle in ((188, "NOISY INPUT", "784 pixels / 28 x 28"),
                                   (500, "ENCODER", "32 activations"),
                                   (736, "BOTTLENECK", "16 activations"),
                                   (972, "DECODER", "32 activations"),
                                   (1284, "RECONSTRUCTION", "784 pixels / 28 x 28")):
            text(draw, (x, 174), title, 19, bold=True, anchor="ma")
            text(draw, (x, 208), subtitle, 16, MUTED, anchor="ma")
        masks = np.zeros((3, SIZE[1], SIZE[0]), np.uint8)
        for gap, count in enumerate(WEIGHT_COUNTS):
            paths, styles, alphas = self.curve_data(index, gap)
            self.rasterize(masks, SIZE[0], SIZE[1], paths, styles, alphas, count, len(self.t))
        masks = thicken_masks(masks)
        for mask, colour in zip(masks, (MUTED, CYAN, CORAL)):
            image.paste(colour, (0, 0), Image.fromarray(mask))
        for layer, (positions, features) in enumerate(zip(self.positions, values["features"])):
            for (x, y), value in zip(positions, features):
                if layer in (0, 4):
                    intensity = round(float(value) * 255)
                    draw.rectangle((x - 2.6, y - 2.6, x + 2.6, y + 2.6),
                                   fill=(intensity,) * 3, outline="#53647e", width=.5)
                else:
                    radius = 5.5 if layer == 2 else 4.2
                    draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                                 fill=_activity_colour(value, self.activation_scales[layer]),
                                 outline="#8295b5", width=.7)
            if layer == 2:
                for unit, (x, y) in enumerate(positions):
                    text(draw, (x + 10, y), f"{unit + 1:02d}", 10, MUTED, anchor="lm")
        for x, count in zip((373, 618, 854, 1091), WEIGHT_COUNTS):
            text(draw, (x, 635), f"{count:,} weights", 16, MUTED, anchor="ma")
        text(draw, (58, 669), "51,200 curves", 17, bold=True)
        text(draw, (248, 669), "+ positive", 17, CYAN)
        text(draw, (392, 669), "- negative", 17, CORAL)
        text(draw, (553, 669), "Bend: |weight|  /  brightness: magnitude + batch change", 17, MUTED)

    def _plot(self, draw, box, series, index, ymax, *, markers=()):
        left, top, right, bottom = box
        for fraction in (0., .5, 1.):
            y = bottom - fraction * (bottom - top)
            draw.line((left, y, right, y), fill=BORDER, width=1)
            text(draw, (left - 8, y), f"{fraction * ymax:.2f}", 12, MUTED, anchor="rm")

        def coordinate(step, value):
            return (left + step / 2400 * (right - left),
                    bottom - value / ymax * (bottom - top))

        for observations, colour, width in series:
            points = [coordinate(step, value) for step, value in enumerate(observations[:index + 1])
                      if math.isfinite(value)]
            if len(points) >= 2:
                draw.line(points, fill=colour, width=width)
            if points:
                x, y = points[-1]
                draw.ellipse((x - 2.8, y - 2.8, x + 2.8, y + 2.8), fill=colour)
        for step, value in markers:
            if step <= index:
                x, y = coordinate(step, value)
                draw.ellipse((x - 3.5, y - 3.5, x + 3.5, y + 3.5), fill=GOLD)
        text(draw, (left, bottom + 7), "0", 12, MUTED)
        text(draw, (right, bottom + 7), "2,400 batches", 12, MUTED, anchor="ra")

    def _metrics(self, draw, index, values):
        _panel(draw, (1460, 150, 1888, 1040))
        text(draw, (1484, 174), "RECONSTRUCTION MSE", 21, bold=True)
        text(draw, (1484, 212), "Lower is better / fixed 256-image monitor", 16, MUTED)
        text(draw, (1484, 249), f"Best {values['best_monitor_mse']:.5f}", 30, CYAN, True)
        text(draw, (1484, 295), f"Live {values['monitor_mse']:.5f}", 20, MUTED)
        self._plot(draw, (1528, 342, 1858, 452),
                   ((self.live_monitor_mse, MUTED, 1), (self.best_monitor_mse, CYAN, 2.5)),
                   index, self.monitor_scale, markers=self.validation_points)
        text(draw, (1484, 493), "Gold dots: full-validation MSE", 16, GOLD)
        text(draw, (1484, 540), "TRAINING MSE / EMA", 20, bold=True)
        loss = values["training_loss"]
        text(draw, (1862, 576), "--" if loss is None else f"{loss:.5f}",
             25, VIOLET, True, anchor="ra")
        self._plot(draw, (1528, 617, 1858, 706), ((self.train_mse, VIOLET, 2.5),),
                   index, self.train_scale)
        text(draw, (1484, 750), "LATENT ACTIVITY / 16 VALUES", 19, bold=True)
        baseline, height = 851, 63
        for unit, value in enumerate(values["features"][2]):
            x = 1490 + unit * 23
            strength = min(1., abs(float(value)) / self.activation_scales[2])
            draw.rectangle((x, baseline - height, x + 14, baseline), fill="#1c2940")
            if strength:
                draw.rectangle((x, baseline - height * strength, x + 14, baseline),
                               fill=_activity_colour(value, self.activation_scales[2]))
            text(draw, (x + 7, baseline + 7), str(unit + 1), 9, MUTED, anchor="ma")
        text(draw, (1484, 891), "Fixed activation / weight / motion scales", 15, MUTED)
        if index == 2400:
            text(draw, (1484, 930), f"Final test MSE  {self.test_metrics['mse']:.5f}", 21, CYAN, True)
            text(draw, (1484, 967), f"Noisy baseline  {self.test_metrics['noisy_mse']:.5f}", 19, MUTED)
            baseline_mse = self.test_metrics["noisy_mse"]
            if baseline_mse > 0:
                reduction = 1 - self.test_metrics["mse"] / baseline_mse
                text(draw, (1484, 1001), f"MSE reduction  {reduction:.1%}", 18,
                     CYAN if reduction >= 0 else CORAL)
        else:
            text(draw, (1484, 936), "Same noisy digit for 24 batch frames", 17, MUTED)
            text(draw, (1484, 972), "Every frame advances the model", 17, MUTED)
            text(draw, (1484, 1007), "Final test comparison at batch 2,400", 16, MUTED)

    def _comparison(self, image, draw, values):
        _panel(draw, (32, 716, 1440, 1040))
        for x in (506, 978):
            draw.line((x, 740, x, 1016), fill=BORDER, width=1)
        for x, title, subtitle in (
            (64, "NOISY INPUT", f"Digit {values['digit']} / fixed probe {values['probe_index'] + 1:02d} of 20"),
            (536, "CLEAN TARGET", "The goal / not the network input"),
            (1008, "RECONSTRUCTED", f"Probe MSE {values['probe_mse']:.5f}"),
        ):
            text(draw, (x, 737), title, 23, bold=True)
            text(draw, (x, 775), subtitle, 17, MUTED)
        for pixels, x in ((values["features"][0], 64), (values["clean"], 536),
                          (values["features"][-1], 1008)):
            _digit_patch(image, pixels, (x, 815), 196)
        text(draw, (284, 837), "Input MSE", 18, MUTED)
        text(draw, (284, 871), f"{values['noisy_mse']:.5f}", 27, CORAL, True)
        text(draw, (284, 932), "Noise stays fixed", 16, MUTED)
        text(draw, (284, 962), "Model keeps learning", 16, MUTED)
        text(draw, (756, 844), "Clean pixels", 19, MUTED)
        text(draw, (756, 878), "for comparison", 18, MUTED)
        text(draw, (756, 944), "Input/output range", 16, MUTED)
        text(draw, (756, 975), "0 black  /  1 white", 16, MUTED)
        text(draw, (1228, 818), "UNTRAINED", 17, MUTED, True)
        _digit_patch(image, values["initial_reconstruction"], (1228, 854), 112)
        text(draw, (1228, 987), f"MSE {values['initial_mse']:.5f}", 17, MUTED)

    def film_frame(self, checkpoint_index, probe_index):
        index = _index(checkpoint_index)
        values = self.frame_values(index, probe_index)
        checkpoint = self.checkpoints[index]
        image = Image.new("RGB", SIZE, BG)
        draw = Draw4K(image)
        text(draw, (36, 22), "VISUALIZE NN / EPISODE 06 / 4K", 23, CYAN, True)
        text(draw, (34, 62), "Learning to reconstruct", 44, bold=True)
        text(draw, (1888, 28), f"Frame / batch {index:,} / 2,400", 25, MUTED, anchor="ra")
        text(draw, (1888, 73), f"100 images / batch  |  {checkpoint['images_seen']:,} images seen", 19, MUTED, anchor="ra")
        text(draw, (1888, 110), "784 -> 32 -> 16 -> 32 -> 784  /  52,064 parameters", 17, MUTED, anchor="ra")
        self._network(image, draw, index, values)
        self._metrics(draw, index, values)
        self._comparison(image, draw, values)
        if index <= 3 * FILM_STANDARD["fps"]:
            # Overlay only: batch states keep advancing underneath, with no hold.
            _panel(draw, (350, 352, 1122, 493))
            text(draw, (384, 373), "One frame = one completed training batch", 28, bold=True)
            text(draw, (384, 421), "100 images / 2,400 batches / 100 seconds", 23, CYAN)
            text(draw, (384, 461), "Same digit for 1 second / 24 distinct model updates", 19, MUTED)
        draw.rectangle((0, 1066, 1919, 1079), fill=BORDER)
        draw.rectangle((0, 1066, max(0, 1920 * index / 2400 - .5), 1079), fill=CYAN)
        return image


def load_renderer(root: Path, episode: int = 6) -> dict:
    """Return render(1..2400), recorded checkpoints, cache path and workers=1.

    ``verify()`` rehashes all sources/cache and reports scales, counts and the
    complete frame/probe schedules. Source validation is delegated first to
    the tracked model module's ``load_run``; no training fallback exists.
    """
    if type(episode) is not int or episode != 6:
        raise ValueError("The autoencoder adapter supports only Episode 06.")
    root = Path(root).resolve()
    directory = root / "episode-06-mnist-autoencoder"
    model_path = directory / "autoencoder.py"
    cache_path = directory / "code" / "verified_run.pt"
    film_path = root / "film_standard.json"
    source_paths = (model_path, film_path, cache_path, Path(__file__).resolve(),
                    Path(curve_backend.__file__).resolve(), Path(native.__file__).resolve())
    before = {str(path): _sha256(path) for path in source_paths if path.is_file()}
    module = _model_module(model_path)
    # This is the training agent's authoritative validation/fingerprint protocol.
    cached = module.load_run(cache_path)
    _require(json.loads(film_path.read_text(encoding="utf-8")) == FILM_STANDARD,
             "The shared film standard does not match the approved Episode 06 schedule.")
    with torch.random.fork_rng(devices=[]):
        model = module.DenoisingAutoencoder().cpu().eval()
    _validate_contract(cached, model)
    source_hashes = {str(path): _sha256(path) for path in source_paths}
    _require(before == source_hashes, "A model, source or cache changed during replay loading.")
    replay = AutoencoderReplay(model, cached, load_curve_rasterizer())
    schedule = tuple(range(1, 2401))
    probes = tuple(((index - 1) // PROBE_HOLD_FRAMES) % 20 for index in schedule)

    def render(index):
        index = _index(index)
        image = replay.film_frame(index, probes[index - 1])
        _require(image.size == SIZE and image.mode == "RGB", "Expected a native 3840x2160 RGB frame.")
        return image

    def verify():
        _require(all(_sha256(path) == source_hashes[str(path)] for path in source_paths),
                 "A model, source or cache changed after replay loading.")
        return {"episode": 6, "size": SIZE, "fps": 24, "seconds": 100,
                "batch_size": 100, "frame_count": 2400, "checkpoint_count": len(replay.checkpoints),
                "frame_schedule": schedule, "probe_sequence": probes,
                "probe_hold_frames": PROBE_HOLD_FRAMES, "intro_held_frames": 0,
                "weight_counts": WEIGHT_COUNTS, "learned_weight_count": 51200,
                "parameter_count": 52064, "bias_count": 864, "native_rasterizer": True,
                "native_stroke_pixels": 3, "weight_order": "Torch (out, in), C row-major",
                "weight_scales": tuple(map(float, replay.weight_scales)),
                "motion_scales": tuple(map(float, replay.motion_scales)),
                "motion_calibration": "whole-run RMS of every adjacent-batch weight delta",
                "activation_scales": tuple(map(float, replay.activation_scales)),
                "activation_calibration": "all 20 noisy probes at checkpoints 0, 120, ..., 2400",
                "source_fingerprint": cached["source_fingerprint"],
                "cache_sha256": source_hashes[str(cache_path)], "source_sha256": dict(source_hashes),
                "test_metrics": dict(replay.test_metrics), "workers": 1}

    return {"render": render, "checkpoints": cached["checkpoints"], "cache_path": cache_path,
            "cache_sha256": source_hashes[str(cache_path)], "workers": 1,
            "replay": replay, "verify": verify}
