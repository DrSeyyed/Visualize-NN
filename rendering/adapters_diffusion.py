"""Episode 08: native 4K, inference-only replay of unconditional diffusion.

Every encoded frame uses its own completed training-batch state and a fresh
32-step call to the model module's deterministic DDIM sampler. Cached Gaussian
starts rotate once per 24 advancing states. Nothing here trains or downloads.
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
from torch import nn

from . import curve_backend, native
from .curve_backend import load_curve_rasterizer
from .native import Draw4K, SCALE, SIZE, thicken_masks


FILM_STANDARD = {"batch_size": 100, "fps": 24, "seconds": 100,
                 "updates": 2400, "checkpoint_every_updates": 1}
NOISE_HOLD_FRAMES, GENERATION_STARTS, DDIM_STEPS, DIFFUSION_STEPS = 24, 4, 32, 200
CONV_SHAPES = ((16, 1, 3, 3), (32, 16, 4, 4), (32, 32, 3, 3),
               (32, 32, 3, 3), (32, 32, 3, 3), (32, 16, 4, 4),
               (16, 32, 3, 3), (1, 16, 3, 3))
FEATURE_SHAPES = {"input": (1, 28, 28), "time_embedding": (32,),
                  "encoder": (16, 28, 28), "down": (32, 14, 14),
                  "mid_base": (32, 14, 14), "mid_branch1": (32, 14, 14),
                  "mid_residual1": (32, 14, 14), "mid_branch2": (32, 14, 14),
                  "mid": (32, 14, 14), "up": (16, 28, 28),
                  "merged": (16, 28, 28), "v_pred": (1, 28, 28),
                  "noise_pred": (1, 28, 28)}
BG, PANEL, BORDER = "#0b101b", "#131c2c", "#29364b"
INK, MUTED = "#f0f4ff", "#a9b9d5"
CYAN, CORAL, VIOLET, GOLD = "#5eead4", "#ff827b", "#bdabff", "#ffc77e"
MATRIX_ORIGIN = (1484, 676)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _model_module(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Episode 08 model is not available yet: {path}")
    name = "_episode08_native_model_" + hashlib.sha256(
        (str(path) + _sha256(path)).encode("utf-8")).hexdigest()[:20]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import Episode 08 model: {path}")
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
        raise IndexError("Choose an integer recorded index.")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise IndexError("Choose an integer recorded index.") from error
    if not lower <= result <= upper:
        raise IndexError(f"Choose an index from {lower} through {upper}.")
    return result


def _metric(value, name, *, optional=False):
    if optional and value is None:
        return
    _require(isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_))
             and math.isfinite(float(value)) and float(value) >= 0, f"Invalid {name}.")


def _tensor(value, shape, name, *, dtype=torch.float32, pixels=False):
    _require(isinstance(value, torch.Tensor) and value.device.type == "cpu"
             and value.dtype == dtype and tuple(value.shape) == shape
             and not value.requires_grad and bool(torch.isfinite(value).all()), f"Invalid {name}.")
    if pixels:
        _require(bool(((value >= 0) & (value <= 1)).all()), f"Invalid {name} pixel range.")


def _parameter_groups(model):
    """Classify every authoritative trainable value, without guessed totals."""
    convs = [(name, layer) for name, layer in model.named_modules()
             if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d))]
    matrices = [(name + ".weight", layer) for name, layer in model.named_modules()
                if isinstance(layer, nn.Linear)]
    vectors = [(name, parameter) for name, parameter in model.named_parameters() if parameter.ndim == 1]
    accounted = {name + ".weight" for name, _ in convs} | {name for name, _ in matrices} | {
        name for name, _ in vectors}
    _require(accounted == {name for name, _ in model.named_parameters()},
             "Every trainable parameter must have a curve, matrix cell or affine/bias cell.")
    _require(tuple(tuple(layer.weight.shape) for _, layer in convs) == CONV_SHAPES
             and isinstance(convs[5][1], nn.ConvTranspose2d)
             and all(isinstance(layer, nn.Conv2d) for _, layer in convs[:5] + convs[6:])
             and convs[3][1].dilation == (2, 2) and convs[4][1].dilation == (4, 4),
             "Expected the contracted two-scale 16/32-channel TinyUNet.")
    _require(len(matrices) <= 8, "Time-conditioning panel supports up to eight learned matrices.")
    return convs, matrices, vectors


def _validate_contract(cached, model):
    """Render-specific audit, following the module's authoritative load_run."""
    _require(isinstance(cached, dict) and cached.get("film_standard") == FILM_STANDARD,
             "Episode 08 requires 2,400 batches of 100 / 24 fps / 100 seconds.")
    _require(isinstance(cached.get("config"), dict) and isinstance(cached.get("data_split"), dict),
             "Missing recorded config/data split.")
    _require(cached["config"].get("loss") == "v_mse" and cached["config"].get("parameterization") == "v"
             and cached["config"].get("reported_mse") == "derived_epsilon_mse",
             "Expected v-MSE training with separately reported derived epsilon MSE.")
    _require(all(cached["config"].get(key) == value for key, value in (
        ("generation_seed", 2026), ("generation_size", 8), ("sample_steps", DDIM_STEPS),
        ("timesteps", DIFFUSION_STEPS), ("schedule", "cosine"))), "Generation/schedule contract changed.")
    _require(isinstance(cached.get("source_fingerprint"), str) and bool(cached["source_fingerprint"]),
             "Missing model/source fingerprint.")
    _parameter_groups(model)
    for prefix, count in (("probe", 20), ("monitor", 256)):
        _tensor(cached.get(prefix + "_clean"), (count, 1, 28, 28), prefix + "_clean", pixels=True)
        for suffix in (("noisy", "noise") if prefix == "probe" else ("noise",)):
            _tensor(cached.get(prefix + "_" + suffix), (count, 1, 28, 28), prefix + "_" + suffix)
        timesteps = cached.get(prefix + "_t")
        _tensor(timesteps, (count,), prefix + "_t", dtype=torch.int64)
        _require(bool(((timesteps >= 0) & (timesteps < DIFFUSION_STEPS)).all()), "Diffusion t is in 0..199.")
    _tensor(cached.get("generation_noise"), (8, 1, 28, 28), "generation_noise")
    _require(float(cached["generation_noise"].abs().max()) > 1,
             "Generation starts must preserve the unbounded Gaussian values.")
    expected, previous = model.state_dict(), None
    checkpoints = cached.get("checkpoints")
    _require(isinstance(checkpoints, list) and len(checkpoints) == 2401,
             "Expected step 0 reference plus 2,400 completed training batches.")
    for index, checkpoint in enumerate(checkpoints):
        _require(isinstance(checkpoint, dict) and type(checkpoint.get("step")) is int
                 and checkpoint["step"] == index and type(checkpoint.get("batch_size")) is int
                 and checkpoint["batch_size"] == 100 and type(checkpoint.get("images_seen")) is int
                 and checkpoint["images_seen"] == index * 100, f"Invalid batch metadata at {index}.")
        _metric(checkpoint.get("monitor_mse"), "fixed-noise epsilon MSE")
        for key in ("training_loss", "batch_loss"):
            _require(key in checkpoint, f"Missing {key} at {index}.")
            _metric(checkpoint[key], key, optional=index == 0)
            if index == 0:
                _require(checkpoint[key] is None, "Reference state has no batch loss.")
        _require("full_val_mse" in checkpoint, "Missing full-validation epsilon MSE.")
        _metric(checkpoint["full_val_mse"], "full-validation MSE", optional=index % 120 != 0)
        _require((checkpoint["full_val_mse"] is not None) == (index % 120 == 0),
                 "Full validation must occur exactly every 120 batches including 0.")
        state = checkpoint.get("state")
        _require(isinstance(state, dict) and set(state) == set(expected), "Unexpected raw model state keys.")
        for name, target in expected.items():
            _tensor(state[name], tuple(target.shape), f"{name} at batch {index}", dtype=target.dtype)
            if previous is not None:
                _require(state[name].data_ptr() != previous[name].data_ptr(), "Adjacent checkpoints alias storage.")
        if previous is not None:
            _require(any(not torch.equal(state[name], previous[name]) for name in state),
                     f"Duplicate adjacent raw checkpoint at {index}.")
        previous = state
    history = cached.get("history")
    _require(isinstance(history, list) and len(history) == 21
             and [item.get("step") for item in history] == list(range(0, 2401, 120)),
             "Expected validation history at 0,120,...,2400.")
    for item in history:
        checkpoint = checkpoints[item["step"]]
        _require(item.get("validation_mse") == checkpoint["full_val_mse"]
                 and item.get("training_loss") == checkpoint["training_loss"], "History/checkpoint mismatch.")
    _require(isinstance(cached.get("test_metrics"), dict), "Missing official-test noise MSE.")
    _metric(cached["test_metrics"].get("mse"), "official-test epsilon MSE")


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


def _digit_patch(image, pixels, xy, size, *, internal=False):
    """Display clipping only; never changes a tensor supplied to the sampler."""
    values = np.asarray(pixels).reshape(28, 28)
    if internal:
        values = (values + 3.) / 6.
    digit = Image.fromarray(np.clip(np.rint(values * 255), 0, 255).astype(np.uint8)).convert("RGB")
    patch = digit.resize((round(size * SCALE), round(size * SCALE)), Image.Resampling.NEAREST)
    image.paste(patch, tuple(round(value * SCALE) for value in xy))
    patch.close()
    digit.close()


class DiffusionReplay:
    """One mutable raw-state inference model; exported with workers=1."""

    def __init__(self, module, model, cached, rasterize):
        self.module, self.model, self.rasterize = module, model.cpu().eval(), rasterize
        self.checkpoints, self.history = cached["checkpoints"], cached["history"]
        self.test_metrics = dict(cached["test_metrics"])
        self.probe_clean, self.probe_noisy = cached["probe_clean"], cached["probe_noisy"]
        self.probe_noise, self.probe_t = cached["probe_noise"], cached["probe_t"]
        self.monitor_clean = cached["monitor_clean"]
        self.monitor_noise, self.monitor_t = cached["monitor_noise"], cached["monitor_t"]
        self.monitor_noisy = module.q_sample(2 * self.monitor_clean - 1, self.monitor_t, self.monitor_noise)
        self.generation_noise = cached["generation_noise"]
        self.convs, self.matrices, self.vectors = _parameter_groups(model)
        self.weight_names = tuple(name + ".weight" for name, _ in self.convs)
        self.weight_counts = tuple(layer.weight.numel() for _, layer in self.convs)
        self.parameter_count = sum(parameter.numel() for parameter in model.parameters())
        self.matrix_count = sum(layer.weight.numel() for _, layer in self.matrices)
        self.affine_bias_count = sum(parameter.numel() for _, parameter in self.vectors)
        self.norm_count = sum(parameter.numel() for layer in model.modules() if isinstance(layer, nn.GroupNorm)
                              for parameter in layer.parameters(recurse=False))
        self.bias_count = self.affine_bias_count - self.norm_count
        self.live_monitor_mse = np.array([c["monitor_mse"] for c in self.checkpoints], np.float64)
        self.best_monitor_mse = np.minimum.accumulate(self.live_monitor_mse)
        self.training_objective = np.array([np.nan if c["training_loss"] is None else c["training_loss"]
                                            for c in self.checkpoints], np.float64)
        self.validation_points = tuple((item["step"], item["validation_mse"]) for item in self.history)
        self.monitor_scale = max(1e-6, float(self.live_monitor_mse.max()),
                                 *(value for _, value in self.validation_points)) * 1.08
        self.objective_scale = max(1e-6, float(np.nanmax(self.training_objective))) * 1.08
        self.t = np.linspace(0, 1, 33, dtype=np.float32)
        self.profile, self.bends = 4 * self.t * (1 - self.t), (25., 20., 19., 19., 19., 20., 20., 25.)
        self.positions = tuple(np.array([(x, 817 + (unit - (count - 1) / 2) * spacing)
                                        for unit in range(count)], np.float32)
                               for x, count, spacing in ((66, 1, 0), (186, 16, 8), (306, 32, 4.2),
                                                        (426, 32, 4.2), (546, 32, 4.2), (666, 32, 4.2),
                                                        (786, 32, 4.2), (906, 32, 4.2), (1026, 16, 8),
                                                        (1146, 32, 4.2), (1266, 16, 8),
                                                        (1342, 1, 0), (1414, 1, 0)))
        self.connection_layers = ((0, 1), (1, 2), (2, 3), (3, 4), (5, 6), (7, 8), (9, 10), (10, 11))
        self.geometry, self.coefficient_indices = [], []
        for gap, ((_, layer), (left, right)) in enumerate(zip(self.convs, self.connection_layers)):
            indices = np.indices(tuple(layer.weight.shape)).reshape(4, -1).T
            source, output = (indices[:, 0], indices[:, 1]) if isinstance(layer, nn.ConvTranspose2d) else (
                indices[:, 1], indices[:, 0])
            starts, ends = self.positions[left][source].copy(), self.positions[right][output].copy()
            taps = layer.weight.shape[2] * layer.weight.shape[3]
            offsets = (indices[:, 2] * layer.weight.shape[3] + indices[:, 3] - (taps - 1) / 2) * .22
            starts[:, 1] += offsets
            ends[:, 1] += offsets
            self.geometry.append(starts[:, None, :] + (ends - starts)[:, None, :] * self.t[None, :, None])
            self.coefficient_indices.append(indices)
        self._calibrate()

    def _features(self, pixels, timesteps):
        features = self.model.forward_features(pixels, timesteps)
        _require(isinstance(features, dict) and set(FEATURE_SHAPES) <= set(features),
                 "forward_features must expose the contracted diffusion features.")
        for name, shape in FEATURE_SHAPES.items():
            _tensor(features[name], (len(pixels), *shape), name)
        _require(torch.equal(features["input"], pixels), "The noisy probe input changed.")
        return features

    def _calibrate(self):
        """Freeze scales using validation checkpoints and noisy validation probes."""
        self.weight_scales = np.full(len(self.convs), 1e-12, np.float64)
        squares = np.zeros(len(self.convs), np.float64)
        self.matrix_scales = {name: 1e-12 for name, _ in self.matrices}
        self.vector_scale = 1e-12
        self.activation_scales = {name: 1e-12 for name in FEATURE_SHAPES}
        snapshots = [item["step"] for item in self.history]
        with torch.inference_mode():
            for index in snapshots:
                state = self.checkpoints[index]["state"]
                self.model.load_state_dict(state, strict=True)
                features = self._features(self.probe_noisy, self.probe_t)
                for name in self.activation_scales:
                    self.activation_scales[name] = max(self.activation_scales[name], float(features[name].abs().max()))
                for gap, name in enumerate(self.weight_names):
                    values = state[name].numpy()
                    self.weight_scales[gap] = max(self.weight_scales[gap], float(np.abs(values).max()))
                    if index:
                        delta = values - self.checkpoints[index - 1]["state"][name].numpy()
                        squares[gap] += np.sum(np.square(delta, dtype=np.float64))
                for name in self.matrix_scales:
                    self.matrix_scales[name] = max(self.matrix_scales[name], float(state[name].abs().max()))
                self.vector_scale = max(self.vector_scale, *(float(state[name].abs().max()) for name, _ in self.vectors))
        self.activation_scales["concat"] = max(self.activation_scales["up"], self.activation_scales["encoder"])
        self.motion_scales = np.maximum(np.sqrt(squares / ((len(snapshots) - 1) * np.array(self.weight_counts))), 1e-12)
        self.model.load_state_dict(self.checkpoints[0]["state"], strict=True)

    def frame_schedule(self):
        return np.arange(1, 2401)

    def curve_data(self, checkpoint_index, gap):
        """One path per raw shared convolution coefficient in C tensor order."""
        index, gap = _index(checkpoint_index), _index(gap, lower=0, upper=len(self.convs) - 1)
        name = self.weight_names[gap]
        weights = self.checkpoints[index]["state"][name].numpy().ravel()
        previous = self.checkpoints[index - 1]["state"][name].numpy().ravel()
        magnitude = np.clip(np.abs(weights) / self.weight_scales[gap], 0, 1)
        rate = np.abs(weights - previous) / self.motion_scales[gap]
        opacity = 12 + 64 * magnitude ** .65 + 110 * rate / (1 + rate)
        paths = self.geometry[gap].copy()
        paths[:, :, 1] += (-np.sign(weights) * self.bends[gap] * magnitude ** .46)[:, None] * self.profile
        styles = np.where(weights > 0, 1, np.where(weights < 0, 2, 0)).astype(np.uint8)
        return (np.rint(paths * SCALE).astype(np.int32).reshape(len(weights), -1), styles,
                np.clip(opacity, 0, 255).astype(np.uint8))

    def frame_values(self, checkpoint_index, noise_index=None, probe_index=None):
        index = _index(checkpoint_index, lower=0)
        scheduled = max(0, index - 1) // NOISE_HOLD_FRAMES
        start = scheduled % GENERATION_STARTS if noise_index is None else _index(noise_index, lower=0, upper=3)
        probe = scheduled % 20 if probe_index is None else _index(probe_index, lower=0, upper=19)
        checkpoint = self.checkpoints[index]
        self.model.load_state_dict(checkpoint["state"], strict=True)
        with torch.inference_mode():
            generated = self.module.ddim_sample(self.model, self.generation_noise[start:start + 1].clone(), steps=DDIM_STEPS)
            features = {name: value[0].numpy().copy() for name, value in self._features(
                self.probe_noisy[probe:probe + 1], self.probe_t[probe:probe + 1]).items() if name in FEATURE_SHAPES}
        _require(isinstance(generated, dict), "The module sampler must return a dictionary.")
        _tensor(generated.get("samples"), (1, 1, 28, 28), "DDIM samples", pixels=True)
        _tensor(generated.get("trajectory"), (DDIM_STEPS + 1, 1, 1, 28, 28), "actual DDIM trajectory")
        timesteps = torch.as_tensor(generated.get("timesteps"))
        _require(tuple(timesteps.shape) == (DDIM_STEPS + 1,)
                 and int(timesteps[0]) == 199 and int(timesteps[-2]) == 0 and int(timesteps[-1]) == -1
                 and bool((timesteps[:-1] > timesteps[1:]).all()), "DDIM must descend 199..0, then clean sentinel -1.")
        _require(torch.equal(generated["trajectory"][0], self.generation_noise[start:start + 1]),
                 "DDIM must start from the exact cached Gaussian, without clipping.")
        features["concat"] = np.concatenate((features["up"], features["encoder"]), axis=0)
        return {"checkpoint_index": index, "noise_index": start, "probe_index": probe,
                "probe_t": int(self.probe_t[probe]), "features": features,
                "initial_noise": self.generation_noise[start].numpy().copy(),
                "sample": generated["samples"][0].numpy().copy(),
                "trajectory": generated["trajectory"][:, 0].numpy().copy(),
                "timesteps": timesteps.numpy().copy(), "ddim_steps": DDIM_STEPS,
                "monitor_mse": checkpoint["monitor_mse"], "best_monitor_mse": float(self.best_monitor_mse[index]),
                "training_loss": checkpoint["training_loss"], "batch_loss": checkpoint["batch_loss"]}

    def _generation(self, image, draw, values):
        _panel(draw, (32, 145, 1164, 548))
        text(draw, (56, 164), "UNCONDITIONAL GENERATION", 22, bold=True)
        text(draw, (1140, 170), "32 DDIM steps / eta = 0", 18, CYAN, anchor="ra")
        text(draw, (56, 198), "Tiny-model demo / some generated digits are malformed", 12, MUTED)
        text(draw, (66, 214), "GAUSSIAN START", 17, bold=True)
        text(draw, (66, 244), "diffusion t = 199", 14, MUTED)
        _digit_patch(image, values["initial_noise"], (66, 280), 196, internal=True)
        for snapshot, x in zip((8, 16, 24), (330, 520, 710)):
            timestep = int(values["timesteps"][snapshot])
            text(draw, (x + 56, 231), f"step {snapshot} / 32", 16, MUTED, anchor="ma")
            _digit_patch(image, values["trajectory"][snapshot], (x, 314), 112, internal=True)
            text(draw, (x + 56, 447), f"t = {timestep}", 15, MUTED, anchor="ma")
        text(draw, (920, 214), "GENERATED", 17, bold=True)
        text(draw, (920, 244), "current raw checkpoint", 14, MUTED)
        _digit_patch(image, values["sample"], (920, 280), 196)
        for left, right in ((280, 310), (460, 500), (650, 690), (840, 900)):
            draw.line((left, 370, right, 370), fill=MUTED, width=1.5)
            draw.polygon(((right, 370), (right - 6, 366), (right - 6, 374)), fill=MUTED)
        text(draw, (56, 503), f"Cached Gaussian {values['noise_index'] + 1}/4 / seed 2026 / held 24 batches; model advances every frame", 16, MUTED)
        text(draw, (56, 529), "Display +/-3; Gaussian prior unclipped; DDIM x0 estimates clamp to [-1,1].", 13, MUTED)

    def _plot(self, draw, box, observations, index, ymax, colour, secondary=None, markers=()):
        left, top, right, bottom = box
        for fraction in (0., .5, 1.):
            y = bottom - fraction * (bottom - top)
            draw.line((left, y, right, y), fill=BORDER, width=1)
            text(draw, (left - 7, y), f"{fraction * ymax:.2f}", 10, MUTED, anchor="rm")
        def coordinate(step, value):
            return left + step / 2400 * (right - left), bottom - value / ymax * (bottom - top)
        for series, ink, width in ((observations, colour, 1.7), (secondary, CYAN, 2.4)):
            if series is not None:
                points = [coordinate(step, value) for step, value in enumerate(series[:index + 1]) if math.isfinite(value)]
                if len(points) >= 2:
                    draw.line(points, fill=ink, width=width)
        for step, value in markers:
            if step <= index:
                x, y = coordinate(step, value)
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=GOLD)
        text(draw, (left, bottom + 9), "0", 10, MUTED)
        text(draw, (right, bottom + 9), "2,400 batches", 10, MUTED, anchor="ra")

    def _metrics(self, draw, index, values):
        _panel(draw, (1184, 145, 1888, 548))
        text(draw, (1208, 165), "DERIVED EPSILON MSE", 22, bold=True)
        if index == 2400:
            text(draw, (1208, 205), f"TEST {self.test_metrics['mse']:.5f}", 28, GOLD, True)
            text(draw, (1208, 252), f"Best {values['best_monitor_mse']:.5f} / live {values['monitor_mse']:.5f}", 15, CYAN)
        else:
            text(draw, (1208, 205), f"Best {values['best_monitor_mse']:.5f}", 28, CYAN, True)
            text(draw, (1208, 252), f"Live {values['monitor_mse']:.5f}", 19, MUTED)
        text(draw, (1572, 210), "TRAIN v-MSE / EMA", 17, VIOLET, True)
        text(draw, (1572, 245), "--" if values["training_loss"] is None else f"{values['training_loss']:.5f}", 26, VIOLET, True)
        self._plot(draw, (1248, 313, 1512, 429), self.live_monitor_mse, index, self.monitor_scale,
                   MUTED, secondary=self.best_monitor_mse, markers=self.validation_points)
        self._plot(draw, (1612, 313, 1858, 429), self.training_objective, index, self.objective_scale, VIOLET)
        text(draw, (1208, 474), "Test: 10,000 fixed noises + timesteps / final state only" if index == 2400
             else "Live/best: 256 fixed validation noises + timesteps", 16, MUTED)
        text(draw, (1208, 505), "Gold: full validation every 120 batches", 15, GOLD)
        text(draw, (1208, 527), "Derived epsilon MSE measures noise prediction, not sample quality.", 13, MUTED)

    @staticmethod
    def _dashed(draw, points, colour=MUTED):
        for a, b in zip(points, points[1:]):
            distance = math.dist(a, b)
            for offset in np.arange(0, distance, 13):
                p = np.array(a) + (np.array(b) - a) * (offset / max(distance, 1))
                q = np.array(a) + (np.array(b) - a) * (min(offset + 6, distance) / max(distance, 1))
                draw.line((tuple(p), tuple(q)), fill=colour, width=1)

    def _weights(self, image, draw, index, values):
        _panel(draw, (32, 568, 1438, 1040))
        text(draw, (56, 587), "THE DIFFUSION U-NET", 23, bold=True)
        text(draw, (56, 625), f"{sum(self.weight_counts):,} curves / every shared convolution coefficient once", 16, MUTED)
        text(draw, (1412, 625), f"Nodes: validation noisy probe {values['probe_index'] + 1:02d}/20 / diffusion t = {values['probe_t']}", 15, GOLD, anchor="ra")
        masks = np.zeros((3, SIZE[1], SIZE[0]), np.uint8)
        for gap, count in enumerate(self.weight_counts):
            paths, styles, alphas = self.curve_data(index, gap)
            self.rasterize(masks, SIZE[0], SIZE[1], paths, styles, alphas, count, len(self.t))
        masks = thicken_masks(masks)
        for mask, colour in zip(masks, (MUTED, CYAN, CORAL)):
            image.paste(colour, (0, 0), Image.fromarray(mask))
        self._dashed(draw, ((66, 807), (66, 701), (1380, 701), (1380, 807)), GOLD)
        self._dashed(draw, ((1349, 817), (1370, 817)), GOLD)
        self._dashed(draw, ((1390, 817), (1407, 817)), GOLD)
        draw.ellipse((1370, 807, 1390, 827), fill=PANEL, outline=GOLD, width=1)
        text(draw, (1380, 817), "+", 15, GOLD, anchor="mm")
        text(draw, (1316, 736), "fixed t-mix", 11, GOLD, anchor="ma")
        self._dashed(draw, ((186, 744), (186, 713), (1146, 713), (1146, 744)), GOLD)
        self._dashed(draw, ((1033, 817), (1137, 817)), GOLD)
        for source, branch, addition, destination in ((426, 546, 606, 666), (666, 786, 846, 906)):
            self._dashed(draw, ((source, 745), (source, 735), (addition, 735), (addition, 807)), GOLD)
            self._dashed(draw, ((branch + 7, 817), (addition - 10, 817)), GOLD)
            self._dashed(draw, ((addition + 10, 817), (destination - 7, 817)), GOLD)
            draw.ellipse((addition - 10, 807, addition + 10, 827), fill=PANEL, outline=GOLD, width=1)
            text(draw, (addition, 817), "+", 15, GOLD, anchor="mm")
        text(draw, (1088, 736), "concat", 11, GOLD, anchor="ma")
        names = ("input", "encoder", "down", "mid_base", "mid_branch1", "mid_residual1",
                 "mid_branch2", "mid", "up", "concat", "merged", "v_pred", "noise_pred")
        for positions, name in zip(self.positions, names):
            activity = values["features"][name].mean(axis=(1, 2))
            for (x, y), value in zip(positions, activity):
                draw.ellipse((x - 3.7, y - 3.7, x + 3.7, y + 3.7),
                             fill=signed_colour(value, self.activation_scales[name]), outline=MUTED, width=.6)
        for gap, (left, right) in enumerate(self.connection_layers):
            x = (self.positions[left][0, 0] + self.positions[right][0, 0]) / 2
            text(draw, (x, 657), ("IN", "DOWN", "MID", "DILATION 2", "DILATION 4", "UP", "MERGE", "V HEAD")[gap], 11, bold=True, anchor="ma")
            text(draw, (x, 682), f"{self.weight_counts[gap]:,}", 11, MUTED, anchor="ma")
        for positions, label in zip(self.positions, ("noisy x_t", "16 x 28^2", "32 x 14^2", "base 32", "branch 32",
                                                     "sum 32", "branch 32", "sum 32", "16 x 28^2", "32 concat", "16 x 28^2", "v", "epsilon")):
            text(draw, (positions[0, 0], 907), label, 10, MUTED, anchor="ma")
        text(draw, (56, 941), "+ positive", 14, CYAN)
        text(draw, (166, 941), "- negative", 14, CORAL)
        text(draw, (286, 941), "Bend: magnitude / brightness: magnitude + batch change", 14, MUTED)
        text(draw, (1412, 941), "Dashed: fixed ops / concat", 12, GOLD, anchor="ra")
        text(draw, (56, 976), f"{self.affine_bias_count:,} bias + norm affine values", 13, MUTED)
        vectors = np.concatenate([self.checkpoints[index]["state"][name].numpy() for name, _ in self.vectors])
        # Every 1D parameter has its own cell; wrapping preserves all values.
        columns = 355
        for unit, value in enumerate(vectors):
            x, y = 435 + unit % columns * 2.7, 976 + unit // columns * 13
            draw.rectangle((x, y, x + 2.1, y + 9), fill=signed_colour(value, self.vector_scale))
        text(draw, (56, 1009), "Includes all GroupNorm gamma/beta + all learned biases", 12, MUTED)
        text(draw, (435, 1014), "Fixed rotation: epsilon = sqrt(1-a) x_t + sqrt(a) v;  a = alpha_bar[t]", 12, GOLD)

    def _conditioning(self, draw, index):
        _panel(draw, (1458, 568, 1888, 1040))
        text(draw, (1482, 587), "LEARNED TIME CONDITIONING", 20, bold=True)
        text(draw, (1482, 624), f"{self.matrix_count:,} linear weights / one cell each", 15, MUTED)
        text(draw, (1482, 651), "Sinusoids: 0 params / mid projection reused x3", 12, GOLD)
        state = self.checkpoints[index]["state"]
        for number, (name, _) in enumerate(self.matrices):
            x, y = MATRIX_ORIGIN[0] + number % 2 * 198, MATRIX_ORIGIN[1] + number // 2 * 82
            matrix = state[name].numpy()
            label = name.removesuffix(".weight").replace("time_", "t_")
            text(draw, (x, y), f"{label} / {matrix.shape[0]}x{matrix.shape[1]}", 10, MUTED)
            for row, vector in enumerate(matrix):
                for col, value in enumerate(vector):
                    left, top = x + col * 5, y + 22 + row * 1.55
                    draw.rectangle((left, top, left + 4.6, top + 1.35), fill=signed_colour(value, self.matrix_scales[name]))
        text(draw, (1482, 1021), "Matrices: (output, input) / signed fixed scales", 11, MUTED)

    def film_frame(self, checkpoint_index, noise_index=None):
        index = _index(checkpoint_index)
        values = self.frame_values(index, noise_index)
        image = Image.new("RGB", SIZE, BG)
        draw = Draw4K(image)
        text(draw, (36, 19), "VISUALIZE NN / EPISODE 08 / NATIVE 4K", 21, CYAN, True)
        text(draw, (34, 57), "Learning to turn noise into digits", 40, bold=True)
        text(draw, (1888, 22), f"Frame / training batch {index:,} / 2,400", 22, MUTED, anchor="ra")
        text(draw, (1888, 61), f"100 images / batch  |  {index * 100:,} images seen", 18, MUTED, anchor="ra")
        text(draw, (1888, 98), f"{self.parameter_count:,} parameters = {sum(self.weight_counts):,} conv + {self.matrix_count:,} time + {self.affine_bias_count:,} affine/bias", 16, MUTED, anchor="ra")
        self._generation(image, draw, values)
        self._metrics(draw, index, values)
        self._weights(image, draw, index, values)
        self._conditioning(draw, index)
        text(draw, (34, 1055), "2,400 training batches  |  200 diffusion timesteps  |  32 DDIM sampling steps per frame", 14, MUTED, anchor="lm")
        text(draw, (1888, 1055), "Raw current checkpoint / fresh deterministic sample every frame", 13, MUTED, anchor="rm")
        draw.rectangle((0, 1072, 1919, 1079), fill=BORDER)
        draw.rectangle((0, 1072, max(0, 1920 * index / 2400 - .5), 1079), fill=CYAN)
        return image

    def frame(self, checkpoint_index, noise_index=None):
        return self.film_frame(checkpoint_index, noise_index)


def load_renderer(root: Path, episode: int = 8) -> dict:
    if type(episode) is not int or episode != 8:
        raise ValueError("The diffusion adapter supports only Episode 08.")
    root = Path(root).resolve()
    folder = root / "episode-08-mnist-diffusion"
    model_path, cache_path = folder / "diffusion.py", folder / "code" / "verified_run.pt"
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
    _require(isinstance(model, module.TinyUNet), "_new_model must return the contracted TinyUNet.")
    _validate_contract(cached, model)
    source_hashes = {str(path): _sha256(path) for path in source_paths}
    _require(before == source_hashes, "Source/cache changed during loading.")
    replay = DiffusionReplay(module, model, cached, load_curve_rasterizer())
    schedule = tuple(range(1, 2401))
    starts = tuple(((index - 1) // NOISE_HOLD_FRAMES) % GENERATION_STARTS for index in schedule)

    def render(index):
        image = replay.film_frame(_index(index), starts[_index(index) - 1])
        _require(image.size == SIZE and image.mode == "RGB", "Expected native 3840 x 2160 RGB.")
        return image

    def verify():
        _require(all(_sha256(path) == source_hashes[str(path)] for path in source_paths),
                 "A source/cache changed after replay loading.")
        return {"episode": 8, "size": SIZE, "fps": 24, "seconds": 100, "batch_size": 100,
                "frame_count": 2400, "checkpoint_count": len(replay.checkpoints), "frame_schedule": schedule,
                "noise_sequence": starts, "noise_hold_frames": NOISE_HOLD_FRAMES, "generation_starts": GENERATION_STARTS,
                "generation_noise_source": "first four of the cached eight Gaussian starts, seed 2026",
                "diffusion_steps": DIFFUSION_STEPS, "ddim_steps": DDIM_STEPS, "ddim_eta": 0,
                "intro_held_frames": 0, "workers": 1, "weight_counts": replay.weight_counts,
                "kernel_coefficient_count": sum(replay.weight_counts), "time_matrix_count": replay.matrix_count,
                "parameter_count": replay.parameter_count, "bias_count": replay.bias_count,
                "normalization_affine_count": replay.norm_count, "affine_bias_count": replay.affine_bias_count,
                "native_rasterizer": True, "native_stroke_pixels": 3,
                "weight_order": "Conv (out,in,ky,kx); ConvTranspose (in,out,ky,kx); C row-major",
                "weight_representation": "all shared conv coefficients once; all linear matrix cells; all bias/GroupNorm affine cells",
                "weight_scales": tuple(map(float, replay.weight_scales)), "motion_scales": tuple(map(float, replay.motion_scales)),
                "matrix_scales": dict(replay.matrix_scales), "vector_scale": replay.vector_scale,
                "activation_scales": dict(replay.activation_scales),
                "scale_calibration": "validation checkpoints 0,120,...,2400 and 20 fixed noisy validation probes; no test data",
                "motion_calibration": "RMS adjacent-batch weight changes at the 20 completed validation checkpoints",
                "node_activations": "held-out noisy probe and its explicitly captioned diffusion t",
                "training_objective": "v MSE; batch loss and training/history EMA",
                "reported_metric": "derived epsilon MSE; monitor, full validation and official test",
                "output_parameterization": "out_conv produces v; epsilon=sqrt(1-alpha_bar)*x_t+sqrt(alpha_bar)*v uses fixed schedule coefficients",
                "display_clipping": "display +/-3; Gaussian prior unclipped; DDIM predicted x0 clamps to [-1,1]",
                "source_fingerprint": cached["source_fingerprint"], "cache_sha256": source_hashes[str(cache_path)],
                "source_sha256": dict(source_hashes), "test_metrics": dict(replay.test_metrics)}

    return {"render": render, "checkpoints": cached["checkpoints"], "cache_path": cache_path,
            "cache_sha256": source_hashes[str(cache_path)], "workers": 1, "replay": replay, "verify": verify}
