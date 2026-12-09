"""Tiny unconditional MNIST v-prediction diffusion; complete local replay.

DDPM: https://hojonathanho.github.io/diffusion/
DDIM equation 12: https://arxiv.org/html/2010.02502v4
Cosine schedule section 3.2: https://arxiv.org/html/2102.09672v1
V-parameterization: https://arxiv.org/abs/2202.00512
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import pickle
import platform
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
EPISODE = "episode-08-mnist-diffusion"
VERSION = 1
FILM_STANDARD = {"batch_size": 100, "fps": 24, "seconds": 100,
                 "updates": 2400, "checkpoint_every_updates": 1}
CONFIG = {
    "seed": 42, "shuffle_seed": 42, "training_noise_seed": 43,
    "validation_noise_seed": 44, "test_noise_seed": 45,
    "generation_seed": 2026, "generation_size": 8, "sample_steps": 32,
    "training_size": 54_000, "validation_size": 6_000, "test_size": 10_000,
    "monitor_size": 256, "probe_size": 20,
    "channels": [16, 32], "time_embedding_dim": 16, "time_hidden_dim": 32,
    "group_norm_groups": 4, "mid_residual_dilations": [2, 4], "timesteps": 200,
    "schedule": "cosine", "cosine_s": 0.008, "beta_max": 0.999,
    "learning_rate": 0.001, "optimizer": "Adam", "loss": "v_mse",
    "ema_decay": 0.95, "validate_every_updates": 120,
    "cpu_threads": 4, "deterministic_algorithms": True,
    "dtype": "float32", "device": "cpu", "task": "unconditional_v_prediction",
    "sampler": "DDIM_eta0_clipped_x0_recomputed_epsilon",
    "normalization": "x0=2*pixels-1", "parameterization": "v", "reported_mse": "derived_epsilon_mse", "parameter_ema": False,
}
ARCHIVE_MD5 = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


class InvalidCacheError(ValueError):
    """The existing run is inconsistent; it must never be overwritten/retrained."""


def _images(x: torch.Tensor) -> torch.Tensor:
    if (not isinstance(x, torch.Tensor) or x.device.type != "cpu" or x.dtype != torch.float32
            or x.ndim != 4 or tuple(x.shape[1:]) != (1, 28, 28) or len(x) == 0
            or not bool(torch.isfinite(x).all())):
        raise ValueError("Expected finite nonempty float32 CPU (N,1,28,28).")
    return x


def _times(t: torch.Tensor, count: int) -> torch.Tensor:
    if (not isinstance(t, torch.Tensor) or t.device.type != "cpu" or t.dtype != torch.long
            or tuple(t.shape) != (count,) or not bool(((0 <= t) & (t < 200)).all())):
        raise ValueError("Expected CPU long timesteps (N,) in 0..199.")
    return t


class TinyUNet(nn.Module):
    """Two scales, dilated residual branches, time signals and an unbounded v head.

    forward_features exposes the learned v and fixed derived epsilon separately;
    forward returns derived epsilon for the held-out noise-MSE evaluation API.
    """

    def __init__(self) -> None:
        super().__init__()
        self.time_mlp = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 32))
        self.in_conv = nn.Conv2d(1, 16, 3, padding=1)
        self.down = nn.Conv2d(16, 32, 4, stride=2, padding=1)
        self.mid = nn.Conv2d(32, 32, 3, padding=1)
        self.mid_dilated = nn.Conv2d(32, 32, 3, padding=2, dilation=2)
        self.mid_global = nn.Conv2d(32, 32, 3, padding=4, dilation=4)
        self.up = nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1)
        self.merge = nn.Conv2d(32, 16, 3, padding=1)
        self.out_conv = nn.Conv2d(16, 1, 3, padding=1)
        self.norm_encoder = nn.GroupNorm(4, 16)
        self.norm_down = nn.GroupNorm(4, 32)
        self.norm_mid = nn.GroupNorm(4, 32)
        self.norm_mid_dilated = nn.GroupNorm(4, 32)
        self.norm_mid_global = nn.GroupNorm(4, 32)
        self.norm_up = nn.GroupNorm(4, 16)
        self.norm_merged = nn.GroupNorm(4, 16)
        self.time_encoder = nn.Linear(32, 16)
        self.time_down = nn.Linear(32, 32)
        self.time_mid = nn.Linear(32, 32)
        self.time_up = nn.Linear(32, 16)
        self.time_merged = nn.Linear(32, 16)

    def forward_features(self, x_t: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:
        x_t = _images(x_t)
        t = _times(t, len(x_t))
        frequencies = torch.exp(-math.log(10_000) * torch.arange(8, dtype=torch.float32) / 7)
        angles = t.float()[:, None] * frequencies[None, :]
        embedding = self.time_mlp(torch.cat((angles.sin(), angles.cos()), dim=1))

        def activate(value: torch.Tensor, norm: nn.GroupNorm, projection: nn.Linear) -> torch.Tensor:
            return F.silu(norm(value) + projection(embedding)[:, :, None, None])

        encoder = activate(self.in_conv(x_t), self.norm_encoder, self.time_encoder)
        down = activate(self.down(encoder), self.norm_down, self.time_down)
        mid_base = activate(self.mid(down), self.norm_mid, self.time_mid)
        mid_branch1 = activate(self.mid_dilated(mid_base), self.norm_mid_dilated, self.time_mid)
        mid_residual1 = mid_base + mid_branch1
        mid_branch2 = activate(self.mid_global(mid_residual1), self.norm_mid_global, self.time_mid)
        mid = mid_residual1 + mid_branch2
        up = activate(self.up(mid), self.norm_up, self.time_up)
        merged = activate(self.merge(torch.cat((up, encoder), dim=1)), self.norm_merged, self.time_merged)
        v_pred = self.out_conv(merged)
        alpha = SCHEDULE.extract(t, len(x_t))
        noise_pred = (1 - alpha).sqrt() * x_t + alpha.sqrt() * v_pred
        return {"input": x_t, "time_embedding": embedding, "encoder": encoder,
                "down": down, "mid_base": mid_base, "mid_branch1": mid_branch1,
                "mid_residual1": mid_residual1, "mid_branch2": mid_branch2,
                "mid": mid, "up": up, "merged": merged,
                "v_pred": v_pred, "noise_pred": noise_pred}

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x_t, t)["noise_pred"]


class DiffusionSchedule:
    """200 discrete transitions; array index 0 is the first noisy level.

    Build cosine endpoints in float64, clip beta, cumprod, then store float32.
    Clean data is the separate index -1 with alpha_bar=1 during sampling.
    """

    def __init__(self) -> None:
        endpoints = torch.arange(201, dtype=torch.float64) / 200
        cosine = torch.cos((endpoints + 0.008) / 1.008 * math.pi / 2).square()
        ideal = cosine / cosine[0]
        betas = (1 - ideal[1:] / ideal[:-1]).clamp(max=0.999)
        self.betas = betas.float()
        self.alphas = (1 - betas).float()
        self.alpha_bar = torch.cumprod(1 - betas, dim=0).float()

    def extract(self, t: torch.Tensor, count: int) -> torch.Tensor:
        return self.alpha_bar[_times(t, count)].reshape(-1, 1, 1, 1)


SCHEDULE = DiffusionSchedule()


def q_sample(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor,
             schedule: DiffusionSchedule = SCHEDULE) -> torch.Tensor:
    """q(x_t|x0), where x0 is already normalized to [-1,1]; no RNG draws."""
    x0, noise = _images(x0), _images(noise)
    if x0.shape != noise.shape:
        raise ValueError("Noise and normalized clean image shapes must match.")
    alpha = schedule.extract(t, len(x0))
    return alpha.sqrt() * x0 + (1 - alpha).sqrt() * noise


def predict_x0(x_t: torch.Tensor, t: torch.Tensor, noise_pred: torch.Tensor,
               schedule: DiffusionSchedule = SCHEDULE, clip: bool = True) -> torch.Tensor:
    """Epsilon inversion identity for inspection; production uses the stable v path."""
    x_t, noise_pred = _images(x_t), _images(noise_pred)
    if x_t.shape != noise_pred.shape:
        raise ValueError("Prediction and noisy image shapes must match.")
    alpha = schedule.extract(t, len(x_t))
    clean = (x_t - (1 - alpha).sqrt() * noise_pred) / alpha.sqrt()
    return clean.clamp(-1, 1) if clip else clean


def predict_x0_from_v(x_t: torch.Tensor, t: torch.Tensor, v_pred: torch.Tensor,
                      schedule: DiffusionSchedule = SCHEDULE, clip: bool = True) -> torch.Tensor:
    """Stable v-to-x0 rotation, including the near-zero-SNR terminal level."""
    x_t, v_pred = _images(x_t), _images(v_pred)
    if x_t.shape != v_pred.shape:
        raise ValueError("V prediction and noisy image shapes must match.")
    alpha = schedule.extract(t, len(x_t))
    clean = alpha.sqrt() * x_t - (1 - alpha).sqrt() * v_pred
    return clean.clamp(-1, 1) if clip else clean


def ddim_sample(model: nn.Module, initial_noise: torch.Tensor, steps: int = 32) -> dict[str, torch.Tensor]:
    """Deterministic eta=0 DDIM from passed Gaussian noise, with no clean input.

    Recover x0 from the stable v rotation, clip it, then recompute epsilon to keep the DDIM direction
    consistent. Return internal normalized x_t, including the passed start and
    final clean state. timesteps aligns one-to-one with trajectory (last=-1).
    """
    initial_noise = _images(initial_noise)
    if type(steps) is not int or not 2 <= steps <= 200:
        raise ValueError("DDIM steps must be an integer in 2..200, including t=199 and t=0.")
    times = torch.linspace(199, 0, steps, dtype=torch.float64).round().long()
    timesteps = torch.cat((times, torch.tensor([-1], dtype=torch.long)))
    was_training = model.training
    model.eval()
    x = initial_noise.clone()
    trajectory = [x.clone()]
    try:
        with torch.inference_mode():
            for current, previous in zip(times.tolist(), timesteps[1:].tolist()):
                t = torch.full((len(x),), current, dtype=torch.long)
                v_pred = model.forward_features(x, t)["v_pred"]
                clean = predict_x0_from_v(x, t, v_pred)
                alpha = SCHEDULE.alpha_bar[current]
                epsilon = (x - alpha.sqrt() * clean) / (1 - alpha).sqrt()
                alpha_previous = SCHEDULE.alpha_bar[previous] if previous >= 0 else torch.tensor(1.)
                x = alpha_previous.sqrt() * clean + (1 - alpha_previous).sqrt() * epsilon
                if not bool(torch.isfinite(x).all()):
                    raise ArithmeticError("Nonfinite DDIM trajectory.")
                trajectory.append(x.clone())
    finally:
        model.train(was_training)
    return {"samples": (x + 1).div(2).clamp(0, 1),
            "trajectory": torch.stack(trajectory), "timesteps": timesteps}


def _new_model() -> TinyUNet:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CONFIG["seed"])
        return TinyUNet().cpu().float()


def _film_standard(root: Path) -> dict[str, int]:
    path = root / "film_standard.json"
    result = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else FILM_STANDARD.copy()
    if result != FILM_STANDARD or any(type(value) is not int for value in result.values()):
        raise ValueError("Episode 08 requires the original 2,400 x 100 film standard.")
    return result


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def source_fingerprint(root: Path | str = ROOT) -> str:
    return hashlib.sha256(_json_bytes({
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "config": CONFIG, "film_standard": _film_standard(Path(root)), "archive_md5": ARCHIVE_MD5,
    })).hexdigest()


def _read_idx(path: Path, shape: tuple[int, ...]) -> torch.Tensor:
    if not path.is_file():
        raise FileNotFoundError(f"Missing MNIST archive: {path}")
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "md5").hexdigest()
    if checksum != ARCHIVE_MD5[path.name]:
        raise ValueError(f"MNIST checksum mismatch for {path.name}")
    with gzip.open(path, "rb") as stream:
        magic, header, payload = stream.read(4), stream.read(4 * len(shape)), stream.read()
    if magic != bytes((0, 0, 8, len(shape))) or len(header) != 4 * len(shape):
        raise ValueError(f"Invalid IDX header in {path.name}")
    if struct.unpack(">" + "I" * len(shape), header) != shape or len(payload) != math.prod(shape):
        raise ValueError(f"Invalid IDX shape or payload length in {path.name}")
    return torch.from_numpy(np.frombuffer(payload, dtype=np.uint8).reshape(shape).copy())


def load_mnist(root: Path | str, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    if split not in ("train", "test"):
        raise ValueError("Choose train or test.")
    stem, size = ("train", 60_000) if split == "train" else ("t10k", 10_000)
    data = Path(root) / "mnist_data"
    pixels = _read_idx(data / f"{stem}-images-idx3-ubyte.gz", (size, 28, 28))
    labels = _read_idx(data / f"{stem}-labels-idx1-ubyte.gz", (size,)).long()
    if bool((labels > 9).any()):
        raise ValueError("MNIST labels must be digits 0 through 9.")
    return pixels.unsqueeze(1).float().div_(255), labels


def prepare_training_data(root: Path | str = ROOT) -> dict[str, torch.Tensor]:
    clean, labels = load_mnist(root, "train")
    order = torch.randperm(60_000, generator=torch.Generator().manual_seed(42))
    validation_ids, training_ids = order[:6000].clone(), order[6000:].clone()
    validation_y = labels[validation_ids]
    probe_ids = torch.cat([torch.nonzero(validation_y[256:] == digit).flatten()[:2] + 256
                           for digit in range(10)])
    if len(probe_ids) != 20:
        raise ValueError("Validation needs two probes per digit.")
    return {"train_clean": clean[training_ids], "validation_clean": clean[validation_ids],
            "validation_y": validation_y, "training_ids": training_ids,
            "validation_ids": validation_ids, "probe_ids": probe_ids}


def training_batches() -> torch.Tensor:
    generator = torch.Generator().manual_seed(CONFIG["shuffle_seed"])
    count = 2400 * 100
    order = torch.cat([torch.randperm(54_000, generator=generator)
                       for _ in range(math.ceil(count / 54_000))])[:count]
    return order.reshape(2400, 100)


def fixed_noise(count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Stratified fixed timesteps spanning all 200 levels, then seeded Gaussian noise.

    Used for validation/test/probes only. Training draws independent uniform t.
    """
    if type(count) is not int or count < 2:
        raise ValueError("Fixed evaluation requires at least two images.")
    generator = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 199, count, dtype=torch.float64).round().long()
    t = t[torch.randperm(count, generator=generator)]
    noise = torch.randn((count, 1, 28, 28), generator=generator)
    return t, noise


def generation_noise() -> torch.Tensor:
    return torch.randn((8, 1, 28, 28), generator=torch.Generator().manual_seed(2026))


def train_batch(model: TinyUNet, optimizer: torch.optim.Optimizer, clean: torch.Tensor,
                generator: torch.Generator) -> float:
    """One uniform-t Gaussian-corruption update; return pre-update v MSE, not epsilon MSE."""
    clean = _images(clean)
    if not bool(((0 <= clean) & (clean <= 1)).all()):
        raise ValueError("Training clean pixels must be in [0,1].")
    t = torch.randint(0, 200, (len(clean),), generator=generator)
    noise = torch.randn(clean.shape, generator=generator)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    x0 = 2 * clean - 1
    alpha = SCHEDULE.extract(t, len(clean))
    v_target = alpha.sqrt() * noise - (1 - alpha).sqrt() * x0
    features = model.forward_features(q_sample(x0, t, noise), t)
    loss = F.mse_loss(features["v_pred"], v_target)
    if not bool(torch.isfinite(loss)):
        raise ArithmeticError("Nonfinite v MSE.")
    loss.backward()
    optimizer.step()
    return float(loss.item())


def evaluate(model: nn.Module, clean: torch.Tensor, t: torch.Tensor, noise: torch.Tensor,
             batch_size: int = 256) -> dict[str, float]:
    """Actual held-out derived-epsilon MSE, with fixed corruption and no random draws."""
    clean, noise = _images(clean), _images(noise)
    _times(t, len(clean))
    if clean.shape != noise.shape or not bool(((0 <= clean) & (clean <= 1)).all()):
        raise ValueError("Evaluation needs aligned clean [0,1] pixels, noise and timesteps.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Evaluation batch size must be positive.")
    was_training = model.training
    model.eval()
    total = 0.
    try:
        with torch.inference_mode():
            for start in range(0, len(clean), batch_size):
                c, ts, eps = clean[start:start + batch_size], t[start:start + batch_size], noise[start:start + batch_size]
                predicted = model(q_sample(2 * c - 1, ts, eps), ts)
                total += F.mse_loss(predicted, eps, reduction="sum").item()
    finally:
        model.train(was_training)
    return {"mse": float(total / clean.numel())}


def clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _tensor_sha256(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()


def _state_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode())
        digest.update(state[key].detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _record_sha256(checkpoint: dict[str, Any]) -> str:
    return hashlib.sha256(_json_bytes({key: value for key, value in checkpoint.items()
                                      if key not in ("state", "record_sha256")})).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise InvalidCacheError(message)


def _score(value: Any, name: str) -> None:
    _require(type(value) is float and math.isfinite(value) and value >= 0, f"Invalid {name}.")


def _same(value: Any, expected: torch.Tensor, name: str) -> None:
    _require(isinstance(value, torch.Tensor) and value.device.type == "cpu"
             and value.dtype == expected.dtype and value.shape == expected.shape
             and not value.requires_grad and torch.equal(value, expected), f"Invalid {name}.")


def _validate_run(run: Any, root: Path) -> None:
    _require(isinstance(run, dict), "Cache must be a dictionary.")
    _require(type(run.get("version")) is int and run["version"] == VERSION, "Cache version changed.")
    _require(_json_bytes(run.get("config")) == _json_bytes(CONFIG), "Cache configuration changed.")
    _require(_json_bytes(run.get("film_standard")) == _json_bytes(_film_standard(root)), "Cache film standard changed.")
    _require(run.get("source_fingerprint") == source_fingerprint(root), "Cache source fingerprint changed.")
    _score(run.get("training_seconds"), "training runtime")
    _require(run.get("archive_md5") == ARCHIVE_MD5, "Archive provenance changed.")
    for key in ("betas", "alphas", "alpha_bar"):
        _same(run.get("schedule", {}).get(key), getattr(SCHEDULE, key), f"schedule {key}")
    _same(run.get("generation_noise"), generation_noise(), "generation_noise")
    data = prepare_training_data(root)  # Recheck actual archive bytes and exact holdouts.
    split = run.get("data_split")
    _require(isinstance(split, dict), "Missing split provenance.")
    for key in ("training_ids", "validation_ids", "probe_ids"):
        _same(split.get(key), data[key], key)
    _require(split.get("batch_schedule_sha256") == _tensor_sha256(training_batches()), "Invalid batch schedule fingerprint.")
    validation_t, validation_noise = fixed_noise(6000, 44)
    probe_ids = data["probe_ids"]
    for key, expected in {
        "monitor_clean": data["validation_clean"][:256], "monitor_t": validation_t[:256],
        "monitor_noise": validation_noise[:256], "probe_clean": data["validation_clean"][probe_ids],
        "probe_y": data["validation_y"][probe_ids], "probe_t": validation_t[probe_ids],
        "probe_noise": validation_noise[probe_ids],
        "probe_noisy": q_sample(2 * data["validation_clean"][probe_ids] - 1,
                                 validation_t[probe_ids], validation_noise[probe_ids]),
    }.items():
        _same(run.get(key), expected, key)
    _require(validation_t[:256].min().item() <= 2 and validation_t[:256].max().item() >= 197,
             "Monitor must straddle diffusion range.")
    _require(split.get("validation_t_sha256") == _tensor_sha256(validation_t)
             and split.get("validation_noise_sha256") == _tensor_sha256(validation_noise), "Invalid validation noise provenance.")
    test_t, test_noise = fixed_noise(10_000, 45)
    _require(split.get("test_t_sha256") == _tensor_sha256(test_t)
             and split.get("test_noise_sha256") == _tensor_sha256(test_noise), "Invalid test noise provenance.")
    del data, validation_noise, test_noise
    checkpoints = run.get("checkpoints")
    _require(isinstance(checkpoints, list) and len(checkpoints) == 2401, "Need all 2,401 checkpoint states.")
    initial = clone_state(_new_model())
    storages: set[int] = set()
    hashes: set[str] = set()
    previous_ema = None
    for step, checkpoint in enumerate(checkpoints):
        _require(isinstance(checkpoint, dict), f"Invalid checkpoint {step}.")
        for key, expected in (("step", step), ("batch_size", 100), ("images_seen", 100 * step)):
            _require(type(checkpoint.get(key)) is int and checkpoint[key] == expected, f"Invalid checkpoint {step} {key}.")
        _score(checkpoint.get("monitor_mse"), f"checkpoint {step} monitor MSE")
        if step == 0:
            _require(checkpoint.get("batch_loss") is None and checkpoint.get("training_loss") is None, "Step 0 must be untrained.")
        else:
            _score(checkpoint.get("batch_loss"), f"checkpoint {step} batch loss")
            _score(checkpoint.get("training_loss"), f"checkpoint {step} training loss")
            expected_ema = checkpoint["batch_loss"] if previous_ema is None else .95 * previous_ema + .05 * checkpoint["batch_loss"]
            _require(checkpoint["training_loss"] == expected_ema, f"Invalid training EMA at checkpoint {step}.")
            previous_ema = checkpoint["training_loss"]
        if step % 120 == 0:
            _score(checkpoint.get("full_val_mse"), f"checkpoint {step} validation MSE")
        else:
            _require(checkpoint.get("full_val_mse") is None, f"Unexpected validation at step {step}.")
        state = checkpoint.get("state")
        _require(isinstance(state, dict) and set(state) == set(initial), f"Wrong state keys at step {step}.")
        for key, template in initial.items():
            value = state[key]
            _require(isinstance(value, torch.Tensor) and value.device.type == "cpu"
                     and value.dtype == torch.float32 and value.shape == template.shape
                     and not value.requires_grad and bool(torch.isfinite(value).all()), f"Invalid state {key} at step {step}.")
            address = value.untyped_storage().data_ptr()
            _require(address not in storages, f"Checkpoint {step} shares mutable tensor storage.")
            storages.add(address)
        digest = _state_sha256(state)
        _require(checkpoint.get("state_sha256") == digest, f"State checksum mismatch at step {step}.")
        _require(digest not in hashes, f"Checkpoint {step} repeats an earlier state.")
        hashes.add(digest)
        if step == 0:
            _require(all(torch.equal(state[k], initial[k]) for k in initial), "Wrong seed-42 initial state.")
        _require(checkpoint.get("record_sha256") == _record_sha256(checkpoint), f"Checkpoint {step} record checksum mismatch.")
    history = run.get("history")
    _require(isinstance(history, list) and len(history) == 21, "Need 21 validation history records.")
    for entry, step in zip(history, range(0, 2401, 120)):
        _require(isinstance(entry, dict) and type(entry.get("step")) is int and entry["step"] == step,
                 "Validation history steps changed.")
        _require(entry.get("validation_mse") == checkpoints[step]["full_val_mse"]
                 and entry.get("training_loss") == checkpoints[step]["training_loss"], f"Validation history disagrees at {step}.")
    _require(isinstance(run.get("test_metrics"), dict), "Missing test metrics.")
    _score(run["test_metrics"].get("mse"), "test epsilon MSE")
    _require(run.get("test_record_sha256") == hashlib.sha256(_json_bytes(run["test_metrics"])).hexdigest(),
             "Test record checksum mismatch.")


def load_run(cache: Path | str) -> dict[str, Any]:
    path = Path(cache).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        run = torch.load(path, map_location="cpu", weights_only=True)
        _validate_run(run, path.parent.parent.parent)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError, EOFError,
            OverflowError, pickle.UnpicklingError) as exc:
        raise InvalidCacheError(f"Invalid cache {path}; refusing overwrite: {exc}") from exc
    return run


def _train(root: Path) -> dict[str, Any]:
    fingerprint = source_fingerprint(root)
    print(f"Frozen source fingerprint: {fingerprint}", flush=True)
    started = time.perf_counter()
    torch.set_num_threads(CONFIG["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    data = prepare_training_data(root)
    validation_t, validation_noise = fixed_noise(6000, 44)
    monitor_clean = data["validation_clean"][:256].clone()
    monitor_t, monitor_noise = validation_t[:256].clone(), validation_noise[:256].clone()
    fixed_starts = generation_noise()  # Predetermined before the first optimizer update.
    model = _new_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    train_generator = torch.Generator().manual_seed(43)
    checkpoints: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    loss_ema = None

    def record(step: int, loss: float | None) -> None:
        full_val = None
        if step % 120 == 0:
            full_val = evaluate(model, data["validation_clean"], validation_t, validation_noise)["mse"]
            history.append({"step": step, "validation_mse": full_val, "training_loss": loss_ema})
            print(f"Step {step:4d}/2400 | validation epsilon MSE {full_val:.8f}", flush=True)
        state = clone_state(model)
        checkpoint = {"step": step, "batch_size": 100, "images_seen": 100 * step,
                      "batch_loss": loss, "training_loss": loss_ema,
                      "monitor_mse": evaluate(model, monitor_clean, monitor_t, monitor_noise)["mse"],
                      "full_val_mse": full_val, "state": state, "state_sha256": _state_sha256(state)}
        checkpoint["record_sha256"] = _record_sha256(checkpoint)
        checkpoints.append(checkpoint)

    record(0, None)
    batches = training_batches()
    for step, ids in enumerate(batches, start=1):
        loss = train_batch(model, optimizer, data["train_clean"][ids], train_generator)
        loss_ema = loss if loss_ema is None else .95 * loss_ema + .05 * loss
        record(step, loss)
    # Official test images enter only after the predetermined final update.
    test_clean, _ = load_mnist(root, "test")
    test_t, test_noise = fixed_noise(10_000, 45)
    test_metrics = evaluate(model, test_clean, test_t, test_noise)
    probe_ids = data["probe_ids"]
    probe_clean = data["validation_clean"][probe_ids].clone()
    probe_t, probe_noise = validation_t[probe_ids].clone(), validation_noise[probe_ids].clone()
    run = {
        "version": VERSION, "config": CONFIG.copy(), "film_standard": _film_standard(root),
        "source_fingerprint": fingerprint, "archive_md5": ARCHIVE_MD5.copy(),
        "schedule": {k: getattr(SCHEDULE, k).clone() for k in ("betas", "alphas", "alpha_bar")},
        "generation_noise": fixed_starts, "checkpoints": checkpoints, "history": history,
        "probe_clean": probe_clean, "probe_y": data["validation_y"][probe_ids].clone(),
        "probe_t": probe_t, "probe_noise": probe_noise,
        "probe_noisy": q_sample(2 * probe_clean - 1, probe_t, probe_noise),
        "monitor_clean": monitor_clean, "monitor_t": monitor_t, "monitor_noise": monitor_noise,
        "data_split": {**{k: data[k].clone() for k in ("training_ids", "validation_ids", "probe_ids")},
                       "batch_schedule_sha256": _tensor_sha256(batches),
                       "validation_t_sha256": _tensor_sha256(validation_t),
                       "validation_noise_sha256": _tensor_sha256(validation_noise),
                       "test_t_sha256": _tensor_sha256(test_t), "test_noise_sha256": _tensor_sha256(test_noise)},
        "test_metrics": test_metrics,
        "test_record_sha256": hashlib.sha256(_json_bytes(test_metrics)).hexdigest(),
        "training_seconds": float(time.perf_counter() - started),
        "runtime": {"torch": str(torch.__version__), "python": platform.python_version(),
                    "device": "cpu", "dtype": "float32"},
    }
    _require(source_fingerprint(root) == fingerprint, "Source changed during training; refusing save.")
    _validate_run(run, root)
    return run


def train_or_load(root: Path | str = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    path = root / EPISODE / "code" / "verified_run.pt"
    if path.exists():
        run = load_run(path)
        print(f"Reused validated cache: {path}", flush=True)
        return run
    run = _train(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(run, stream)
    print(f"Saved {len(run['checkpoints']):,} independent states: {path}", flush=True)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if not args.train:
        parser.print_help()
        return
    run = train_or_load(args.root)
    print(json.dumps({"test_metrics": run["test_metrics"], "training_seconds": run["training_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
