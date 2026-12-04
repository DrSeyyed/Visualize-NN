"""Reproducible MNIST denoising and the complete Episode 06 checkpoint cache.

Run ``python episode-06-mnist-autoencoder/autoencoder.py --train`` from the
repository root. A valid cache is reused; an invalid existing cache is refused.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import pickle
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
EPISODE = "episode-06-mnist-autoencoder"
VERSION = 1
FILM_STANDARD = {
    "batch_size": 100, "fps": 24, "seconds": 100,
    "updates": 2400, "checkpoint_every_updates": 1,
}
CONFIG = {
    "seed": 42,
    "shuffle_seed": 42,
    "train_noise_seed": 43,
    "validation_noise_seed": 44,
    "test_noise_seed": 45,
    "training_size": 54_000,
    "validation_size": 6_000,
    "test_size": 10_000,
    "monitor_size": 256,
    "probe_size": 20,
    "widths": [784, 32, 16, 32, 784],
    "noise_std": 0.35,
    "learning_rate": 0.001,
    "loss": "mean_squared_error",
    "optimizer": "Adam",
    "ema_decay": 0.95,
    "validate_every_updates": 120,
    "cpu_threads": 4,
    "deterministic_algorithms": True,
}
ARCHIVE_MD5 = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


class InvalidCacheError(ValueError):
    """An existing cache does not describe this exact source and protocol."""


class DenoisingAutoencoder(nn.Module):
    """784 -> 32 -> 16 -> 32 -> 784; ReLU hidden layers, sigmoid pixels."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Linear(inputs, outputs)
            for inputs, outputs in zip(CONFIG["widths"][:-1], CONFIG["widths"][1:])
        )

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        if x.ndim < 2 or math.prod(x.shape[1:]) != 784:
            raise ValueError("Expected a batch of 784 pixels or 28 x 28 images.")
        features = [x.flatten(1)]
        for index, layer in enumerate(self.layers):
            output = layer(features[-1])
            features.append(torch.sigmoid(output) if index == 3 else torch.relu(output))
        return features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)[-1]


def _new_model() -> DenoisingAutoencoder:
    # Model construction does not consume any of the noise/shuffle streams.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CONFIG["seed"])
        return DenoisingAutoencoder()


def _film_standard(root: Path) -> dict[str, int]:
    path = root / "film_standard.json"
    standard = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else FILM_STANDARD.copy()
    if standard != FILM_STANDARD or any(type(value) is not int for value in standard.values()):
        raise ValueError("Episode 06 requires the original 2,400 x 100 shared film standard.")
    return standard


def source_fingerprint(root: Path | str = ROOT) -> str:
    """Bind the cache to the original module bytes, settings and data checksums."""
    source = Path(__file__).read_bytes()
    description = {
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "config": CONFIG, "film_standard": _film_standard(Path(root)),
        "archive_md5": ARCHIVE_MD5,
    }
    return hashlib.sha256(json.dumps(description, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _read_idx(path: Path, shape: tuple[int, ...]) -> torch.Tensor:
    if not path.is_file():
        raise FileNotFoundError(f"Missing MNIST archive: {path}")
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "md5").hexdigest()
    if checksum != ARCHIVE_MD5[path.name]:
        raise ValueError(f"MNIST checksum mismatch for {path.name}")
    with gzip.open(path, "rb") as stream:
        magic = stream.read(4)
        header = stream.read(4 * len(shape))
        payload = stream.read()
    if magic != bytes((0, 0, 8, len(shape))) or len(header) != 4 * len(shape):
        raise ValueError(f"Invalid IDX header in {path.name}")
    if struct.unpack(">" + "I" * len(shape), header) != shape or len(payload) != math.prod(shape):
        raise ValueError(f"Invalid IDX shape or payload length in {path.name}")
    return torch.from_numpy(np.frombuffer(payload, dtype=np.uint8).reshape(shape).copy())


def load_mnist(root: Path | str, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Read checksum-verified archives; labels are for inspection only."""
    if split not in ("train", "test"):
        raise ValueError("Choose train or test.")
    stem, size = ("train", 60_000) if split == "train" else ("t10k", 10_000)
    data = Path(root) / "mnist_data"
    pixels = _read_idx(data / f"{stem}-images-idx3-ubyte.gz", (size, 28, 28))
    labels = _read_idx(data / f"{stem}-labels-idx1-ubyte.gz", (size,)).long()
    if bool((labels > 9).any()):
        raise ValueError("MNIST labels must be digits 0 through 9.")
    return pixels.flatten(1).float().div_(255), labels


def add_noise(clean: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Fresh Gaussian corruption, clipped to [0, 1], without changing clean."""
    noise = torch.randn(clean.shape, dtype=clean.dtype, device=clean.device, generator=generator)
    return (clean + CONFIG["noise_std"] * noise).clamp(0, 1)


def prepare_training_data(root: Path | str = ROOT) -> dict[str, torch.Tensor]:
    clean, labels = load_mnist(root, "train")
    order = torch.randperm(60_000, generator=torch.Generator().manual_seed(CONFIG["seed"]))
    validation_ids, training_ids = order[:6_000].clone(), order[6_000:].clone()
    validation_clean = clean[validation_ids]
    validation_y = labels[validation_ids]
    probe_ids = torch.cat([
        torch.nonzero(validation_y[256:] == digit).flatten()[:2] + 256
        for digit in range(10)
    ])
    if len(probe_ids) != 20:
        raise ValueError("Validation needs two inspection probes per digit.")
    validation_noisy = add_noise(
        validation_clean, torch.Generator().manual_seed(CONFIG["validation_noise_seed"])
    )
    return {
        "train_clean": clean[training_ids],
        "validation_clean": validation_clean, "validation_noisy": validation_noisy,
        "validation_y": validation_y,
        "training_ids": training_ids, "validation_ids": validation_ids,
        "probe_ids": probe_ids,
    }


def training_batches() -> torch.Tensor:
    """Seeded, shuffled full passes, truncated after exactly 240,000 images."""
    generator = torch.Generator().manual_seed(CONFIG["shuffle_seed"])
    count = FILM_STANDARD["updates"] * FILM_STANDARD["batch_size"]
    passes = math.ceil(count / CONFIG["training_size"])
    order = torch.cat([
        torch.randperm(CONFIG["training_size"], generator=generator) for _ in range(passes)
    ])[:count]
    return order.reshape(FILM_STANDARD["updates"], FILM_STANDARD["batch_size"])


def train_batch(
    model: DenoisingAutoencoder,
    optimizer: torch.optim.Optimizer,
    clean: torch.Tensor,
    noise_generator: torch.Generator,
) -> float:
    """Optimize noisy pixels -> clean pixels. This API takes no digit labels."""
    model.train()
    noisy = add_noise(clean, noise_generator)
    optimizer.zero_grad(set_to_none=True)
    loss = nn.MSELoss()(model(noisy), clean)
    if not bool(torch.isfinite(loss)):
        raise ArithmeticError("Nonfinite training MSE.")
    loss.backward()
    optimizer.step()
    return loss.item()


def evaluate(
    model: DenoisingAutoencoder, noisy: torch.Tensor, clean: torch.Tensor,
    batch_size: int = 512,
) -> float:
    """Mean squared pixel error on already-fixed corruption; no random draws."""
    if noisy.shape != clean.shape or clean.ndim != 2 or clean.shape[1] != 784 or len(clean) == 0:
        raise ValueError("Evaluation expects matching nonempty (N, 784) tensors.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Evaluation batch size must be positive.")
    was_training = model.training
    model.eval()
    total = 0.0
    try:
        with torch.inference_mode():
            for start in range(0, len(clean), batch_size):
                target = clean[start:start + batch_size]
                total += nn.functional.mse_loss(
                    model(noisy[start:start + batch_size]), target, reduction="sum"
                ).item()
    finally:
        model.train(was_training)
    return total / clean.numel()


def clone_state(model: DenoisingAutoencoder) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise InvalidCacheError(message)


def _score(value: Any, name: str) -> None:
    _require(type(value) is float and math.isfinite(value) and 0 <= value <= 1, f"Invalid {name}.")


def _pixels(value: Any, shape: tuple[int, ...], name: str) -> None:
    _require(isinstance(value, torch.Tensor), f"Missing {name} tensor.")
    _require(value.device.type == "cpu" and value.dtype == torch.float32 and tuple(value.shape) == shape,
             f"Invalid {name} shape, device or dtype.")
    _require(bool(torch.isfinite(value).all()) and bool(((0 <= value) & (value <= 1)).all()),
             f"Invalid {name} pixels.")


def _validate_run(run: Any, root: Path) -> None:
    _require(isinstance(run, dict), "Cache must be a dictionary.")
    _require(type(run.get("version")) is int and run["version"] == VERSION, "Cache version changed.")
    _require(json.dumps(run.get("config"), sort_keys=True) == json.dumps(CONFIG, sort_keys=True),
             "Cache configuration changed.")
    _require(json.dumps(run.get("film_standard"), sort_keys=True) ==
             json.dumps(_film_standard(root), sort_keys=True), "Cache film standard changed.")
    _require(run.get("source_fingerprint") == source_fingerprint(root), "Cache source fingerprint changed.")
    for prefix, count in (("probe", 20), ("monitor", 256)):
        for kind in ("clean", "noisy"):
            _pixels(run.get(f"{prefix}_{kind}"), (count, 784), f"{prefix}_{kind}")
    probe_y = run.get("probe_y")
    _require(isinstance(probe_y, torch.Tensor) and probe_y.dtype == torch.int64 and
             probe_y.device.type == "cpu" and torch.equal(probe_y, torch.arange(10).repeat_interleave(2)),
             "Probe labels must be two inspection examples per digit.")
    split = run.get("data_split")
    _require(isinstance(split, dict), "Missing split provenance.")
    order = torch.randperm(60_000, generator=torch.Generator().manual_seed(CONFIG["seed"]))
    for name, expected in (("training_ids", order[6_000:]), ("validation_ids", order[:6_000])):
        actual = split.get(name)
        _require(isinstance(actual, torch.Tensor) and actual.dtype == torch.int64 and
                 actual.device.type == "cpu" and torch.equal(actual, expected), f"Invalid {name}.")
    probe_ids = split.get("probe_ids")
    _require(isinstance(probe_ids, torch.Tensor) and probe_ids.dtype == torch.int64 and
             probe_ids.device.type == "cpu" and tuple(probe_ids.shape) == (20,) and
             len(probe_ids.unique()) == 20 and bool(((probe_ids >= 256) & (probe_ids < 6000)).all()),
             "Probe and monitor holdouts overlap or have invalid indices.")
    # Recreate the fixed validation stream, including each probe's original offset.
    validation_noise = torch.randn((6000, 784), generator=torch.Generator().manual_seed(
        CONFIG["validation_noise_seed"]))
    for prefix, ids in (("monitor", torch.arange(256)), ("probe", probe_ids)):
        expected = (run[f"{prefix}_clean"] + CONFIG["noise_std"] * validation_noise[ids]).clamp(0, 1)
        _require(torch.equal(run[f"{prefix}_noisy"], expected), f"Invalid fixed {prefix} noise.")
    checkpoints = run.get("checkpoints")
    _require(isinstance(checkpoints, list) and len(checkpoints) == 2401, "Need all 2,401 checkpoint states.")
    shapes = {key: tuple(value.shape) for key, value in _new_model().state_dict().items()}
    storages: set[int] = set()
    previous_ema = None
    for step, checkpoint in enumerate(checkpoints):
        _require(isinstance(checkpoint, dict), f"Invalid checkpoint {step}.")
        for key, expected in (("step", step), ("batch_size", 100), ("images_seen", step * 100)):
            _require(type(checkpoint.get(key)) is int and checkpoint[key] == expected,
                     f"Invalid checkpoint {step} {key}.")
        _score(checkpoint.get("monitor_mse"), f"checkpoint {step} monitor MSE")
        if step == 0:
            _require(checkpoint.get("training_loss") is None and checkpoint.get("batch_loss") is None,
                     "Step 0 must be untrained.")
        else:
            _score(checkpoint.get("batch_loss"), f"checkpoint {step} batch MSE")
            _score(checkpoint.get("training_loss"), f"checkpoint {step} training EMA")
            expected_ema = (checkpoint["batch_loss"] if previous_ema is None else
                            0.95 * previous_ema + 0.05 * checkpoint["batch_loss"])
            _require(math.isclose(checkpoint["training_loss"], expected_ema, rel_tol=1e-12, abs_tol=1e-15),
                     f"Invalid training EMA at checkpoint {step}.")
            previous_ema = checkpoint["training_loss"]
        if step % 120 == 0:
            _score(checkpoint.get("full_val_mse"), f"checkpoint {step} full validation MSE")
        else:
            _require(checkpoint.get("full_val_mse") is None, f"Unexpected validation at step {step}.")
        state = checkpoint.get("state")
        _require(isinstance(state, dict) and set(state) == set(shapes), f"Wrong state keys at step {step}.")
        for key, shape in shapes.items():
            value = state[key]
            _require(isinstance(value, torch.Tensor) and value.device.type == "cpu" and
                     value.dtype == torch.float32 and tuple(value.shape) == shape and
                     not value.requires_grad and bool(torch.isfinite(value).all()),
                     f"Invalid state {key} at step {step}.")
            address = value.untyped_storage().data_ptr()
            _require(address not in storages, f"Checkpoint {step} shares mutable tensor storage.")
            storages.add(address)
    history = run.get("history")
    _require(isinstance(history, list) and len(history) == 21, "Need 21 validation history records.")
    for entry, step in zip(history, range(0, 2401, 120)):
        _require(isinstance(entry, dict) and type(entry.get("step")) is int and entry["step"] == step,
                 "Validation history steps changed.")
        _require(entry.get("validation_mse") == checkpoints[step]["full_val_mse"] and
                 entry.get("training_loss") == checkpoints[step]["training_loss"],
                 f"Validation history disagrees with checkpoint {step}.")
    metrics = run.get("test_metrics")
    _require(isinstance(metrics, dict), "Missing official test metrics.")
    for key in ("mse", "noisy_mse"):
        _score(metrics.get(key), f"test {key}")
    if "psnr_db" in metrics:
        _require(type(metrics["psnr_db"]) is float and math.isclose(
            metrics["psnr_db"], -10 * math.log10(metrics["mse"]), abs_tol=1e-10), "Invalid test PSNR.")


def load_run(cache_path: Path | str) -> dict[str, Any]:
    """Load only this source's complete CPU cache, using weights_only=True."""
    path = Path(cache_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        run = torch.load(path, map_location="cpu", weights_only=True)
        _validate_run(run, path.parent.parent.parent)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError, EOFError,
            pickle.UnpicklingError) as exc:
        raise InvalidCacheError(f"Invalid cache {path}; refusing overwrite: {exc}") from exc
    return run


def _train(root: Path) -> dict[str, Any]:
    fingerprint = source_fingerprint(root)
    # CPU execution and independent generators make the entire schedule repeatable.
    torch.set_num_threads(CONFIG["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    data = prepare_training_data(root)
    model = _new_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    noise_generator = torch.Generator().manual_seed(CONFIG["train_noise_seed"])
    monitor_clean = data["validation_clean"][:256].clone()
    monitor_noisy = data["validation_noisy"][:256].clone()
    checkpoints: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    loss_ema = None

    def record(step: int, batch_loss: float | None) -> None:
        full_val_mse = None
        if step % CONFIG["validate_every_updates"] == 0:
            full_val_mse = evaluate(model, data["validation_noisy"], data["validation_clean"])
            history.append({"step": step, "validation_mse": full_val_mse, "training_loss": loss_ema})
            print(f"Step {step:4d}/2400 | images {step * 100:6,d} | "
                  f"validation MSE {full_val_mse:.8f}", flush=True)
        checkpoints.append({
            "step": step, "batch_size": 100, "images_seen": step * 100,
            "training_loss": loss_ema, "batch_loss": batch_loss,
            "monitor_mse": evaluate(model, monitor_noisy, monitor_clean),
            "full_val_mse": full_val_mse, "state": clone_state(model),
        })

    record(0, None)
    for step, ids in enumerate(training_batches(), start=1):
        clean = data["train_clean"][ids]
        batch_loss = train_batch(model, optimizer, clean, noise_generator)
        loss_ema = batch_loss if loss_ema is None else 0.95 * loss_ema + 0.05 * batch_loss
        record(step, batch_loss)
    # Only the final, fixed-schedule model sees the official test split.
    test_clean, test_y = load_mnist(root, "test")
    test_noisy = add_noise(test_clean, torch.Generator().manual_seed(CONFIG["test_noise_seed"]))
    test_mse = evaluate(model, test_noisy, test_clean)
    test_metrics = {
        "mse": test_mse, "noisy_mse": nn.functional.mse_loss(test_noisy, test_clean).item(),
        "psnr_db": -10 * math.log10(test_mse),
    }
    example_ids = torch.tensor([int(torch.nonzero(test_y == digit)[0, 0]) for digit in range(10)])
    model.eval()
    with torch.inference_mode():
        examples = {
            "clean": test_clean[example_ids].clone(), "noisy": test_noisy[example_ids].clone(),
            "reconstruction": model(test_noisy[example_ids]).clone(),
            "y": test_y[example_ids].clone(), "indices": example_ids,
        }
    probe_ids = data["probe_ids"]
    run = {
        "version": VERSION, "config": CONFIG.copy(), "film_standard": _film_standard(root),
        "source_fingerprint": fingerprint, "checkpoints": checkpoints, "history": history,
        "probe_clean": data["validation_clean"][probe_ids].clone(),
        "probe_noisy": data["validation_noisy"][probe_ids].clone(),
        "probe_y": data["validation_y"][probe_ids].clone(),
        "monitor_clean": monitor_clean, "monitor_noisy": monitor_noisy,
        "data_split": {key: data[key].clone() for key in ("training_ids", "validation_ids", "probe_ids")},
        "test_metrics": test_metrics, "test_examples": examples,
    }
    _validate_run(run, root)
    return run


def train_or_load(root: Path | str = ROOT) -> dict[str, Any]:
    """Reuse a strictly valid cache; train all 2,400 batches only if missing."""
    root = Path(root).resolve()
    path = root / EPISODE / "code" / "verified_run.pt"
    if path.exists():
        run = load_run(path)
        print(f"Reused validated cache: {path}", flush=True)
        return run
    run = _train(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also refuses a cache that appeared while training.
    with path.open("xb") as stream:
        torch.save(run, stream)
    print(f"Saved {len(run['checkpoints']):,} checkpoints: {path}", flush=True)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Train the full schedule or reuse a valid cache.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root containing mnist_data.")
    arguments = parser.parse_args()
    if not arguments.train:
        parser.print_help()
        return
    run = train_or_load(arguments.root)
    print(json.dumps(run["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
