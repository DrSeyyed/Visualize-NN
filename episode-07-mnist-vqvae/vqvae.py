"""Small, clean-to-clean MNIST VQ-VAE and a complete, validated training replay.

Equation 3: https://arxiv.org/html/1711.00937v2
Run this module with --train to train once or reuse the exact validated cache.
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
EPISODE = "episode-07-mnist-vqvae"
VERSION = 1
FILM_STANDARD = {
    "batch_size": 100, "fps": 24, "seconds": 100,
    "updates": 2400, "checkpoint_every_updates": 1,
}
CONFIG = {
    "seed": 42, "shuffle_seed": 42,
    "training_size": 54_000, "validation_size": 6_000, "test_size": 10_000,
    "monitor_size": 256, "probe_size": 20,
    "encoder_channels": [1, 16, 32], "embedding_dim": 8,
    "num_embeddings": 32, "latent_grid": [7, 7],
    "codebook_initialization": "uniform(-1/32,1/32)",
    "commitment_cost": 0.25, "learning_rate": 0.001, "optimizer": "Adam",
    "loss": "reconstruction_mse+codebook_mse+0.25*commitment_mse",
    "ema_decay": 0.95, "validate_every_updates": 120,
    "cpu_threads": 4, "deterministic_algorithms": True,
    "dtype": "float32", "device": "cpu", "task": "clean_to_clean_reconstruction",
    "codebook_update": "gradient_descent_no_resets",
}
ARCHIVE_MD5 = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
LOSS_KEYS = ("reconstruction_mse", "codebook_loss", "commitment_loss", "total")


class InvalidCacheError(ValueError):
    """An existing cache does not match this source, data and training protocol."""


def _images(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2 and x.shape[1] == 784:
        x = x.reshape(-1, 1, 28, 28)
    if x.ndim != 4 or tuple(x.shape[1:]) != (1, 28, 28) or len(x) == 0:
        raise ValueError("Expected nonempty (N, 784) or (N, 1, 28, 28) pixels.")
    if x.device.type != "cpu" or x.dtype != torch.float32:
        raise ValueError("Episode 07 uses float32 CPU pixels.")
    return x


class VQVAE(nn.Module):
    """28x28 pixels -> 7x7 indices from 32 learned 8D vectors -> 28x28 pixels."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 4, 2, 1)
        self.conv2 = nn.Conv2d(16, 32, 4, 2, 1)
        self.project = nn.Conv2d(32, 8, 1)
        self.codebook = nn.Embedding(32, 8)
        nn.init.uniform_(self.codebook.weight, -1 / 32, 1 / 32)
        self.deconv1 = nn.ConvTranspose2d(8, 16, 4, 2, 1)
        self.deconv2 = nn.ConvTranspose2d(16, 1, 4, 2, 1)

    def quantize(self, encoded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Actual nearest lookup; argmin has no invented derivative.

        The returned quantized tensor is connected to selected embedding rows,
        but not to the encoder. The decoder's straight-through path is separate.
        """
        if encoded.ndim != 4 or tuple(encoded.shape[1:]) != (8, 7, 7):
            raise ValueError("Quantization expects (N, 8, 7, 7).")
        vectors = encoded.permute(0, 2, 3, 1).reshape(-1, 8)
        dictionary = self.codebook.weight
        distances = (vectors.square().sum(1, keepdim=True)
                     + dictionary.square().sum(1).unsqueeze(0)
                     - 2 * vectors @ dictionary.T)
        indices = distances.argmin(dim=1).reshape(len(encoded), 7, 7)
        quantized = self.codebook(indices).permute(0, 3, 1, 2).contiguous()
        return quantized, indices

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = _images(x)
        encoder1 = F.relu(self.conv1(x))
        encoder2 = F.relu(self.conv2(encoder1))
        encoded = self.project(encoder2)
        quantized, indices = self.quantize(encoded)
        # Value: the nearest vector. Derivative to the encoder: identity.
        # Reconstruction does not directly update the codebook through this path.
        straight_through = encoded + (quantized - encoded).detach()
        decoder1 = F.relu(self.deconv1(straight_through))
        reconstruction = torch.sigmoid(self.deconv2(decoder1))
        return {
            "input": x, "encoder1": encoder1, "encoder2": encoder2,
            "encoded": encoded, "quantized": quantized, "indices": indices,
            "decoder1": decoder1, "reconstruction": reconstruction,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)["reconstruction"]

    def loss_terms(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Equation-3 routing, with each MSE averaged over its tensor elements."""
        encoded, quantized = features["encoded"], features["quantized"]
        reconstruction = F.mse_loss(features["reconstruction"], features["input"])
        codebook = F.mse_loss(quantized, encoded.detach())
        commitment = F.mse_loss(encoded, quantized.detach())
        return {
            "reconstruction_mse": reconstruction, "codebook_loss": codebook,
            "commitment_loss": commitment,
            "total": reconstruction + codebook + CONFIG["commitment_cost"] * commitment,
        }


def _new_model() -> VQVAE:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CONFIG["seed"])
        return VQVAE().cpu().float()


def _film_standard(root: Path) -> dict[str, int]:
    path = root / "film_standard.json"
    standard = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else FILM_STANDARD.copy()
    if standard != FILM_STANDARD or any(type(value) is not int for value in standard.values()):
        raise ValueError("Episode 07 requires the original 2,400 x 100 film standard.")
    return standard


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def source_fingerprint(root: Path | str = ROOT) -> str:
    """Bind the run to immutable module bytes, protocol and archive checksums."""
    return hashlib.sha256(_json_bytes({
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "config": CONFIG, "film_standard": _film_standard(Path(root)),
        "archive_md5": ARCHIVE_MD5,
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
    """Checksum-verified clean float32 NCHW pixels in [0,1]; labels for inspection."""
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
    order = torch.randperm(60_000, generator=torch.Generator().manual_seed(CONFIG["seed"]))
    validation_ids, training_ids = order[:6000].clone(), order[6000:].clone()
    validation_clean, validation_y = clean[validation_ids], labels[validation_ids]
    probe_ids = torch.cat([
        torch.nonzero(validation_y[256:] == digit).flatten()[:2] + 256
        for digit in range(10)
    ])
    if len(probe_ids) != 20:
        raise ValueError("Validation needs two inspection probes per digit.")
    return {
        "train_clean": clean[training_ids], "validation_clean": validation_clean,
        "validation_y": validation_y, "training_ids": training_ids,
        "validation_ids": validation_ids, "probe_ids": probe_ids,
    }


def training_batches() -> torch.Tensor:
    """Exactly 2,400 full, shuffled batches of 100; independent seed-42 stream."""
    generator = torch.Generator().manual_seed(CONFIG["shuffle_seed"])
    count = FILM_STANDARD["updates"] * FILM_STANDARD["batch_size"]
    passes = math.ceil(count / CONFIG["training_size"])
    order = torch.cat([
        torch.randperm(CONFIG["training_size"], generator=generator) for _ in range(passes)
    ])[:count]
    return order.reshape(FILM_STANDARD["updates"], FILM_STANDARD["batch_size"])


def train_batch(model: VQVAE, optimizer: torch.optim.Optimizer,
                clean: torch.Tensor) -> dict[str, float]:
    """One clean -> clean update; no labels, corruption, prior or resets."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = model.loss_terms(model.forward_features(clean))
    if not all(bool(torch.isfinite(value)) for value in losses.values()):
        raise ArithmeticError("Nonfinite VQ-VAE loss.")
    losses["total"].backward()
    optimizer.step()
    return {key: value.item() for key, value in losses.items()}


def code_usage(counts: torch.Tensor) -> tuple[float, int]:
    """exp(entropy) over all selections, using natural logarithms and float64."""
    if (counts.device.type != "cpu" or counts.dtype != torch.int64
            or tuple(counts.shape) != (32,) or bool((counts < 0).any()) or counts.sum().item() == 0):
        raise ValueError("Expected 32 nonnegative CPU long counts with positive total.")
    positive = counts[counts > 0].double()
    probabilities = positive / counts.sum().item()
    return float(torch.exp(-(probabilities * probabilities.log()).sum()).item()), len(positive)


def evaluate(model: VQVAE, clean: torch.Tensor, batch_size: int = 512) -> dict[str, Any]:
    """Post-update reconstruction error and dataset-wide index usage; no random draws."""
    clean = _images(clean)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Evaluation batch size must be positive.")
    was_training = model.training
    model.eval()
    total = 0.0
    counts = torch.zeros(32, dtype=torch.long)
    try:
        with torch.inference_mode():
            for start in range(0, len(clean), batch_size):
                target = clean[start:start + batch_size]
                features = model.forward_features(target)
                total += F.mse_loss(features["reconstruction"], target, reduction="sum").item()
                counts += torch.bincount(features["indices"].flatten(), minlength=32)
    finally:
        model.train(was_training)
    mse = total / clean.numel()
    perplexity, used = code_usage(counts)
    return {"mse": mse, "psnr_db": -10 * math.log10(mse) if mse > 0 else float("inf"),
            "perplexity": perplexity, "codes_used": used, "code_counts": counts}


def clone_state(model: VQVAE) -> dict[str, torch.Tensor]:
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
    return hashlib.sha256(_json_bytes({
        key: value.tolist() if isinstance(value, torch.Tensor) else value
        for key, value in checkpoint.items() if key not in ("state", "record_sha256")
    })).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise InvalidCacheError(message)


def _score(value: Any, name: str, bounded: bool = False) -> None:
    _require(type(value) is float and math.isfinite(value) and value >= 0
             and (not bounded or value <= 1), f"Invalid {name}.")


def _pixels(value: Any, count: int, name: str) -> None:
    _require(isinstance(value, torch.Tensor), f"Missing {name} tensor.")
    _require(value.device.type == "cpu" and value.dtype == torch.float32
             and tuple(value.shape) == (count, 1, 28, 28), f"Invalid {name} shape/device/dtype.")
    _require(bool(torch.isfinite(value).all()) and bool(((0 <= value) & (value <= 1)).all()),
             f"Invalid {name} pixels.")


def _usage_guard(counts: Any, perplexity: Any, used: Any, selections: int, name: str) -> None:
    _require(isinstance(counts, torch.Tensor) and counts.device.type == "cpu"
             and counts.dtype == torch.int64 and tuple(counts.shape) == (32,)
             and bool((counts >= 0).all()) and counts.sum().item() == selections,
             f"Invalid {name} code counts.")
    expected, expected_used = code_usage(counts)
    _require(type(used) is int and used == expected_used, f"Invalid {name} codes used.")
    _require(type(perplexity) is float and math.isfinite(perplexity)
             and math.isclose(perplexity, expected, rel_tol=1e-12, abs_tol=1e-12),
             f"Invalid {name} perplexity.")


def _validate_run(run: Any, root: Path) -> None:
    _require(isinstance(run, dict), "Cache must be a dictionary.")
    _require(type(run.get("version")) is int and run["version"] == VERSION, "Cache version changed.")
    _require(_json_bytes(run.get("config")) == _json_bytes(CONFIG), "Cache configuration changed.")
    _require(_json_bytes(run.get("film_standard")) == _json_bytes(_film_standard(root)),
             "Cache film standard changed.")
    _require(run.get("source_fingerprint") == source_fingerprint(root), "Cache source fingerprint changed.")
    _score(run.get("training_seconds"), "training runtime")
    for name, size in (("probe_clean", 20), ("monitor_clean", 256)):
        _pixels(run.get(name), size, name)
    probe_y = run.get("probe_y")
    _require(isinstance(probe_y, torch.Tensor) and probe_y.dtype == torch.long
             and probe_y.device.type == "cpu"
             and torch.equal(probe_y, torch.arange(10).repeat_interleave(2)), "Invalid probe labels.")
    # Verify actual archive bytes and exact holdouts, not just plausible indices.
    data = prepare_training_data(root)
    split = run.get("data_split")
    _require(isinstance(split, dict), "Missing split provenance.")
    for name in ("training_ids", "validation_ids", "probe_ids"):
        actual = split.get(name)
        _require(isinstance(actual, torch.Tensor) and actual.device.type == "cpu"
                 and actual.dtype == torch.long and torch.equal(actual, data[name]), f"Invalid {name}.")
    _require(split.get("batch_schedule_sha256") == _tensor_sha256(training_batches()),
             "Invalid batch schedule fingerprint.")
    _require(torch.equal(run["monitor_clean"], data["validation_clean"][:256]),
             "Monitor pixels differ from the dataset.")
    _require(torch.equal(run["probe_clean"], data["validation_clean"][data["probe_ids"]]),
             "Probe pixels differ from the dataset.")
    del data
    checkpoints = run.get("checkpoints")
    _require(isinstance(checkpoints, list) and len(checkpoints) == 2401, "Need all 2,401 checkpoint states.")
    initial = clone_state(_new_model())
    shapes = {key: tuple(value.shape) for key, value in initial.items()}
    storages: set[int] = set()
    previous_ema = None
    state_hashes: set[str] = set()
    for step, checkpoint in enumerate(checkpoints):
        _require(isinstance(checkpoint, dict), f"Invalid checkpoint {step}.")
        for key, expected in (("step", step), ("batch_size", 100), ("images_seen", step * 100)):
            _require(type(checkpoint.get(key)) is int and checkpoint[key] == expected,
                     f"Invalid checkpoint {step} {key}.")
        _score(checkpoint.get("monitor_mse"), f"checkpoint {step} monitor MSE", bounded=True)
        _usage_guard(checkpoint.get("monitor_code_counts"), checkpoint.get("monitor_perplexity"),
                     checkpoint.get("monitor_codes_used"), 256 * 49, f"checkpoint {step} monitor")
        component_fields = ("batch_reconstruction_mse", "batch_codebook_loss", "batch_commitment_loss")
        if step == 0:
            _require(all(checkpoint.get(key) is None for key in
                         ("training_loss", "batch_loss", *component_fields)), "Step 0 must be untrained.")
        else:
            for key in ("training_loss", "batch_loss", *component_fields):
                _score(checkpoint.get(key), f"checkpoint {step} {key}", bounded=key == component_fields[0])
            expected_total = (checkpoint[component_fields[0]] + checkpoint[component_fields[1]]
                              + CONFIG["commitment_cost"] * checkpoint[component_fields[2]])
            _require(math.isclose(checkpoint["batch_loss"], expected_total, rel_tol=2e-7, abs_tol=1e-8),
                     f"Invalid total objective at checkpoint {step}.")
            expected_ema = (checkpoint["batch_loss"] if previous_ema is None else
                            0.95 * previous_ema + 0.05 * checkpoint["batch_loss"])
            _require(math.isclose(checkpoint["training_loss"], expected_ema, rel_tol=1e-12, abs_tol=1e-15),
                     f"Invalid training EMA at checkpoint {step}.")
            previous_ema = checkpoint["training_loss"]
        if step % 120 == 0:
            _score(checkpoint.get("full_val_mse"), f"checkpoint {step} full validation MSE", bounded=True)
        else:
            _require(checkpoint.get("full_val_mse") is None, f"Unexpected validation at step {step}.")
        state = checkpoint.get("state")
        _require(isinstance(state, dict) and set(state) == set(shapes), f"Wrong state keys at step {step}.")
        for key, shape in shapes.items():
            value = state[key]
            _require(isinstance(value, torch.Tensor) and value.device.type == "cpu"
                     and value.dtype == torch.float32 and tuple(value.shape) == shape
                     and not value.requires_grad and bool(torch.isfinite(value).all()),
                     f"Invalid state {key} at step {step}.")
            address = value.untyped_storage().data_ptr()
            _require(address not in storages, f"Checkpoint {step} shares mutable tensor storage.")
            storages.add(address)
        digest = _state_sha256(state)
        _require(checkpoint.get("state_sha256") == digest, f"State checksum mismatch at step {step}.")
        _require(digest not in state_hashes, f"Checkpoint {step} repeats an earlier state.")
        state_hashes.add(digest)
        if step == 0:
            _require(all(torch.equal(state[key], initial[key]) for key in shapes), "Wrong seed-42 initial state.")
        _require(checkpoint.get("record_sha256") == _record_sha256(checkpoint),
                 f"Checkpoint {step} record checksum mismatch.")
    history = run.get("history")
    _require(isinstance(history, list) and len(history) == 21, "Need 21 validation history records.")
    for entry, step in zip(history, range(0, 2401, 120)):
        _require(isinstance(entry, dict) and type(entry.get("step")) is int and entry["step"] == step,
                 "Validation history steps changed.")
        _require(entry.get("validation_mse") == checkpoints[step]["full_val_mse"]
                 and entry.get("training_loss") == checkpoints[step]["training_loss"],
                 f"Validation history disagrees with checkpoint {step}.")
    metrics = run.get("test_metrics")
    _require(isinstance(metrics, dict), "Missing official test metrics.")
    _score(metrics.get("mse"), "test MSE", bounded=True)
    expected_psnr = -10 * math.log10(metrics["mse"]) if metrics["mse"] > 0 else float("inf")
    _require(type(metrics.get("psnr_db")) is float
             and math.isclose(metrics["psnr_db"], expected_psnr, abs_tol=1e-10), "Invalid test PSNR.")
    _usage_guard(metrics.get("code_counts"), metrics.get("perplexity"), metrics.get("codes_used"),
                 10_000 * 49, "test")


def load_run(cache: Path | str) -> dict[str, Any]:
    """Load only the exact complete cache, explicitly using weights_only=True."""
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
    model = _new_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    monitor_clean = data["validation_clean"][:256].clone()
    checkpoints: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    loss_ema = None

    def record(step: int, losses: dict[str, float] | None) -> None:
        full_val_mse = None
        if step % CONFIG["validate_every_updates"] == 0:
            full_val_mse = evaluate(model, data["validation_clean"])["mse"]
            history.append({"step": step, "validation_mse": full_val_mse, "training_loss": loss_ema})
        monitor = evaluate(model, monitor_clean)
        state = clone_state(model)
        checkpoint = {
            "step": step, "batch_size": 100, "images_seen": step * 100,
            "training_loss": loss_ema, "batch_loss": None if losses is None else losses["total"],
            "batch_reconstruction_mse": None if losses is None else losses["reconstruction_mse"],
            "batch_codebook_loss": None if losses is None else losses["codebook_loss"],
            "batch_commitment_loss": None if losses is None else losses["commitment_loss"],
            "monitor_mse": monitor["mse"], "monitor_perplexity": monitor["perplexity"],
            "monitor_codes_used": monitor["codes_used"], "monitor_code_counts": monitor["code_counts"].clone(),
            "full_val_mse": full_val_mse, "state": state, "state_sha256": _state_sha256(state),
        }
        checkpoint["record_sha256"] = _record_sha256(checkpoint)
        checkpoints.append(checkpoint)
        if full_val_mse is not None:
            print(f"Step {step:4d}/2400 | images {step * 100:6,d} | validation MSE {full_val_mse:.8f} | "
                  f"monitor codes {monitor['codes_used']:2d}/32 | perplexity {monitor['perplexity']:.3f}", flush=True)

    record(0, None)
    schedule = training_batches()
    for step, ids in enumerate(schedule, start=1):
        losses = train_batch(model, optimizer, data["train_clean"][ids])
        loss_ema = losses["total"] if loss_ema is None else 0.95 * loss_ema + 0.05 * losses["total"]
        record(step, losses)
    # Test images are first loaded only after the predetermined final update.
    test_clean, _ = load_mnist(root, "test")
    test_metrics = evaluate(model, test_clean)
    run = {
        "version": VERSION, "config": CONFIG.copy(), "film_standard": _film_standard(root),
        "source_fingerprint": fingerprint, "checkpoints": checkpoints, "history": history,
        "probe_clean": data["validation_clean"][data["probe_ids"]].clone(),
        "probe_y": data["validation_y"][data["probe_ids"]].clone(), "monitor_clean": monitor_clean,
        "data_split": {**{key: data[key].clone() for key in ("training_ids", "validation_ids", "probe_ids")},
                       "batch_schedule_sha256": _tensor_sha256(schedule)},
        "test_metrics": test_metrics, "training_seconds": float(time.perf_counter() - started),
        "runtime": {"torch": str(torch.__version__), "python": platform.python_version(),
                    "device": "cpu", "dtype": "float32"},
    }
    _require(source_fingerprint(root) == fingerprint, "Source changed during training; refusing to save.")
    _validate_run(run, root)
    return run


def train_or_load(root: Path | str = ROOT) -> dict[str, Any]:
    """Reuse a valid cache; never overwrite or retrain an existing stale cache."""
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
    print(f"Saved {len(run['checkpoints']):,} checkpoints: {path}", flush=True)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Train the full run or reuse its validated cache.")
    parser.add_argument("--root", type=Path, default=ROOT)
    arguments = parser.parse_args()
    if not arguments.train:
        parser.print_help()
        return
    run = train_or_load(arguments.root)
    print(json.dumps({key: value.tolist() if isinstance(value, torch.Tensor) else value
                      for key, value in run["test_metrics"].items()}, indent=2))
    print(f"Training and measurement runtime: {run['training_seconds']:.3f} seconds")


if __name__ == "__main__":
    main()
