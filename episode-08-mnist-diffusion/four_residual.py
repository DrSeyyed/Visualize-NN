"""One compact residual/FiLM/attention four-only diffusion candidate.

Design reference: https://github.com/openai/improved-diffusion (ResBlock
scale/shift conditioning, residual attention, and resize/convolution upsampling).
This is a from-scratch implementation, with no pretrained weights. Architecture
AND optimization differ from pilot_fours; four_optimized is the optimizer control.
Importing this module performs no training, filesystem writes, or RNG draws.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import diffusion as d
import pilot_fours as p
import four_optimized as o

CONFIG = {
    "experiment": "four_only_residual_v1", "channels": [16, 32, 32],
    "spatial_scales": [28, 14, 7], "time_embedding_dim": 32,
    "time_hidden_dim": 64, "group_norm_groups": 4, "attention_heads": 4,
    "attention_resolution": 7, "residual_blocks": 6,
    "time_conditioning": "FiLM scale/shift after second GroupNorm",
    "upsampling": "nearest then 3x3 convolution", "dropout": 0.,
    "optimizer": "Adam", "learning_rate": .001, "final_learning_rate": 1e-5,
    "learning_rate_schedule": "constant updates1..1200; cosine updates1201..2400",
    "parameter_ema_decay": .995, "updates": 2400, "batch_size": 100,
    "checkpoint_every": 120, "seed": 42, "shuffle_seed": 42,
    "training_noise_seed": 43, "validation_noise_seed": 44,
    "generation_seed": 730041, "generation_count": 100, "ddim_steps": 32,
    "digit": 4, "training_count": 5277, "validation_count": 565,
    "loss": "v_mse", "schedule_and_sampler": "frozen diffusion.py",
    "cpu_threads": 4, "device": "cpu", "dtype": "float32",
    "deterministic_algorithms": True,
}


class ResBlock(nn.Module):
    """Two convolutions, preactivation, learned time scale/shift, residual path."""

    def __init__(self, incoming: int, outgoing: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(4, incoming)
        self.conv1 = nn.Conv2d(incoming, outgoing, 3, padding=1)
        self.time = nn.Linear(64, 2 * outgoing)
        self.norm2 = nn.GroupNorm(4, outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1)
        self.skip = nn.Identity() if incoming == outgoing else nn.Conv2d(incoming, outgoing, 1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time(F.silu(embedding)).chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return self.skip(x) + self.conv2(F.silu(h))


class GlobalAttention(nn.Module):
    """Four heads attend across every one of the 49 bottleneck positions."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(4, 32)
        self.qkv = nn.Conv1d(32, 96, 1)
        self.projection = nn.Conv1d(32, 32, 1)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        q, k, v = self.qkv(self.norm(x).flatten(2)).reshape(batch, 3, 4, 8, -1).unbind(1)
        # Symmetric scaling is the stable improved-diffusion attention form.
        scale = 8 ** -.25
        weights = torch.softmax(torch.matmul(q.transpose(-1, -2) * scale, k * scale), dim=-1)
        attended = torch.matmul(v, weights.transpose(-1, -2)).reshape(batch, channels, -1)
        return x + self.projection(attended).reshape(batch, channels, height, width)


class ResidualUNet(nn.Module):
    """28/14/7 scales, concat encoder skips, FiLM blocks, and 7x7 attention."""

    def __init__(self) -> None:
        super().__init__()
        self.time_mlp = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 64))
        self.in_conv = nn.Conv2d(1, 16, 3, padding=1)
        self.encoder28 = ResBlock(16, 16)
        self.down14 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.encoder14 = ResBlock(32, 32)
        self.down7 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.encoder7 = ResBlock(32, 32)
        self.attention7 = GlobalAttention()
        self.middle7 = ResBlock(32, 32)
        self.up14 = nn.Conv2d(32, 32, 3, padding=1)
        self.decoder14 = ResBlock(64, 32)
        self.up28 = nn.Conv2d(32, 16, 3, padding=1)
        self.decoder28 = ResBlock(32, 16)
        self.out_norm = nn.GroupNorm(4, 16)
        self.out_conv = nn.Conv2d(16, 1, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward_features(self, x_t: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:
        x_t = d._images(x_t)
        t = d._times(t, len(x_t))
        frequencies = torch.exp(-math.log(10000) * torch.arange(16, dtype=torch.float32) / 16)
        angles = t.float()[:, None] * frequencies[None, :]
        embedding = self.time_mlp(torch.cat((angles.cos(), angles.sin()), dim=1))
        e28 = self.encoder28(self.in_conv(x_t), embedding)
        e14 = self.encoder14(self.down14(e28), embedding)
        e7 = self.encoder7(self.down7(e14), embedding)
        attention = self.attention7(e7)
        middle = self.middle7(attention, embedding)
        up14 = self.up14(F.interpolate(middle, scale_factor=2, mode="nearest"))
        dec14 = self.decoder14(torch.cat((up14, e14), dim=1), embedding)
        up28 = self.up28(F.interpolate(dec14, scale_factor=2, mode="nearest"))
        dec28 = self.decoder28(torch.cat((up28, e28), dim=1), embedding)
        v_pred = self.out_conv(F.silu(self.out_norm(dec28)))
        alpha = d.SCHEDULE.extract(t, len(x_t))
        noise_pred = (1 - alpha).sqrt() * x_t + alpha.sqrt() * v_pred
        return {"input": x_t, "time_embedding": embedding, "encoder28": e28,
                "encoder14": e14, "encoder7": e7, "attention7": attention,
                "middle7": middle, "decoder14": dec14, "decoder28": dec28,
                "v_pred": v_pred, "noise_pred": noise_pred}

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x_t, t)["noise_pred"]


def _new_model() -> ResidualUNet:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return ResidualUNet().cpu().float()


def benchmark() -> dict:
    """Exactly one synthetic batch on a disposable model; never touches real data."""
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = _new_model()
    averaged = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    clean = torch.rand((100, 1, 28, 28), generator=torch.Generator().manual_seed(901))
    started = time.perf_counter()
    loss = d.train_batch(model, optimizer, clean, torch.Generator().manual_seed(902))
    o.update_ema(averaged, model)
    return {"parameter_count": sum(value.numel() for value in model.parameters()),
            "synthetic_batch_seconds": time.perf_counter() - started,
            "synthetic_batch_v_mse": loss, "synthetic_updates": 1,
            "discarded_model": True, "real_training_updates": 0}


def fingerprints() -> dict:
    sources = {name: p.file_sha256(Path(module.__file__)) for name, module in
               (("candidate", __import__(__name__)), ("diffusion", d),
                ("pilot_fours", p), ("four_optimized", o))}
    config_hash = hashlib.sha256(d._json_bytes(CONFIG)).hexdigest()
    return {"sources_sha256": sources, "config_sha256": config_hash,
            "source_fingerprint": hashlib.sha256(d._json_bytes({"sources": sources, "config": CONFIG})).hexdigest()}


def run(output: Path, benchmark_result: dict | None = None) -> dict:
    root, folder = d.ROOT, d.ROOT / d.EPISODE
    output = output.resolve()
    expected = (folder / "code/fours_residual_v1").resolve()
    if output != expected:
        raise ValueError("Only the authorized code/fours_residual_v1 output directory is permitted.")
    if output.exists():
        raise FileExistsError(f"Single-run candidate refuses existing output: {output}")
    if p.file_sha256(Path(d.__file__)) != p.SOURCE_SHA256:
        raise ValueError("Frozen diffusion source changed.")
    source_ids = fingerprints()
    protected_files = [Path(d.__file__), Path(p.__file__), folder / "test_pilot_fours.py",
                       folder / "training.ipynb", folder / "code/verified_run.pt",
                       *sorted((folder / "video").glob("*.mp4")),
                       root / "rendering/adapters_diffusion.py", root / "audio/ambient_soundtrack.py",
                       folder / "code/fours_pilot_v1/pilot.pt", root / "film_standard.json",
                       root / "mnist_data/train-images-idx3-ubyte.gz",
                       root / "mnist_data/train-labels-idx1-ubyte.gz"]
    protected = {str(path): p.file_sha256(path) for path in protected_files}
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    clean, labels = d.load_mnist(root, "train")
    train_ids, validation_ids = p.four_split_ids(labels)
    if (len(train_ids), len(validation_ids)) != (5277, 565):
        raise ValueError("Original four-only split counts changed.")
    training, validation = clean[train_ids].clone(), clean[validation_ids].clone()
    original_validation = torch.randperm(60000, generator=torch.Generator().manual_seed(42))[:6000]
    selected = labels[original_validation] == 4
    all_times, all_noise = d.fixed_noise(6000, 44)
    validation_t, validation_noise = all_times[selected].clone(), all_noise[selected].clone()
    noise = p.declared_noise()  # Persist all 100 unmodified starts BEFORE any update.
    batches = p.batch_indices(len(training))
    del clean, labels, all_times, all_noise
    model = _new_model()
    averaged = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    generator = torch.Generator().manual_seed(43)
    parameter_count = sum(value.numel() for value in model.parameters())
    if not 150000 <= parameter_count <= 250000:
        raise ValueError("Architecture exceeds the authorized compact parameter budget.")
    output.mkdir(parents=True, exist_ok=False)
    declaration = {"config": CONFIG, **source_ids, "parameter_count": parameter_count,
                   "generation_noise_sha256": d._tensor_sha256(noise),
                   "training_ids_sha256": d._tensor_sha256(train_ids),
                   "validation_ids_sha256": d._tensor_sha256(validation_ids),
                   "batches_sha256": d._tensor_sha256(batches),
                   "validation_t_sha256": d._tensor_sha256(validation_t),
                   "validation_noise_sha256": d._tensor_sha256(validation_noise),
                   "untouched_input_hashes": protected, "benchmark": benchmark_result,
                   "comparison": "Architecture and optimizer change together; four_optimized isolates optimizer.",
                   "official_test_loaded": False, "unseen_audit_bank_used": False,
                   "python_version": platform.python_version(), "torch_version": str(torch.__version__)}
    with (output / "declaration.json").open("x", encoding="utf-8") as stream:
        json.dump(declaration, stream, indent=2, allow_nan=False)
    with (output / "declared_inputs.pt").open("xb") as stream:
        torch.save({"generation_noise": noise, "training_ids": train_ids,
                    "validation_ids": validation_ids, "validation_t": validation_t,
                    "validation_noise": validation_noise, "batch_indices": batches}, stream)
    history, raw_states, ema_states, loss_ema = [], [], [], None
    started = time.perf_counter()
    log = (output / "training.log").open("x", encoding="utf-8", buffering=1)

    def progress(message: str) -> None:
        print(message, flush=True)
        log.write(message + "\n")

    def record(step: int) -> None:
        raw = p.evaluate_both(model, validation, validation_t, validation_noise)
        ema = p.evaluate_both(averaged, validation, validation_t, validation_noise)
        raw_state, ema_state = d.clone_state(model), d.clone_state(averaged)
        raw_states.append({"step": step, "state": raw_state, "state_sha256": d._state_sha256(raw_state)})
        ema_states.append({"step": step, "state": ema_state, "state_sha256": d._state_sha256(ema_state)})
        history.append({"step": step, "learning_rate": .001 if not step else o.learning_rate(step),
                        "training_v_ema": loss_ema, "raw": raw, "ema": ema,
                        "elapsed_seconds": time.perf_counter() - started})
        with (output / f"checkpoint_{step:04d}.pt").open("xb") as stream:
            torch.save({"step": step, "raw_state": raw_state, "ema_state": ema_state,
                        "optimizer": optimizer.state_dict(), "training_rng_state": generator.get_state(),
                        "metrics": history[-1], "declaration": declaration}, stream)
        with (output / "progress.json").open("w", encoding="utf-8") as stream:
            json.dump({"step": step, "history": history}, stream, indent=2, allow_nan=False)
        progress(f"RESIDUAL {step:4d}/2400 | raw v {raw['v_mse']:.6f} eps {raw['epsilon_mse']:.6f} | EMA v {ema['v_mse']:.6f} eps {ema['epsilon_mse']:.6f} | {time.perf_counter()-started:.1f}s")

    try:
        progress(f"RESIDUAL: {parameter_count} parameters; 5277 train / 565 validation; 2400 x 100")
        record(0)
        for step, indices in enumerate(batches, 1):
            optimizer.param_groups[0]["lr"] = o.learning_rate(step)
            loss = d.train_batch(model, optimizer, training[indices], generator)
            o.update_ema(averaged, model)
            loss_ema = loss if loss_ema is None else .95 * loss_ema + .05 * loss
            if step % 120 == 0:
                record(step)
        training_seconds = time.perf_counter() - started
        raw_samples, ema_samples = p.generate(model, noise), p.generate(averaged, noise)
        p.save_grid(raw_samples, output / "raw_all100.png", "RESIDUAL FiLM + GLOBAL ATTENTION / RAW final2400 / DDIM32")
        p.save_grid(ema_samples, output / "ema_all100.png", "RESIDUAL FiLM + GLOBAL ATTENTION / EMA0.995 final2400 / DDIM32")
        raw_diversity = p.nearest_training(raw_samples, training)
        ema_diversity = p.nearest_training(ema_samples, training)
        after = {path: p.file_sha256(Path(path)) for path in protected}
        if after != protected or fingerprints() != source_ids:
            raise RuntimeError("A frozen source or protected input changed during this run.")
        report = {**declaration, "experiment": CONFIG["experiment"], "parameter_count": parameter_count,
                  "updates": 2400, "batch_size": 100, "images_seen": 240000,
                  "training_count": len(training), "validation_count": len(validation),
                  "generation_seed": 730041, "generation_count": 100, "ddim_steps": 32,
                  "parameter_ema_decay": .995, "training_seconds": training_seconds,
                  "total_seconds": time.perf_counter() - started, "history": history,
                  "raw_diversity": raw_diversity, "ema_diversity": ema_diversity,
                  "protected_assets_unchanged": after,
                  "quality_gate": "PENDING all100 raw and EMA visual review; new730042 audit reserved for main after freeze."}
        with (output / "pilot.pt").open("xb") as stream:
            torch.save({"report": report, "raw_checkpoints": raw_states, "ema_checkpoints": ema_states,
                        "raw_samples": raw_samples, "ema_samples": ema_samples,
                        "generation_noise": noise, "training_ids": train_ids,
                        "validation_ids": validation_ids}, stream)
        with (output / "metrics.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        progress("RESIDUAL CANDIDATE FROZEN: " + str(output))
        return report
    finally:
        log.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--output", type=Path, default=d.ROOT / d.EPISODE / "code/fours_residual_v1")
    args = parser.parse_args()
    measured = benchmark()
    print(json.dumps(measured), flush=True)
    if not args.benchmark_only:
        run(args.output, measured)


if __name__ == "__main__":
    main()
