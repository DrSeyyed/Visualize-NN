"""One width-only comparison to frozen four_residual: 32/64/64 channels.

The inherited forward path, residual blocks, time embedding, data, optimizer,
schedule, EMA and sampler are unchanged. Only feature widths and per-head
attention dimension increase. No pretrained weights or import-time side effects.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
from torch import nn

import diffusion as d
import pilot_fours as p
import four_optimized as o
import four_residual as r

CONFIG = {**r.CONFIG, "experiment": "four_only_wide_v1", "channels": [32, 64, 64]}
BASELINE_SOURCE_SHA256 = "088c433f17346d3093c210f0e1784fbae1ce33e542622c5c94a07643ad2ebe95"
COMPARISON = "Width-only versus frozen B:32/64/64 instead of16/32/32, four attention heads with16 instead of8 channels; identical forward path/time embedding/data/training/sampler."


class GlobalAttention(nn.Module):
    """The frozen attention formula with 64 channels and four 16-dimension heads."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(4, 64)
        self.qkv = nn.Conv1d(64, 192, 1)
        self.projection = nn.Conv1d(64, 64, 1)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        q, k, v = self.qkv(self.norm(x).flatten(2)).reshape(batch, 3, 4, 16, -1).unbind(1)
        scale = 16 ** -.25
        weights = torch.softmax(torch.matmul(q.transpose(-1, -2) * scale, k * scale), dim=-1)
        attended = torch.matmul(v, weights.transpose(-1, -2)).reshape(batch, channels, -1)
        return x + self.projection(attended).reshape(batch, channels, height, width)


class WideUNet(r.ResidualUNet):
    """Construct only the wide modules; inherit both frozen forward methods."""

    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.time_mlp = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 64))
        self.in_conv = nn.Conv2d(1, 32, 3, padding=1)
        self.encoder28 = r.ResBlock(32, 32)
        self.down14 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.encoder14 = r.ResBlock(64, 64)
        self.down7 = nn.Conv2d(64, 64, 3, stride=2, padding=1)
        self.encoder7 = r.ResBlock(64, 64)
        self.attention7 = GlobalAttention()
        self.middle7 = r.ResBlock(64, 64)
        self.up14 = nn.Conv2d(64, 64, 3, padding=1)
        self.decoder14 = r.ResBlock(128, 64)
        self.up28 = nn.Conv2d(64, 32, 3, padding=1)
        self.decoder28 = r.ResBlock(64, 32)
        self.out_norm = nn.GroupNorm(4, 32)
        self.out_conv = nn.Conv2d(32, 1, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)


def _new_model() -> WideUNet:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return WideUNet().cpu().float()


def benchmark() -> dict:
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
    sources = {"candidate": p.file_sha256(Path(__file__)),
               **{name: p.file_sha256(Path(module.__file__)) for name, module in
                  (("four_residual", r), ("four_optimized", o), ("pilot_fours", p), ("diffusion", d))}}
    return {"sources_sha256": sources,
            "config_sha256": hashlib.sha256(d._json_bytes(CONFIG)).hexdigest(),
            "source_fingerprint": hashlib.sha256(d._json_bytes({"sources": sources, "config": CONFIG})).hexdigest()}


def run(output: Path, benchmark_result: dict | None = None) -> dict:
    root, folder = d.ROOT, d.ROOT / d.EPISODE
    output = output.resolve()
    if output != (folder / "code/fours_wide_v1").resolve():
        raise ValueError("Only the authorized code/fours_wide_v1 output directory is permitted.")
    if output.exists():
        raise FileExistsError(f"Single-run candidate refuses existing output: {output}")
    source_ids = fingerprints()
    if source_ids["sources_sha256"]["four_residual"] != BASELINE_SOURCE_SHA256:
        raise ValueError("Frozen B source changed.")
    if source_ids["sources_sha256"]["diffusion"] != p.SOURCE_SHA256:
        raise ValueError("Frozen diffusion source changed.")
    baseline_folder = folder / "code/fours_residual_v1"
    baseline_report = json.loads((baseline_folder / "metrics.json").read_text(encoding="utf-8"))
    protected = dict(baseline_report["protected_assets_unchanged"])
    if any(p.file_sha256(Path(path)) != expected for path, expected in protected.items()):
        raise ValueError("A previously protected input changed before the capacity comparison.")
    additional = [Path(r.__file__), folder / "test_four_residual.py", Path(o.__file__),
                  *sorted(baseline_folder.rglob("*")),
                  *sorted((folder / "code").glob("*audit*/*"))]
    protected.update({str(path): p.file_sha256(path) for path in additional if path.is_file()})
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    clean, labels = d.load_mnist(root, "train")
    train_ids, validation_ids = p.four_split_ids(labels)
    if (len(train_ids), len(validation_ids)) != (5277, 565):
        raise ValueError("Original four-only split counts changed.")
    training, validation = clean[train_ids].clone(), clean[validation_ids].clone()
    order = torch.randperm(60000, generator=torch.Generator().manual_seed(42))[:6000]
    selected = labels[order] == 4
    all_times, all_noise = d.fixed_noise(6000, 44)
    validation_t, validation_noise = all_times[selected].clone(), all_noise[selected].clone()
    noise, batches = p.declared_noise(), p.batch_indices(5277)
    del clean, labels, all_times, all_noise
    baseline_inputs = torch.load(baseline_folder / "declared_inputs.pt", map_location="cpu", weights_only=True)
    inputs = {"generation_noise": noise, "training_ids": train_ids, "validation_ids": validation_ids,
              "validation_t": validation_t, "validation_noise": validation_noise, "batch_indices": batches}
    if any(not torch.equal(value, baseline_inputs[name]) for name, value in inputs.items()):
        raise ValueError("Width-only candidate must use exactly the B data/corruption/batches/starts.")
    del baseline_inputs
    model = _new_model()
    averaged = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    generator = torch.Generator().manual_seed(43)
    parameter_count = sum(value.numel() for value in model.parameters())
    if not 500000 <= parameter_count <= 700000:
        raise ValueError("Unexpected width-only parameter count.")
    output.mkdir(parents=True, exist_ok=False)
    declaration = {"config": CONFIG, **source_ids, "parameter_count": parameter_count,
                   **{name + "_sha256": d._tensor_sha256(value) for name, value in inputs.items()},
                   "untouched_input_hashes": protected, "benchmark": benchmark_result,
                   "comparison": COMPARISON, "width_only_change": True,
                   "baseline_candidate": "four_only_residual_v1", "official_test_loaded": False,
                   "unseen_audit_bank_used": False, "failed_reference_audit_used": False,
                   "python_version": platform.python_version(), "torch_version": str(torch.__version__)}
    with (output / "declaration.json").open("x", encoding="utf-8") as stream:
        json.dump(declaration, stream, indent=2, allow_nan=False)
    with (output / "declared_inputs.pt").open("xb") as stream:
        torch.save(inputs, stream)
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
        progress(f"WIDE {step:4d}/2400 | raw v {raw['v_mse']:.6f} eps {raw['epsilon_mse']:.6f} | EMA v {ema['v_mse']:.6f} eps {ema['epsilon_mse']:.6f} | {time.perf_counter()-started:.1f}s")

    try:
        progress(f"WIDE: {parameter_count} parameters; width-only vs frozen B; 5277/565; 2400x100")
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
        p.save_grid(raw_samples, output / "raw_all100.png", "WIDE32/64/64 / RAW final2400 / DDIM32 / width-only vs B")
        p.save_grid(ema_samples, output / "ema_all100.png", "WIDE32/64/64 / EMA0.995 final2400 / DDIM32 / width-only vs B")
        raw_diversity, ema_diversity = p.nearest_training(raw_samples, training), p.nearest_training(ema_samples, training)
        after = {path: p.file_sha256(Path(path)) for path in protected}
        if after != protected or fingerprints() != source_ids:
            raise RuntimeError("A frozen source or protected input changed during this run.")
        report = {**declaration, "experiment": CONFIG["experiment"], "updates": 2400,
                  "batch_size": 100, "images_seen": 240000, "training_count": 5277,
                  "validation_count": 565, "generation_seed": 730041, "generation_count": 100,
                  "ddim_steps": 32, "parameter_ema_decay": .995, "training_seconds": training_seconds,
                  "total_seconds": time.perf_counter() - started, "history": history,
                  "raw_diversity": raw_diversity, "ema_diversity": ema_diversity,
                  "protected_assets_unchanged": after,
                  "quality_gate": "PENDING all100 raw/EMA review and new730043 audit by main after freeze; old730042 remains failed reference."}
        with (output / "pilot.pt").open("xb") as stream:
            torch.save({"report": report, "raw_checkpoints": raw_states, "ema_checkpoints": ema_states,
                        "raw_samples": raw_samples, "ema_samples": ema_samples,
                        "generation_noise": noise, "training_ids": train_ids,
                        "validation_ids": validation_ids}, stream)
        with (output / "metrics.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        progress("WIDE CANDIDATE FROZEN: " + str(output))
        return report
    finally:
        log.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--output", type=Path, default=d.ROOT / d.EPISODE / "code/fours_wide_v1")
    args = parser.parse_args()
    measured = benchmark()
    print(json.dumps(measured), flush=True)
    if not args.benchmark_only:
        run(args.output, measured)


if __name__ == "__main__":
    main()
