"""Optimization-only four experiment: late cosine LR and parameter EMA.

Same architecture/data/noise/budget as pilot_fours. The first 1,200 raw updates
must reproduce that pilot exactly. No original file is replaced or rendered.
EMA affects inference only; the optimizer always updates the raw model.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch

import diffusion as d
import pilot_fours as p

EMA_DECAY = .995


def learning_rate(step: int) -> float:
    if type(step) is not int or not 1 <= step <= 2400:
        raise ValueError("Choose a training update in 1..2400.")
    if step <= 1200:
        return .001
    progress = (step - 1200) / 1200
    return 1e-5 + (.001 - 1e-5) * (1 + math.cos(math.pi * progress)) / 2


@torch.no_grad()
def update_ema(averaged: torch.nn.Module, raw: torch.nn.Module, decay: float = EMA_DECAY) -> None:
    if not 0 <= decay < 1:
        raise ValueError("EMA decay must be in [0,1).")
    source, destination = raw.state_dict(), averaged.state_dict()
    if source.keys() != destination.keys():
        raise ValueError("EMA model keys differ.")
    for name, value in destination.items():
        if value.shape != source[name].shape or value.data_ptr() == source[name].data_ptr():
            raise ValueError("EMA state must have independent matching storage.")
        if value.is_floating_point():
            value.mul_(decay).add_(source[name], alpha=1 - decay)
        else:
            value.copy_(source[name])


def run(output: Path) -> dict:
    root = d.ROOT
    output = output.resolve()
    folder = root / d.EPISODE
    if output.exists():
        raise FileExistsError(output)
    if not output.is_relative_to((folder / "code").resolve()):
        raise ValueError("Output must stay in the ignored episode code folder.")
    if p.file_sha256(Path(d.__file__)) != p.SOURCE_SHA256:
        raise ValueError("Frozen model source changed.")
    original = torch.load(folder / "code/fours_pilot_v1/pilot.pt", map_location="cpu", weights_only=True)
    if p.file_sha256(Path(p.__file__)) != original["report"]["pilot_sha256"]:
        raise ValueError("Frozen first pilot source changed.")
    protected = {path: p.file_sha256(Path(path))
                 for path in original["report"]["protected_assets_unchanged"]}
    protected[str(folder / "code/fours_pilot_v1/pilot.pt")] = p.file_sha256(folder / "code/fours_pilot_v1/pilot.pt")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    clean, labels = d.load_mnist(root, "train")
    train_ids, val_ids = p.four_split_ids(labels)
    if not torch.equal(train_ids, original["training_ids"]) or not torch.equal(val_ids, original["validation_ids"]):
        raise ValueError("Control split differs from first pilot.")
    training, validation = clean[train_ids].clone(), clean[val_ids].clone()
    validation_order = torch.randperm(60000, generator=torch.Generator().manual_seed(42))[:6000]
    selected = labels[validation_order] == 4
    times, corruption = d.fixed_noise(6000, 44)
    times, corruption = times[selected].clone(), corruption[selected].clone()
    del clean, labels
    noise = p.declared_noise()
    model = d._new_model()
    averaged = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    generator = torch.Generator().manual_seed(43)
    reference = {item["step"]: item["state"] for item in original["checkpoints"]}
    history, raw_states, ema_states = [], [], []
    loss_ema = None
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    def record(step: int) -> None:
        raw = p.evaluate_both(model, validation, times, corruption)
        ema = p.evaluate_both(averaged, validation, times, corruption)
        state = d.clone_state(model)
        if step <= 1200 and not all(torch.equal(value, reference[step][key]) for key, value in state.items()):
            raise AssertionError(f"Optimization control failed before annealing: {step}.")
        raw_states.append({"step": step, "state": state})
        ema_states.append({"step": step, "state": d.clone_state(averaged)})
        history.append({"step": step, "learning_rate": .001 if step == 0 else learning_rate(step),
                        "training_v_ema": loss_ema, "raw": raw, "ema": ema})
        print(f"OPTIMIZED {step}/2400 | raw v {raw['v_mse']:.6f} | EMA v {ema['v_mse']:.6f} | {time.perf_counter()-started:.1f}s", flush=True)

    record(0)
    for step, indices in enumerate(p.batch_indices(len(training)), 1):
        optimizer.param_groups[0]["lr"] = learning_rate(step)
        loss = d.train_batch(model, optimizer, training[indices], generator)
        loss_ema = loss if loss_ema is None else .95 * loss_ema + .05 * loss
        update_ema(averaged, model)
        if step % 120 == 0:
            record(step)
    training_seconds = time.perf_counter() - started
    raw_samples, ema_samples = p.generate(model, noise), p.generate(averaged, noise)
    p.save_grid(raw_samples, output / "raw_all100.png", "LATE LR ANNEAL / raw final model / DDIM32")
    p.save_grid(ema_samples, output / "ema_all100.png", "LATE LR ANNEAL + PARAMETER EMA 0.995 / DDIM32")
    raw_diversity = p.nearest_training(raw_samples, training)
    ema_diversity = p.nearest_training(ema_samples, training)
    if any(p.file_sha256(Path(path)) != expected for path, expected in protected.items()):
        raise RuntimeError("A protected asset changed.")
    report = {"experiment": "four_only_optimization_v1", "parameter_count": sum(x.numel() for x in model.parameters()),
              "updates": 2400, "batch_size": 100, "training_count": len(training), "validation_count": len(validation),
              "training_seconds": training_seconds, "learning_rate": "0.001 for steps1..1200; cosine to0.00001 at2400",
              "parameter_ema_decay": EMA_DECAY, "first1200_raw_updates_match_first_pilot": True,
              "source_sha256": p.file_sha256(Path(__file__)), "baseline_source_sha256": p.SOURCE_SHA256,
              "generation_seed": 730041, "generation_count": 100, "official_test_loaded": False,
              "history": history, "raw_diversity": raw_diversity, "ema_diversity": ema_diversity,
              "protected_assets_unchanged": protected, "quality_gate": "PENDING all-sample visual review; classifier scores are secondary."}
    with (output / "pilot.pt").open("xb") as stream:
        torch.save({"report": report, "raw_checkpoints": raw_states, "ema_checkpoints": ema_states,
                    "training_ids": train_ids, "validation_ids": val_ids, "generation_noise": noise,
                    "raw_samples": raw_samples, "ema_samples": ema_samples}, stream)
    with (output / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print("OPTIMIZATION CANDIDATE COMPLETE: " + str(output), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=d.ROOT / d.EPISODE / "code/fours_optimized_v1")
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
