"""Controlled four-only development pilot; never replaces the recorded episode.

Keep the frozen v model, Adam, seeds and 2,400 x 100 update budget. Filter the
original train/validation split to fours. Compare 100 declared noise inputs with
the existing all-digit model. No official-test images, film rendering or uploads.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

import diffusion as d

SOURCE_SHA256 = "fbd572f103c52315c2df5b03520d194aeec1da24de90f68be5b20510810a0a1d"
UPDATES, BATCH_SIZE, GENERATION_SEED, GENERATION_COUNT = 2400, 100, 730041, 100


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def four_split_ids(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Filter AFTER the original seed-42 54k/6k split; never move holdouts."""
    if labels.dtype != torch.long or labels.device.type != "cpu" or labels.shape != (60000,):
        raise ValueError("Expected the original 60,000 CPU long training labels.")
    order = torch.randperm(60000, generator=torch.Generator().manual_seed(42))
    training, validation = order[6000:], order[:6000]
    return training[labels[training] == 4], validation[labels[validation] == 4]


def batch_indices(count: int, updates: int = UPDATES,
                  batch_size: int = BATCH_SIZE) -> torch.Tensor:
    """Concatenate shuffled complete passes, retaining every image at boundaries.

    A boundary can fall inside a batch because the four-only subset size need
    not be divisible by 100. Such a batch can contain an image from both passes.
    """
    if any(type(x) is not int or x < 1 for x in (count, updates, batch_size)):
        raise ValueError("Counts must be positive integers.")
    generator = torch.Generator().manual_seed(42)
    needed = updates * batch_size
    return torch.cat([torch.randperm(count, generator=generator)
                      for _ in range(math.ceil(needed / count))])[:needed].reshape(updates, batch_size)


def declared_noise() -> torch.Tensor:
    return torch.randn((GENERATION_COUNT, 1, 28, 28),
                       generator=torch.Generator().manual_seed(GENERATION_SEED))


def evaluate_both(model: d.TinyUNet, clean: torch.Tensor, times: torch.Tensor,
                  noise: torch.Tensor) -> dict[str, float]:
    """Measure distinct v and derived-epsilon MSE on the identical corruption."""
    was_training = model.training
    model.eval()
    v_sum, epsilon_sum = 0., 0.
    try:
        with torch.inference_mode():
            for start in range(0, len(clean), 256):
                c, t, eps = clean[start:start + 256], times[start:start + 256], noise[start:start + 256]
                alpha = d.SCHEDULE.extract(t, len(c))
                x0 = 2 * c - 1
                features = model.forward_features(d.q_sample(x0, t, eps), t)
                target = alpha.sqrt() * eps - (1 - alpha).sqrt() * x0
                v_sum += F.mse_loss(features["v_pred"], target, reduction="sum").item()
                epsilon_sum += F.mse_loss(features["noise_pred"], eps, reduction="sum").item()
    finally:
        model.train(was_training)
    return {"v_mse": v_sum / clean.numel(), "epsilon_mse": epsilon_sum / clean.numel()}


def generate(model: d.TinyUNet, noise: torch.Tensor) -> torch.Tensor:
    return torch.cat([d.ddim_sample(model, noise[i:i + 10], steps=32)["samples"]
                      for i in range(0, len(noise), 10)])


def save_grid(samples: torch.Tensor, destination: Path, title: str) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    image = Image.new("RGB", (1120, 1424), "#111827")
    draw = ImageDraw.Draw(image)
    draw.text((10, 10), title, fill="white")
    draw.text((10, 26), "All 100 starts, seed 730041, original order; no selected samples", fill="white")
    for number, value in enumerate(samples):
        x, y = (number % 10) * 112, (number // 10) * 138 + 44
        draw.text((x + 4, y + 1), str(number + 1), fill="white")
        pixels = (value.reshape(28, 28) * 255).round().clamp(0, 255).to(torch.uint8).numpy()
        patch = Image.fromarray(pixels).resize((112, 112), Image.Resampling.NEAREST)
        image.paste(patch, (x, y + 20))
    image.save(destination)
    image.close()


def nearest_training(samples: torch.Tensor, training: torch.Tensor) -> dict:
    """Pixel nearest neighbours are a copying diagnostic, not semantic quality."""
    generated = samples.reshape(len(samples), -1).double()
    real = training.reshape(len(training), -1).double()
    distances = torch.cdist(generated, real).square() / generated.shape[1]
    closest_mse, closest_ids = distances.min(1)
    among = torch.cdist(generated, generated).square() / generated.shape[1]
    among.fill_diagonal_(float("inf"))
    quantized = (samples * 255).round().clamp(0, 255).to(torch.uint8)
    return {"unique_8bit_images": len({hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in quantized}),
            "unique_nearest_training_images": len(set(closest_ids.tolist())),
            "nearest_training_indices": closest_ids.tolist(),
            "nearest_training_pixel_mse": closest_mse.tolist(),
            "minimum_generated_pair_pixel_mse": among.min().item(),
            "median_nearest_generated_pixel_mse": among.min(1).values.median().item(),
            "interpretation": "Pixel distances and unique counts do not establish recognizability, novelty or full mode coverage."}


def run_pilot(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    folder = root / d.EPISODE
    if not output.is_relative_to((folder / "code").resolve()):
        raise ValueError("Development output must stay inside this episode's ignored code folder.")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite any earlier pilot: {output}")
    source = Path(d.__file__).resolve()
    if file_sha256(source) != SOURCE_SHA256:
        raise ValueError("The frozen baseline source changed; this is no longer the controlled comparison.")
    protected = [source, folder / "training.ipynb", folder / "code" / "verified_run.pt",
                 *sorted((folder / "video").glob("*.mp4")),
                 root / "rendering" / "adapters_diffusion.py", root / "audio" / "ambient_soundtrack.py"]
    before = {str(path): file_sha256(path) for path in protected}
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    clean, labels = d.load_mnist(root, "train")  # Never request the official test split.
    train_ids, val_ids = four_split_ids(labels)
    if not len(train_ids) or not len(val_ids) or torch.isin(train_ids, val_ids).any():
        raise ValueError("Four-only train/validation subsets must be nonempty and disjoint.")
    training, validation = clean[train_ids].clone(), clean[val_ids].clone()
    original_validation = torch.randperm(60000, generator=torch.Generator().manual_seed(42))[:6000]
    selection = labels[original_validation] == 4
    all_times, all_noise = d.fixed_noise(6000, 44)
    validation_t, validation_noise = all_times[selection].clone(), all_noise[selection].clone()
    noise = declared_noise()  # Declare every generation input before the first update.
    batches = batch_indices(len(training))
    del clean, labels, all_times, all_noise
    model = d._new_model()
    if sum(p.numel() for p in model.parameters()) != 54753:
        raise ValueError("The architecture must remain the frozen 54,753-parameter model.")
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    training_generator = torch.Generator().manual_seed(43)
    output.mkdir(parents=True, exist_ok=False)
    history, states, loss_ema = [], [], None
    started = time.perf_counter()
    print(f"FOUR-ONLY PILOT: {len(training)} training / {len(validation)} validation; 2400 x 100; no test set", flush=True)

    def record(step: int) -> None:
        metrics = evaluate_both(model, validation, validation_t, validation_noise)
        history.append({"step": step, "training_v_ema": loss_ema, **metrics})
        states.append({"step": step, "state": d.clone_state(model)})
        print(f"step {step:4d}/2400 | validation v {metrics['v_mse']:.6f} | epsilon {metrics['epsilon_mse']:.6f} | {time.perf_counter()-started:.1f}s", flush=True)

    record(0)
    for step, indices in enumerate(batches, 1):
        loss = d.train_batch(model, optimizer, training[indices], training_generator)
        loss_ema = loss if loss_ema is None else .95 * loss_ema + .05 * loss
        if step % 120 == 0:
            record(step)
    training_seconds = time.perf_counter() - started
    four_samples = generate(model, noise)
    save_grid(four_samples, output / "fours_all100.png", "FOUR-ONLY PILOT / final update 2400 / DDIM32")
    diversity = nearest_training(four_samples, training)
    neighbours = training[torch.tensor(diversity["nearest_training_indices"])]
    save_grid(neighbours, output / "nearest_training_fours_all100.png", "NEAREST REAL TRAINING FOUR / pixel-distance diagnostic, not generated output")
    baseline = d.load_run(folder / "code" / "verified_run.pt")
    model.load_state_dict(baseline["checkpoints"][-1]["state"], strict=True)
    baseline_metrics = evaluate_both(model, validation, validation_t, validation_noise)
    baseline_samples = generate(model, noise)
    save_grid(baseline_samples, output / "baseline_all100.png", "ORIGINAL ALL-DIGIT MODEL / identical 100 noise starts / DDIM32")
    del baseline
    gc.collect()
    after = {str(path): file_sha256(path) for path in protected}
    if after != before:
        raise RuntimeError("A protected baseline asset changed; pilot cannot be accepted.")
    report = {"experiment": "four_only_controlled_pilot_v1", "digit": 4, "updates": UPDATES,
              "batch_size": BATCH_SIZE, "images_seen": UPDATES * BATCH_SIZE,
              "training_count": len(training), "validation_count": len(validation),
              "training_presentations_per_image": UPDATES * BATCH_SIZE / len(training),
              "parameter_count": 54753, "training_seconds": training_seconds,
              "source_sha256": SOURCE_SHA256, "pilot_sha256": file_sha256(Path(__file__)),
              "source_fingerprint": d.source_fingerprint(root), "generation_seed": GENERATION_SEED,
              "generation_count": GENERATION_COUNT, "ddim_steps": 32,
              "official_test_loaded": False, "all_digit_baseline_on_four_validation": baseline_metrics,
              "history": history, "diversity_diagnostics": diversity,
              "protected_assets_unchanged": before,
              "quality_gate": "PENDING visual recognizability, style variety and copying review; loss/uniqueness is not acceptance."}
    with (output / "pilot.pt").open("xb") as stream:
        torch.save({"report": report, "checkpoints": states, "training_ids": train_ids,
                    "validation_ids": val_ids, "generation_noise": noise,
                    "four_samples": four_samples, "baseline_samples": baseline_samples}, stream)
    with (output / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print("PILOT COMPLETE: " + str(output), flush=True)
    print(json.dumps({key: report[key] for key in ("training_count", "validation_count", "training_seconds",
                                                 "all_digit_baseline_on_four_validation", "quality_gate")}, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=d.ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / d.EPISODE / "code" / "fours_pilot_v1"
    run_pilot(args.root, output)


if __name__ == "__main__":
    main()
