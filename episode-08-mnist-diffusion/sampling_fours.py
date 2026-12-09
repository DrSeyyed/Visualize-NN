"""Frozen-weight DDPM sampling diagnostic; no optimizer or sample selection.

Posterior equations: openai/improved-diffusion GaussianDiffusion,
q_posterior_mean_variance and p_sample. The failed DDIM audit is preserved.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

import diffusion as d
import pilot_fours as p
import four_quality_audit as q


def posterior_coefficients() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Consistent posterior for the frozen, stored cumulative-alpha marginals."""
    bar = d.SCHEDULE.alpha_bar.double()
    previous = torch.cat((torch.ones(1, dtype=torch.float64), bar[:-1]))
    alpha = bar / previous
    beta = 1 - alpha
    clean = beta * previous.sqrt() / (1 - bar)
    noisy = (1 - previous) * alpha.sqrt() / (1 - bar)
    variance = beta * (1 - previous) / (1 - bar)
    return clean.float(), noisy.float(), variance.float()


def ancestral_sample(model: torch.nn.Module, initial_noise: torch.Tensor,
                     generator: torch.Generator) -> dict:
    initial_noise = d._images(initial_noise)
    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise ValueError("Pass an explicit CPU reverse-noise generator.")
    clean_coefficient, noisy_coefficient, variance = posterior_coefficients()
    mode = model.training
    model.eval()
    value = initial_noise.clone()
    try:
        with torch.inference_mode():
            for current in range(199, -1, -1):
                times = torch.full((len(value),), current, dtype=torch.long)
                velocity = model.forward_features(value, times)["v_pred"]
                clean = d.predict_x0_from_v(value, times, velocity)
                value = clean_coefficient[current] * clean + noisy_coefficient[current] * value
                if current:
                    noise = torch.randn(value.shape, generator=generator)
                    value = value + variance[current].sqrt() * noise
                if not bool(torch.isfinite(value).all()):
                    raise ArithmeticError("Nonfinite ancestral trajectory.")
    finally:
        model.train(mode)
    return {"samples": ((value + 1) / 2).clamp(0, 1), "initial_noise": initial_noise.clone(),
            "timesteps": torch.arange(199, -2, -1)}


def generate(model: torch.nn.Module, noise: torch.Tensor, reverse_seed: int = 93401) -> torch.Tensor:
    generator = torch.Generator().manual_seed(reverse_seed)
    return torch.cat([ancestral_sample(model, noise[start:start + 10], generator)["samples"]
                      for start in range(0, len(noise), 10)])


def main() -> None:
    folder = d.ROOT / d.EPISODE
    output = folder / "code/fours_residual_v1/ancestral_100"
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = q.load_generator("residual", "raw")
    cache = folder / "code/fours_residual_v1/pilot.pt"
    recorded = torch.load(cache, map_location="cpu", weights_only=True)
    watched = {str(cache): p.file_sha256(cache), str(folder / "four_residual.py"): p.file_sha256(folder / "four_residual.py")}
    noise = p.declared_noise()
    samples = generate(model, noise)
    if any(p.file_sha256(Path(path)) != expected for path, expected in watched.items()):
        raise RuntimeError("Frozen weights or source changed.")
    output.mkdir(exist_ok=False)
    p.save_grid(samples, output / "ddpm_all100.png", "FROZEN RESIDUAL RAW / DDPM200 / reverse seed93401 / no filtering")
    report = {"experiment": "frozen_residual_ddpm200_diagnostic", "model_state_kind": "raw",
              "neural_parameter_updates": 0, "initial_noise_seed": 730041, "reverse_noise_seed": 93401,
              "generation_count": 100, "generation_batch_size": 10, "sampling_evaluations": 200,
              "posterior": "fixed-small; coefficients from frozen cumulative-alpha marginals",
              "source_sha256": p.file_sha256(Path(__file__)), "frozen_inputs_unchanged": watched,
              "old_DDIM32_unseen200_audit_unchanged": True,
              "quality_gate": "PENDING all100 development review; no seed rejection or resampling."}
    with (output / "samples.pt").open("xb") as stream:
        torch.save({"report": report, "generation_noise": noise, "samples": samples,
                    "ddim32_samples": recorded["raw_samples"]}, stream)
    with (output / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print("FROZEN DDPM DIAGNOSTIC: " + str(output), flush=True)


if __name__ == "__main__":
    main()
