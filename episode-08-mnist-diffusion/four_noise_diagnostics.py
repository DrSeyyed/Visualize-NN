"""EMPIRICAL TRAINING-SET LOOKUP / NOT NEURAL / NOT NOVEL.

Finite empirical-prior conditional mean diagnostic, not a promoted generator,
template correction, population oracle, or evidence of generalization. Endpoint
copies are expected. Neural weights, data, samplers and frozen assets never change.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

import diffusion as d
import pilot_fours as p
import four_quality_audit as q
import four_long as l

LABEL = "EMPIRICAL TRAINING-SET LOOKUP / NOT NEURAL / NOT NOVEL"
OUTPUT = d.ROOT / d.EPISODE / "code/fours_noise_diagnostics_v1"
LEVEL_INDICES = (0, 5, 10, 15, 20, 25, 31)


def posterior_statistics(x_t: torch.Tensor, prototypes: torch.Tensor,
                         alpha: torch.Tensor) -> dict[str, torch.Tensor]:
    """Uniform finite-prior posterior in float64; supports scalar test problems.

    Inputs are matrices BxD/KxD and alpha is B. The omitted ||x_t||² term is
    constant across prototypes. Effective count means exp(Shannon entropy).
    """
    if (x_t.device.type != "cpu" or prototypes.device.type != "cpu" or alpha.device.type != "cpu"
            or x_t.ndim != 2 or prototypes.ndim != 2 or x_t.shape[1] != prototypes.shape[1]
            or not len(x_t) or not len(prototypes) or tuple(alpha.shape) != (len(x_t),)
            or not all(bool(torch.isfinite(value).all()) for value in (x_t, prototypes, alpha))
            or not bool(((alpha > 0) & (alpha < 1)).all())):
        raise ValueError("Expected finite CPU BxD/KxD matrices and B alpha values in(0,1).")
    x, atoms, a = x_t.double(), prototypes.double(), alpha.double()[:, None]
    sigma2 = 1 - a
    logits = a.sqrt() / sigma2 * (x @ atoms.T) - a / (2 * sigma2) * atoms.square().sum(1)[None, :]
    if not bool(torch.isfinite(logits).all()):
        raise ArithmeticError("Nonfinite empirical posterior log weights.")
    log_weights = torch.log_softmax(logits, dim=1)
    weights = log_weights.exp()
    entropy = (-(weights * log_weights).sum(1)).clamp_min(0)
    return {"mean": weights @ atoms, "weights": weights, "entropy": entropy,
            "effective_count": entropy.exp(), "inverse_concentration": weights.square().sum(1).reciprocal(),
            "dominant_prototype": weights.argmax(1)}


class EmpiricalReference(nn.Module):
    """Stores the actual normalized training images; zero learned parameters."""

    def __init__(self, normalized_training: torch.Tensor) -> None:
        super().__init__()
        images = d._images(normalized_training)
        if not bool(((images >= -1) & (images <= 1)).all()):
            raise ValueError("Empirical training atoms must be normalized to[-1,1].")
        self.register_buffer("training_images_flat", images.detach().clone().flatten(1).double())

    def forward_features(self, x_t: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:
        x_t = d._images(x_t)
        alpha = d.SCHEDULE.extract(t, len(x_t))
        posterior = posterior_statistics(x_t.flatten(1), self.training_images_flat, alpha.flatten())
        mean = posterior["mean"].reshape_as(x_t)
        # Stable rotation from posterior E[x0|xt] to v; no epsilon inversion.
        v_pred = ((alpha.double().sqrt() * x_t.double() - mean) / (1 - alpha.double()).sqrt()).float()
        noise_pred = (1 - alpha).sqrt() * x_t + alpha.sqrt() * v_pred
        return {"v_pred": v_pred, "noise_pred": noise_pred, "posterior_mean": mean,
                "posterior_entropy": posterior["entropy"], "effective_count": posterior["effective_count"],
                "dominant_prototype": posterior["dominant_prototype"]}

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x_t, t)["noise_pred"]


def sample_trace(model: nn.Module, noise: torch.Tensor) -> dict[str, torch.Tensor]:
    """Exactly frozen DDIM32, in the original pilot's batches of10."""
    parts = [d.ddim_sample(model, noise[start:start + 10], steps=32) for start in range(0, len(noise), 10)]
    return {"samples": torch.cat([part["samples"] for part in parts]),
            "trajectory": torch.cat([part["trajectory"] for part in parts], dim=1),
            "timesteps": parts[0]["timesteps"].clone()}


def analyze_trace(model: nn.Module, trace: dict, reference: EmpiricalReference) -> dict:
    """Compare each neural x0 estimate to the finite-prior mean AT THE SAME xt.

    Different models' trajectories are not paired clean targets. These errors
    describe approximation of this empirical distribution, not population error.
    """
    was_training = model.training
    model.eval()
    rows, clean_levels, mean_levels = [], [], []
    try:
        with torch.inference_mode():
            for index in LEVEL_INDICES:
                x = trace["trajectory"][index]
                current = int(trace["timesteps"][index])
                clean_parts, means, entropy, effective, dominant, v_errors = [], [], [], [], [], []
                for start in range(0, len(x), 10):
                    noisy = x[start:start + 10]
                    times = torch.full((len(noisy),), current, dtype=torch.long)
                    features = model.forward_features(noisy, times)
                    empirical = features if model is reference else reference.forward_features(noisy, times)
                    clean = d.predict_x0_from_v(noisy, times, features["v_pred"], clip=False)
                    clean_parts.append(clean)
                    means.append(empirical["posterior_mean"].float())
                    entropy.append(empirical["posterior_entropy"])
                    effective.append(empirical["effective_count"])
                    dominant.append(empirical["dominant_prototype"])
                    v_errors.append((features["v_pred"].double() - empirical["v_pred"].double()).square().flatten(1).mean(1))
                clean, empirical_mean = torch.cat(clean_parts), torch.cat(means)
                clipped = clean.clamp(-1, 1)
                unclip_mse = (clean.double() - empirical_mean.double()).square().flatten(1).mean(1)
                clip_mse = (clipped.double() - empirical_mean.double()).square().flatten(1).mean(1)
                rows.append({"trajectory_index": index, "t": current,
                             "x0_unclipped_empirical_mean_mse": unclip_mse.tolist(),
                             "x0_clipped_empirical_mean_mse": clip_mse.tolist(),
                             "mean_x0_unclipped_mse": unclip_mse.mean().item(),
                             "mean_x0_clipped_mse": clip_mse.mean().item(),
                             "v_empirical_mean_mse": torch.cat(v_errors).tolist(),
                             "posterior_entropy": torch.cat(entropy).tolist(),
                             "effective_count": torch.cat(effective).tolist(),
                             "dominant_training_subset_indices": torch.cat(dominant).tolist()})
                clean_levels.append(clipped)
                mean_levels.append(empirical_mean)
    finally:
        model.train(was_training)
    return {"levels": rows, "clipped_x0_predictions": torch.stack(clean_levels),
            "empirical_means_at_same_xt": torch.stack(mean_levels)}


def run(output: Path = OUTPUT) -> dict:
    output = output.resolve()
    if output != OUTPUT.resolve():
        raise ValueError("Only code/fours_noise_diagnostics_v1 is authorized.")
    if output.exists():
        raise FileExistsError("Refusing existing diagnostic output: " + str(output))
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    folder = d.ROOT / d.EPISODE
    freeze = json.loads((folder / "code/fours_long_v1/freeze.json").read_text(encoding="utf-8"))
    protected = dict(freeze["protected_assets_unchanged"])
    l.verify_hashes(protected)
    watched = [*folder.glob("*.py"), folder / "code/fours_long_v1/pilot.pt",
               folder / "code/fours_long_v1/freeze.json", folder / "code/fours_long_v1/metrics.json",
               folder / "code/fours_residual_v1/pilot.pt"]
    protected.update({str(path): p.file_sha256(path) for path in watched})
    noise = p.declared_noise()  # The ONLY Gaussian-start bank used by this diagnostic.
    clean, labels = d.load_mnist(d.ROOT, "train")
    training_ids, _ = p.four_split_ids(labels)
    training = clean[training_ids].clone()
    del clean, labels
    reference = EmpiricalReference(2 * training - 1).eval().requires_grad_(False)
    models = {"empirical_lookup": reference, "B_raw2400": q.load_generator("residual", "raw"),
              "long_raw12000": l.load_generator("raw")}
    before = {name: d._state_sha256(model.state_dict()) for name, model in models.items()}
    rng = torch.get_rng_state().clone()
    output.mkdir(parents=True, exist_ok=False)
    declaration = {"label": LABEL, "training_images_stored_by_design": True,
                   "learned_reference_parameters": 0, "empirical_atom_count": 5277,
                   "prior": "uniform finite set of5277 actual training fours",
                   "not_a_population_oracle": True, "generalization_claim": False,
                   "expected_training_copies": True, "not_a_candidate_for_promotion_or_film": True,
                   "generation_seed": 730041, "generation_count": 100, "ddim_steps": 32,
                   "generation_noise_sha256": d._tensor_sha256(noise),
                   "training_ids_sha256": d._tensor_sha256(training_ids),
                   "training_normalized_sha256": d._tensor_sha256(2 * training - 1),
                   "level_indices": list(LEVEL_INDICES), "error_units": "normalized[-1,1] x0 MSE",
                   "official_test_loaded": False, "audit_banks_drawn": False,
                   "real_training_updates": 0, "protected_inputs_sha256": protected,
                   "source_sha256": p.file_sha256(Path(__file__)), "model_state_sha256": before}
    with (output / "declaration.json").open("x", encoding="utf-8") as stream:
        json.dump(declaration, stream, indent=2, allow_nan=False)
    started, traces, analyses, diagnostics = time.perf_counter(), {}, {}, {}
    for name, model in models.items():
        print("DIAGNOSTIC: " + name + " / " + (LABEL if model is reference else "FROZEN NEURAL WEIGHTS"), flush=True)
        trace = sample_trace(model, noise)
        if not torch.equal(trace["trajectory"][0], noise):
            raise AssertionError("Sampler altered the passed initial Gaussian state.")
        traces[name] = trace
        title = LABEL if model is reference else name + " / FROZEN NEURAL MODEL / DIAGNOSTIC"
        p.save_grid(trace["samples"], output / (name + "_all100.png"), title)
        analyses[name] = analyze_trace(model, trace, reference)
        for level, x0 in zip(analyses[name]["levels"], analyses[name]["clipped_x0_predictions"]):
            p.save_grid((x0 + 1) / 2, output / f"{name}_x0_t{level['t']:03d}_all100.png", title + f" / predicted x0 t={level['t']}")
        diagnostics[name] = p.nearest_training(trace["samples"], training)
        diagnostics[name]["nearest_original_training_ids"] = training_ids[torch.tensor(diagnostics[name]["nearest_training_indices"])].tolist()
        if model is not reference:
            source = "fours_residual_v1" if name == "B_raw2400" else "fours_long_v1"
            recorded = torch.load(folder / "code" / source / "pilot.pt", map_location="cpu", weights_only=True)
            if not torch.equal(recorded["generation_noise"], noise) or not torch.equal(recorded["raw_samples"], trace["samples"]):
                raise AssertionError("Neural endpoint differs from the actual frozen development output.")
    l.verify_hashes(protected)
    if not torch.equal(rng, torch.get_rng_state()) or any(d._state_sha256(model.state_dict()) != before[name] for name, model in models.items()):
        raise AssertionError("Diagnostic inference changed RNG or model state.")
    report = {**declaration, "seconds": time.perf_counter() - started,
              "nearest_training_diagnostics": diagnostics,
              "per_level_errors_and_posterior_statistics": {name: value["levels"] for name, value in analyses.items()},
              "neural_endpoints_match_frozen_caches_exactly": True,
              "all_protected_hashes_unchanged": True, "global_rng_and_model_state_unchanged": True,
              "interpretation": "Finite-training-prior posterior mean is a lookup reference, not a true-population target. Endpoint copies are expected. Inspect identical-index x0 grids to locate visible trajectory differences; error magnitudes alone do not diagnose recognizability."}
    with (output / "diagnostics.pt").open("xb") as stream:
        torch.save({"report": report, "training_ids": training_ids, "generation_noise": noise,
                    "reference_training_image_state": reference.state_dict(),
                    "traces": traces, "analyses": analyses}, stream)
    with (output / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print("DIAGNOSTIC COMPLETE: " + str(output), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()


if __name__ == "__main__":
    main()
