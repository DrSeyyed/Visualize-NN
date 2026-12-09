"""One frozen-candidate audit on 200 previously unused Gaussian starts.

Select a candidate using development seed730041 BEFORE this program runs.
This program never trains, filters generated samples or loads official test data.
It preserves the first pilot as a paired-noise reference and writes no movies.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

import diffusion as d
import pilot_fours as p

AUDIT_SEED, AUDIT_COUNT = 730042, 200
CANDIDATES = {"optimized": ("four_optimized", "fours_optimized_v1"),
              "residual": ("four_residual", "fours_residual_v1"),
              "wide": ("four_wide", "fours_wide_v1")}


def load_generator(candidate: str = "residual", state_kind: str = "raw") -> torch.nn.Module:
    """Load frozen final weights for live sampling, without any training/writes."""
    if candidate not in CANDIDATES or state_kind not in ("raw", "ema"):
        raise ValueError("Choose a declared candidate and raw/ema state.")
    module_name, run_name = CANDIDATES[candidate]
    module = importlib.import_module(module_name)
    path = d.ROOT / d.EPISODE / "code" / run_name / "pilot.pt"
    recorded = torch.load(path, map_location="cpu", weights_only=True)
    report = recorded["report"]
    expected = report.get("sources_sha256", {}).get("candidate", report.get("source_sha256"))
    if p.file_sha256(Path(module.__file__)) != expected:
        raise ValueError("Generator source changed after training.")
    if candidate != "optimized" and module.fingerprints()["source_fingerprint"] != report["source_fingerprint"]:
        raise ValueError("Generator config/dependencies changed after training.")
    if candidate == "optimized" and p.file_sha256(Path(d.__file__)) != report["baseline_source_sha256"]:
        raise ValueError("Original model source changed after training.")
    final = recorded[state_kind + "_checkpoints"][-1]
    if final["step"] != 2400:
        raise ValueError("Generator must use final update 2400.")
    model = (module._new_model() if candidate != "optimized" else d._new_model()).eval().requires_grad_(False)
    model.load_state_dict(final["state"], strict=True)
    return model


def audit_noise(seed: int = AUDIT_SEED) -> torch.Tensor:
    if type(seed) is not int or seed not in (730042, 730043):
        raise ValueError("Use a declared audit seed, not seed search.")
    return torch.randn((AUDIT_COUNT, 1, 28, 28), generator=torch.Generator().manual_seed(seed))


def save_page(samples: torch.Tensor, path: Path, title: str, first_index: int,
              audit_seed: int = AUDIT_SEED) -> None:
    if path.exists():
        raise FileExistsError(path)
    if samples.shape != (100, 1, 28, 28):
        raise ValueError("Each audit page must contain exactly 100 samples.")
    image = Image.new("RGB", (1120, 1424), "#111827")
    draw = ImageDraw.Draw(image)
    draw.text((10, 10), title, fill="white")
    draw.text((10, 26), f"Unseen audit seed {audit_seed}; original order; no rejected or replaced samples", fill="white")
    for offset, value in enumerate(samples):
        x, y = offset % 10 * 112, offset // 10 * 138 + 44
        draw.text((x + 4, y + 1), str(first_index + offset), fill="white")
        pixels = (value[0] * 255).round().clamp(0, 255).to(torch.uint8).numpy()
        image.paste(Image.fromarray(pixels).resize((112, 112), Image.Resampling.NEAREST), (x, y + 20))
    image.save(path)
    image.close()


def run(candidate: str, state_kind: str, output: Path, reason: str,
        audit_seed: int = AUDIT_SEED) -> dict:
    if candidate not in CANDIDATES or state_kind not in ("raw", "ema"):
        raise ValueError("Choose a declared candidate and raw/ema state.")
    if candidate == "wide" and audit_seed != 730043:
        raise ValueError("The wide round must use its newly reserved audit seed730043.")
    folder = d.ROOT / d.EPISODE
    output = output.resolve()
    if not output.is_relative_to((folder / "code").resolve()):
        raise ValueError("Audit output must stay in the ignored episode code folder.")
    if output.exists():
        raise FileExistsError("Audit refuses all existing outputs: " + str(output))
    module_name, run_name = CANDIDATES[candidate]
    module = importlib.import_module(module_name)
    cache = folder / "code" / run_name / "pilot.pt"
    recorded = torch.load(cache, map_location="cpu", weights_only=True)
    report = recorded["report"]
    expected_source = report.get("sources_sha256", {}).get("candidate", report.get("source_sha256"))
    if p.file_sha256(Path(module.__file__)) != expected_source:
        raise ValueError("Candidate source changed after training.")
    if candidate != "optimized" and module.fingerprints()["source_fingerprint"] != report["source_fingerprint"]:
        raise ValueError("Residual dependencies/config changed after freeze.")
    baseline_path = folder / "code/fours_pilot_v1/pilot.pt"
    baseline = torch.load(baseline_path, map_location="cpu", weights_only=True)
    watched = [cache, baseline_path, Path(module.__file__), Path(d.__file__), Path(p.__file__)]
    protected = {str(path): p.file_sha256(path) for path in watched}
    output.mkdir(parents=True, exist_ok=False)
    decision = {"candidate": candidate, "state_kind": state_kind, "reason_selected_before_audit": reason,
                "candidate_cache_sha256": protected[str(cache)], "candidate_source_sha256": expected_source,
                "audit_seed": audit_seed, "audit_count": AUDIT_COUNT, "ddim_steps": 32,
                "training_or_retuning_permitted": False, "official_test_loaded": False}
    with (output / "selection_before_audit.json").open("x", encoding="utf-8") as stream:
        json.dump(decision, stream, indent=2)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    noise = audit_noise(audit_seed)
    factory = module._new_model if candidate != "optimized" else d._new_model
    model = factory().eval()
    final = recorded[state_kind + "_checkpoints"][-1]
    if final["step"] != 2400:
        raise ValueError("Audit must use the predetermined final update.")
    model.load_state_dict(final["state"], strict=True)
    rng = torch.get_rng_state().clone()
    selected_samples = p.generate(model, noise)
    reference = d._new_model().eval()
    reference.load_state_dict(baseline["checkpoints"][-1]["state"], strict=True)
    baseline_samples = p.generate(reference, noise)
    if not torch.equal(rng, torch.get_rng_state()):
        raise AssertionError("Inference changed global RNG state.")
    clean, _ = d.load_mnist(d.ROOT, "train")
    training = clean[baseline["training_ids"]]
    for start in (0, 100):
        page = start // 100 + 1
        save_page(selected_samples[start:start + 100], output / f"selected_page{page}.png",
                  f"SELECTED {candidate.upper()} / {state_kind.upper()} / final2400 / DDIM32", start + 1, audit_seed)
        save_page(baseline_samples[start:start + 100], output / f"baseline_page{page}.png",
                  "FIRST FOUR-ONLY PILOT / PAIRED UNSEEN NOISE / final2400 / DDIM32", start + 1, audit_seed)
    assessment = {**decision, "selected_state_sha256": d._state_sha256(final["state"]),
                  "parameter_count": sum(value.numel() for value in model.parameters()),
                  "selected_diversity": p.nearest_training(selected_samples, training),
                  "baseline_diversity": p.nearest_training(baseline_samples, training),
                  "protected_inputs_unchanged": protected, "visual_review": "PENDING all200 manual review",
                  "warning": "Classifier labels/uniqueness do not establish visual quality or absence of memorization."}
    if any(p.file_sha256(Path(path)) != expected for path, expected in protected.items()):
        raise RuntimeError("A frozen audit input changed.")
    with (output / "audit.pt").open("xb") as stream:
        torch.save({"report": assessment, "generation_noise": noise, "selected_samples": selected_samples,
                    "baseline_samples": baseline_samples}, stream)
    with (output / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(assessment, stream, indent=2, allow_nan=False)
    print("UNSEEN 200 AUDIT COMPLETE: " + str(output), flush=True)
    return assessment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=tuple(CANDIDATES), required=True)
    parser.add_argument("--state", choices=("raw", "ema"), default="raw")
    parser.add_argument("--reason", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-seed", type=int, choices=(730042, 730043), default=AUDIT_SEED)
    args = parser.parse_args()
    run(args.candidate, args.state, args.output, args.reason, args.audit_seed)


if __name__ == "__main__":
    main()
