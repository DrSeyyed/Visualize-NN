"""Single final-12000 quality audit, after choosing raw/EMA on development data.

The previously unused seed 730043 is drawn only after the selection is written.
All 200 outputs and paired frozen-B outputs are retained, without filtering.
Connectivity and pixel distances are diagnostics, not semantic quality scores.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import diffusion as d
import pilot_fours as p
import four_quality_audit as q
import four_long as extended

AUDIT_SEED = 730043
AUDIT_COUNT = 200
OUTPUT = d.ROOT / d.EPISODE / "code/fours_long_v1/unseen200"


def fragmentation(samples: torch.Tensor, thresholds=(.25, .5, .75)) -> dict:
    """Count images with multiple >=5-pixel eight-connected foreground parts."""
    if samples.ndim != 4 or tuple(samples.shape[1:]) != (1, 28, 28):
        raise ValueError("Expected NCHW 28x28 grayscale images.")
    if not bool(torch.isfinite(samples).all()) or not bool(((samples >= 0) & (samples <= 1)).all()):
        raise ValueError("Pixels must be finite and in [0,1].")
    result = {}
    for threshold in thresholds:
        if not 0 < threshold < 1:
            raise ValueError("Foreground thresholds must be in (0,1).")
        flags, counts = [], []
        for index, image in enumerate(samples[:, 0]):
            mask = (image >= threshold).tolist()
            sizes = []
            for row in range(28):
                for column in range(28):
                    if not mask[row][column]:
                        continue
                    mask[row][column] = False
                    stack, size = [(row, column)], 0
                    while stack:
                        y, x = stack.pop()
                        size += 1
                        for yy in range(max(0, y - 1), min(28, y + 2)):
                            for xx in range(max(0, x - 1), min(28, x + 2)):
                                if mask[yy][xx]:
                                    mask[yy][xx] = False
                                    stack.append((yy, xx))
                    if size >= 5:
                        sizes.append(size)
            counts.append(len(sizes))
            if len(sizes) > 1:
                flags.append(index + 1)
        result[str(threshold)] = {"flagged_count": len(flags), "one_based_indices": flags,
                                  "large_components_per_image": counts, "image_count": len(samples)}
    return result


def run(state_kind: str, reason: str, output: Path = OUTPUT) -> dict:
    """Freeze a decision before sampling; refuse overwriting any earlier audit."""
    if state_kind not in ("raw", "ema") or not reason.strip():
        raise ValueError("Choose raw/ema and explain its development-only selection.")
    output = output.resolve()
    if output != OUTPUT.resolve():
        raise ValueError("Only the declared long-run unseen200 output is permitted.")
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = extended.load_generator(state_kind)
    baseline = q.load_generator("residual", "raw")
    folder = d.ROOT / d.EPISODE
    watched = [Path(__file__), Path(extended.__file__), Path(q.__file__), Path(p.__file__),
               Path(d.__file__), folder / "four_residual.py", folder / "four_optimized.py",
               folder / "code/fours_long_v1/pilot.pt", folder / "code/fours_residual_v1/pilot.pt",
               folder / "code/fours_residual_v1/checkpoint_2400.pt"]
    protected = {str(path): p.file_sha256(path) for path in watched}
    decision = {"candidate": "four_only_long_v1", "state_kind": state_kind,
                "final_global_update": 12000, "reason_selected_before_audit": reason,
                "selected_state_sha256": d._state_sha256(model.state_dict()),
                "baseline_state_sha256": d._state_sha256(baseline.state_dict()),
                "audit_seed": AUDIT_SEED, "audit_count": AUDIT_COUNT, "ddim_steps": 32,
                "baseline": "residual B raw final2400 on identical noise",
                "training_or_retuning_permitted": False, "official_test_loaded": False,
                "protected_inputs_sha256": protected}
    output.mkdir(parents=True, exist_ok=False)
    with (output / "selection_before_audit.json").open("x", encoding="utf-8") as stream:
        json.dump(decision, stream, indent=2, allow_nan=False)
    # Do not move this draw above the exclusive, persisted selection.
    noise = q.audit_noise(AUDIT_SEED)
    rng = torch.get_rng_state().clone()
    model_before, baseline_before = d.clone_state(model), d.clone_state(baseline)
    selected_samples = p.generate(model, noise)
    baseline_samples = p.generate(baseline, noise)
    if not torch.equal(rng, torch.get_rng_state()):
        raise AssertionError("Inference altered the global RNG.")
    for network, before in ((model, model_before), (baseline, baseline_before)):
        if any(not torch.equal(value, network.state_dict()[name]) for name, value in before.items()):
            raise AssertionError("Inference changed frozen weights.")
    clean, labels = d.load_mnist(d.ROOT, "train")
    training_ids, validation_ids = p.four_split_ids(labels)
    training, validation = clean[training_ids], clean[validation_ids]
    for start in (0, 100):
        page = start // 100 + 1
        q.save_page(selected_samples[start:start + 100], output / f"selected_page{page}.png",
                    f"LONG RUN / {state_kind.upper()} / final12000 / DDIM32", start + 1, AUDIT_SEED)
        q.save_page(baseline_samples[start:start + 100], output / f"baseline_page{page}.png",
                    "FROZEN RESIDUAL B / RAW final2400 / paired noise / DDIM32", start + 1, AUDIT_SEED)
    report = {**decision, "selected_diversity": p.nearest_training(selected_samples, training),
              "baseline_diversity": p.nearest_training(baseline_samples, training),
              "fragmentation": {"selected": fragmentation(selected_samples),
                                "baseline": fragmentation(baseline_samples),
                                "real_validation_fours": fragmentation(validation)},
              "visual_review": "PENDING independent manual review of all200, no cherry-picking",
              "warning": "Connectivity, uniqueness and classifiers cannot certify recognizable digits or novelty."}
    if any(p.file_sha256(Path(path)) != expected for path, expected in protected.items()):
        raise RuntimeError("A protected audit input changed.")
    with (output / "audit.pt").open("xb") as stream:
        torch.save({"report": report, "generation_noise": noise, "selected_samples": selected_samples,
                    "baseline_samples": baseline_samples}, stream)
    with (output / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print("LONG FINAL12000 / ALL200 AUDIT COMPLETE: " + str(output), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", choices=("raw", "ema"), required=True)
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    run(args.state, args.reason)


if __name__ == "__main__":
    main()
