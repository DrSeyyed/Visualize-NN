"""Single objective-only Min-SNR-5 ablation of frozen residual B (157585 params).

Reference: https://arxiv.org/html/2303.09556v2 section 4.2: velocity prediction
uses min(SNR, gamma)/(SNR+1). Gamma is fixed at 5, without batch normalization
of the weights. Gradient imbalance is a hypothesis, not an established cause.
Default CLI is read-only preflight; only explicit --train launches training.
Import performs no file access, writes, training, sampling, or random draws.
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

import diffusion as d
import pilot_fours as p
import four_optimized as o
import four_residual as r

FOLDER = d.ROOT / d.EPISODE
OUTPUT = FOLDER / "code/fours_minsnr_v1"
BASE = FOLDER / "code/fours_residual_v1"
LEGACY_FREEZE = FOLDER / "code/fours_long_v1/freeze.json"
LEGACY_FREEZE_SHA256 = "140a8a4e2092cb75d2b661362c7b47b0759e13d093b2f1dc3b32f1f1a13f4e11"
BASE_PILOT_SHA256 = "9d2e8666f9cfb81ab631d2d43bbbbcf61f4b13ccd5a9aecd40bd76313743ce20"
BASE_CONFIG_SHA256 = "04953dca9f0826a161de764e5fda79d9b78835e74d20dbb8f71305ae83307ef4"
BASE_FINGERPRINT = "d65243ed09d800ae8be1f1b72ed8cc2a9982b747fd5470834c0d2c4505f7b0e9"
BASE_INIT_SHA256 = "984bf931845629f7ab0b29b03ae72532c2dfba5a190ecc6809525280c3ff1c18"
PINNED_SOURCES = {
    "diffusion": "fbd572f103c52315c2df5b03520d194aeec1da24de90f68be5b20510810a0a1d",
    "pilot_fours": "713bfbc1d9c39ed7402610d6f28f87b0e296f4b7f59806228596fc8fcbdd8ac8",
    "four_optimized": "8e5c8b5eba4eea69c951d61d41a65da26d4b8113db8459266bdc091bcdb49e85",
    "four_residual": "088c433f17346d3093c210f0e1784fbae1ce33e542622c5c94a07643ad2ebe95",
}
PINNED_BASE_FILES = {
    "pilot.pt": BASE_PILOT_SHA256,
    "declared_inputs.pt": "4bdeb63daef5ca75497210d0759eeb9d6dc0853d65c344b7905fb49e63b9d2c1",
    "checkpoint_0000.pt": "639ec15813ac515364e09345fed2f4e73d20bd28aaeaaac1f7026fa9d0ffd1cb",
    "checkpoint_2400.pt": "91beb963c1267049fd415f85bdb284caa5f81985a644245e569076256da10ffd",
}
INPUT_SHA256 = {
    "generation_noise": "31f448b7c7063d1ee16a2f350f22a5f7ff7984f42d26621013222a6798143e01",
    "training_ids": "5308b01de6d61a5ddf0316605e94f4b9f4dd13da21761a027a07ab051d54c36b",
    "validation_ids": "4553fa4f8bff2aa7212eab98d8c252ce838875e72b3e021fba8861243c40c3ee",
    "validation_t": "7ecdccfa592873ae3d971a1b32abdf71674a0f0f3e8b4e0bc17ffb2cbcebdd6a",
    "validation_noise": "8ea00c43712fd9fb41d33930994e76f9c26cd1b702e22971b603772151db5741",
    "batch_indices": "fbb9c1b0d81604fb4514ec69642734dbab20633da2c02174d7d6b68fcb9bdd3f",
}
CONFIG = {**r.CONFIG, "experiment": "four_only_minsnr_v1",
          "loss": "per_image_minsnr5_weighted_v_mse", "min_snr_gamma": 5,
          "loss_weight": "min(alpha_bar,5*(1-alpha_bar))",
          "loss_reduction": "mean image pixels; multiply per-image weight; batch mean; no weight normalization"}
STEPS = tuple(range(0, 2401, 120))
QUALITY_GATE = "PENDING main review of all100 raw and EMA outputs; no promotion unless the whole100 improves; no seed/image filtering or cleanup."


def _new_model() -> r.ResidualUNet:
    return r._new_model()


def min_snr_weight(alpha_bar: torch.Tensor) -> torch.Tensor:
    """Stable velocity weight, including mathematical alpha_bar endpoints 0/1."""
    if (not isinstance(alpha_bar, torch.Tensor) or alpha_bar.device.type != "cpu"
            or not alpha_bar.is_floating_point() or alpha_bar.ndim != 1
            or not len(alpha_bar) or not bool(torch.isfinite(alpha_bar).all())
            or not bool(((alpha_bar >= 0) & (alpha_bar <= 1)).all())):
        raise ValueError("Expected a nonempty finite floating CPU vector in [0,1].")
    return torch.minimum(alpha_bar, 5 * (1 - alpha_bar))


def weighted_v_mse(prediction: torch.Tensor, target: torch.Tensor,
                   times: torch.Tensor) -> torch.Tensor:
    prediction, target = d._images(prediction), d._images(target)
    if prediction.shape != target.shape:
        raise ValueError("Velocity prediction and target shapes must match.")
    times = d._times(times, len(prediction))
    per_image = (prediction - target).square().flatten(1).mean(1)
    return (per_image * min_snr_weight(d.SCHEDULE.alpha_bar[times])).mean()


def train_batch(model: r.ResidualUNet, optimizer: torch.optim.Optimizer,
                clean: torch.Tensor, generator: torch.Generator) -> float:
    """Frozen train_batch corruption/order/target, changing only the loss scalar."""
    clean = d._images(clean)
    if not bool(((0 <= clean) & (clean <= 1)).all()):
        raise ValueError("Training clean pixels must be in [0,1].")
    t = torch.randint(0, 200, (len(clean),), generator=generator)
    noise = torch.randn(clean.shape, generator=generator)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    x0 = 2 * clean - 1
    alpha = d.SCHEDULE.extract(t, len(clean))
    target = alpha.sqrt() * noise - (1 - alpha).sqrt() * x0
    features = model.forward_features(d.q_sample(x0, t, noise), t)
    loss = weighted_v_mse(features["v_pred"], target, t)
    if not bool(torch.isfinite(loss)):
        raise ArithmeticError("Nonfinite weighted velocity MSE.")
    loss.backward()
    optimizer.step()
    return float(loss.item())


def evaluate(model: r.ResidualUNet, clean: torch.Tensor, times: torch.Tensor,
             noise: torch.Tensor) -> tuple[dict, dict]:
    """Frozen unweighted v/epsilon MSE plus separately labelled weighted v MSE."""
    clean, noise = d._images(clean), d._images(noise)
    d._times(times, len(clean))
    if clean.shape != noise.shape or not bool(((0 <= clean) & (clean <= 1)).all()):
        raise ValueError("Evaluation needs aligned clean [0,1], times, and noise.")
    unweighted = p.evaluate_both(model, clean, times, noise)
    was_training, total = model.training, 0.
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(clean), 256):
                c, t, eps = clean[start:start + 256], times[start:start + 256], noise[start:start + 256]
                alpha, x0 = d.SCHEDULE.extract(t, len(c)), 2 * c - 1
                target = alpha.sqrt() * eps - (1 - alpha).sqrt() * x0
                prediction = model.forward_features(d.q_sample(x0, t, eps), t)["v_pred"]
                per_image = (prediction - target).square().flatten(1).mean(1)
                total += (per_image * min_snr_weight(d.SCHEDULE.alpha_bar[t])).sum().item()
    finally:
        model.train(was_training)
    return unweighted, {"weighted_v_mse": total / len(clean)}


def evaluate_terminal(model: r.ResidualUNet, clean: torch.Tensor, noise: torch.Tensor) -> dict:
    """All validation images at fixed t199; unweighted terminal behavior check.

    Reuse the declared validation corruption. Report unclipped and clipped x0
    error in normalized [-1,1] units, since near-zero terminal weight may hurt.
    """
    clean, noise = d._images(clean), d._images(noise)
    if clean.shape != noise.shape or not bool(((0 <= clean) & (clean <= 1)).all()):
        raise ValueError("Terminal evaluation requires aligned clean [0,1] and noise.")
    was_training = model.training
    model.eval()
    totals = {"v_mse": 0., "normalized_x0_mse_unclipped": 0., "normalized_x0_mse_clipped": 0.}
    try:
        with torch.inference_mode():
            for start in range(0, len(clean), 256):
                c, eps = clean[start:start + 256], noise[start:start + 256]
                t, x0 = torch.full((len(c),), 199, dtype=torch.long), 2 * c - 1
                alpha = d.SCHEDULE.extract(t, len(c))
                noisy = d.q_sample(x0, t, eps)
                prediction = model.forward_features(noisy, t)["v_pred"]
                target = alpha.sqrt() * eps - (1 - alpha).sqrt() * x0
                recovered = d.predict_x0_from_v(noisy, t, prediction, clip=False)
                totals["v_mse"] += (prediction - target).square().sum().item()
                totals["normalized_x0_mse_unclipped"] += (recovered - x0).square().sum().item()
                totals["normalized_x0_mse_clipped"] += (recovered.clamp(-1, 1) - x0).square().sum().item()
    finally:
        model.train(was_training)
    return {name: value / clean.numel() for name, value in totals.items()}


def fingerprints() -> dict:
    sources = {"candidate": p.file_sha256(Path(__file__)),
               **{name: p.file_sha256(Path(module.__file__)) for name, module in
                  (("diffusion", d), ("pilot_fours", p), ("four_optimized", o), ("four_residual", r))}}
    return {"sources_sha256": sources,
            "config_sha256": hashlib.sha256(d._json_bytes(CONFIG)).hexdigest(),
            "source_fingerprint": hashlib.sha256(d._json_bytes({"sources": sources, "config": CONFIG})).hexdigest()}


def verify_hashes(hashes: dict[str, str]) -> None:
    for path, expected in hashes.items():
        if p.file_sha256(Path(path)) != expected:
            raise ValueError("Protected input changed: " + path)


def verify_dependencies() -> dict:
    actual = fingerprints()
    if any(actual["sources_sha256"][name] != value for name, value in PINNED_SOURCES.items()):
        raise ValueError("Pinned frozen source changed.")
    if (hashlib.sha256(d._json_bytes(r.CONFIG)).hexdigest() != BASE_CONFIG_SHA256
            or r.fingerprints()["source_fingerprint"] != BASE_FINGERPRINT):
        raise ValueError("Frozen B source/config changed.")
    verify_hashes({str(BASE / name): value for name, value in PINNED_BASE_FILES.items()})
    verify_hashes({str(LEGACY_FREEZE): LEGACY_FREEZE_SHA256})
    return actual


def verify_inputs(inputs: dict) -> None:
    if inputs.keys() != INPUT_SHA256.keys():
        raise ValueError("Declared input keys changed.")
    for name, expected in INPUT_SHA256.items():
        if d._tensor_sha256(inputs[name]) != expected:
            raise ValueError("Input differs from frozen B: " + name)


def prepare() -> dict:
    """Read-only provenance/data check, no optimizer construction or sampling."""
    sources = verify_dependencies()
    base = torch.load(BASE / "pilot.pt", map_location="cpu", weights_only=True)
    report = base["report"]
    expected_sources = {"candidate": PINNED_SOURCES["four_residual"],
                        **{name: PINNED_SOURCES[name] for name in ("diffusion", "pilot_fours", "four_optimized")}}
    if (report["config"] != r.CONFIG or report["config_sha256"] != BASE_CONFIG_SHA256
            or report["source_fingerprint"] != BASE_FINGERPRINT
            or report["sources_sha256"] != expected_sources or report["parameter_count"] != 157585):
        raise ValueError("Frozen B pilot provenance changed.")
    # B's 13 original protected inputs plus its immutable pilot = 14.
    protected = dict(report["protected_assets_unchanged"])
    if protected != report["untouched_input_hashes"] or len(protected) != 13:
        raise ValueError("Original B protected input declaration changed.")
    protected[str(BASE / "pilot.pt")] = BASE_PILOT_SHA256
    legacy = json.loads(LEGACY_FREEZE.read_text(encoding="utf-8"))["protected_assets_unchanged"]
    if any(path in protected and protected[path] != value for path, value in legacy.items()):
        raise ValueError("Conflicting inherited protection hashes.")
    protected.update(legacy)
    verify_hashes(protected)
    # Includes the old inherited bank, long sources/tests, old audits and DDPM
    # diagnostics. Hash existing frozen artifacts; never open official-test data.
    watched = [LEGACY_FREEZE, FOLDER / "four_long.py", FOLDER / "test_four_long.py",
               FOLDER / "four_quality_audit.py", FOLDER / "test_four_quality_audit.py",
               FOLDER / "sampling_fours.py", FOLDER / "test_sampling_fours.py"]
    for name in ("fours_pilot_v1", "fours_optimized_v1", "fours_residual_v1", "fours_wide_v1", "fours_long_v1"):
        watched.extend(path for path in (FOLDER / "code" / name).rglob("*") if path.is_file())
    for path in watched:
        key, value = str(path), p.file_sha256(path)
        if key in protected and value != protected[key]:
            raise ValueError("Protected artifact changed: " + key)
        protected[key] = value
    clean, labels = d.load_mnist(d.ROOT, "train")
    train_ids, val_ids = p.four_split_ids(labels)
    if (len(train_ids), len(val_ids)) != (5277, 565):
        raise ValueError("Four split counts changed.")
    order = torch.randperm(60000, generator=torch.Generator().manual_seed(42))[:6000]
    selected = labels[order] == 4
    times, corruption = d.fixed_noise(6000, 44)
    inputs = {"training_ids": train_ids, "validation_ids": val_ids,
              "validation_t": times[selected].clone(), "validation_noise": corruption[selected].clone(),
              "generation_noise": p.declared_noise(), "batch_indices": p.batch_indices(5277)}
    verify_inputs(inputs)
    original = torch.load(BASE / "declared_inputs.pt", map_location="cpu", weights_only=True)
    for name, value in inputs.items():
        d._same(value, original[name], name)
    for name in ("training_ids", "validation_ids", "generation_noise"):
        d._same(inputs[name], base[name], name)
    model = _new_model()
    initial = d.clone_state(model)
    if sum(value.numel() for value in model.parameters()) != 157585 or d._state_sha256(initial) != BASE_INIT_SHA256:
        raise ValueError("Frozen B initialization/parameter count changed.")
    for kind in ("raw", "ema"):
        zero = base[kind + "_checkpoints"][0]
        if zero["step"] != 0 or d._state_sha256(zero["state"]) != BASE_INIT_SHA256:
            raise ValueError("B step-zero initialization changed.")
    return {"sources": sources, "inputs": inputs, "protected": protected,
            "base_protected_count": 14, "inherited_protected_count": len(legacy),
            "model": model, "training": clean[train_ids].clone(), "validation": clean[val_ids].clone(),
            "base_initial_metrics": report["history"][0]["raw"]}


def _output_scope(output: Path, must_be_new: bool = False) -> Path:
    resolved = Path(output).resolve()
    if resolved != OUTPUT.resolve():
        raise ValueError("Only code/fours_minsnr_v1 is authorized.")
    if must_be_new and resolved.exists():
        raise FileExistsError("Single-run ablation refuses existing output: " + str(resolved))
    return resolved


def preflight() -> dict:
    """Read-only default: exact frozen controls and initial validation, zero updates."""
    _output_scope(OUTPUT)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    ready = prepare()
    inputs = ready["inputs"]
    raw, weighted = evaluate(ready["model"], ready["validation"], inputs["validation_t"], inputs["validation_noise"])
    terminal = evaluate_terminal(ready["model"], ready["validation"], inputs["validation_noise"])
    if raw != ready["base_initial_metrics"]:
        raise ValueError("Initial unweighted validation differs from frozen B.")
    return {"status": "READY; awaiting explicit main training launch", "real_updates_performed": 0,
            "parameter_count": 157585, "final_candidate_step": 2400, "updates": 2400, "batch_size": 100,
            "training_count": 5277, "validation_count": 565, "base_pilot_sha256": BASE_PILOT_SHA256,
            "initial_state_sha256": BASE_INIT_SHA256, "base_protected_count": ready["base_protected_count"],
            "inherited_protected_count": ready["inherited_protected_count"],
            "protected_hashes": len(ready["protected"]), "inputs_sha256": INPUT_SHA256,
            "initial_unweighted_validation": raw, "initial_weighted_validation": weighted,
            "initial_terminal_t199_validation": terminal,
            "preflight_seconds": time.perf_counter() - started, **ready["sources"], "quality_gate": QUALITY_GATE}


def run(output: Path = OUTPUT) -> dict:
    output = _output_scope(output, must_be_new=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    ready = prepare()
    model, inputs, protected = ready["model"], ready["inputs"], ready["protected"]
    averaged = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    generator = torch.Generator().manual_seed(43)
    declaration = {"config": CONFIG, **ready["sources"], "parameter_count": 157585,
                   "base_pilot_sha256": BASE_PILOT_SHA256, "base_source_fingerprint": BASE_FINGERPRINT,
                   "initial_state_sha256": BASE_INIT_SHA256, "inputs_sha256": INPUT_SHA256,
                   "protected_assets_unchanged": protected, "base_protected_count": 14,
                   "inherited_protected_count": ready["inherited_protected_count"],
                   "comparison": "Only the per-image v loss weight differs from frozen B.",
                   "hypothesis": "Per-level gradient imbalance may affect quality; not a proven root cause.",
                   "paper": "https://arxiv.org/html/2303.09556v2#S4.SS2",
                   "final_candidate_step": 2400, "official_test_loaded": False, "unseen_audit_bank_used": False,
                   "python_version": platform.python_version(), "torch_version": str(torch.__version__)}
    output.mkdir(parents=True, exist_ok=False)
    # Every one of the 100 known starts is persisted before the first update.
    with (output / "declaration.json").open("x", encoding="utf-8") as stream:
        json.dump(declaration, stream, indent=2, allow_nan=False)
    with (output / "declared_inputs.pt").open("xb") as stream:
        torch.save(inputs, stream)
    history, raw_states, ema_states, training_losses, loss_ema = [], [], [], [], None
    started = time.perf_counter()

    def record(step: int) -> None:
        measured, weighted, terminal = {}, {}, {}
        for kind, net, bank in (("raw", model, raw_states), ("ema", averaged, ema_states)):
            measured[kind], weighted[kind] = evaluate(net, ready["validation"], inputs["validation_t"], inputs["validation_noise"])
            terminal[kind] = evaluate_terminal(net, ready["validation"], inputs["validation_noise"])
            state = d.clone_state(net)
            bank.append({"step": step, "state": state, "state_sha256": d._state_sha256(state),
                         "unweighted_validation": measured[kind], "weighted_validation": weighted[kind],
                         "terminal_t199_validation": terminal[kind]})
        metric = {"step": step, "learning_rate": .001 if step == 0 else o.learning_rate(step),
                  "training_weighted_v_ema": loss_ema, **measured, "weighted_validation": weighted,
                  "terminal_t199_validation": terminal,
                  "elapsed_seconds": time.perf_counter() - started}
        history.append(metric)
        with (output / f"checkpoint_{step:04d}.pt").open("xb") as stream:
            torch.save({"step": step, "raw_state": raw_states[-1]["state"], "ema_state": ema_states[-1]["state"],
                        "optimizer": optimizer.state_dict(), "training_rng_state": generator.get_state(),
                        "metrics": metric, "declaration": declaration}, stream)
        print(f"MINSNR {step:4d}/2400 | raw unweighted v {measured['raw']['v_mse']:.6f} | EMA unweighted v {measured['ema']['v_mse']:.6f} | weighted training EMA {loss_ema}", flush=True)

    record(0)
    for step, indices in enumerate(inputs["batch_indices"], 1):
        optimizer.param_groups[0]["lr"] = o.learning_rate(step)
        loss = train_batch(model, optimizer, ready["training"][indices], generator)
        training_losses.append(loss)
        o.update_ema(averaged, model)
        loss_ema = loss if loss_ema is None else .95 * loss_ema + .05 * loss
        if step % 120 == 0:
            record(step)
    training_seconds = time.perf_counter() - started
    raw_samples, ema_samples = p.generate(model, inputs["generation_noise"]), p.generate(averaged, inputs["generation_noise"])
    p.save_grid(raw_samples, output / "raw_all100.png", "MINSNR5 / RAW final2400 / all100 seed730041 / frozen DDIM32")
    p.save_grid(ema_samples, output / "ema_all100.png", "MINSNR5 / EMA0.995 final2400 / all100 seed730041 / frozen DDIM32")
    verify_hashes(protected)
    if fingerprints() != ready["sources"]:
        raise ValueError("Ablation source/config changed during training.")
    report = {**declaration, "history": history, "training_weighted_v_losses": training_losses,
              "updates": 2400, "batch_size": 100, "images_seen": 240000,
              "training_count": 5277, "validation_count": 565, "generation_seed": 730041,
              "generation_count": 100, "ddim_steps": 32, "parameter_ema_decay": .995,
              "training_seconds": training_seconds, "total_seconds": time.perf_counter() - started,
              "raw_diversity": p.nearest_training(raw_samples, ready["training"]),
              "ema_diversity": p.nearest_training(ema_samples, ready["training"]), "quality_gate": QUALITY_GATE}
    # Inference cache contains no optimizer; checkpoint files retain full evidence.
    with (output / "pilot.pt").open("xb") as stream:
        torch.save({"report": report, "raw_checkpoints": raw_states, "ema_checkpoints": ema_states,
                    "raw_samples": raw_samples, "ema_samples": ema_samples,
                    "generation_noise": inputs["generation_noise"], "training_ids": inputs["training_ids"],
                    "validation_ids": inputs["validation_ids"]}, stream)
    with (output / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    freeze = {**ready["sources"], "final_candidate_step": 2400, "protected_assets_unchanged": protected,
              "files_sha256": {path.name: p.file_sha256(path) for path in sorted(output.iterdir()) if path.is_file()},
              **{kind + "_state_sha256": bank[-1]["state_sha256"] for kind, bank in (("raw", raw_states), ("ema", ema_states))},
              "raw_samples_sha256": d._tensor_sha256(raw_samples), "ema_samples_sha256": d._tensor_sha256(ema_samples)}
    with (output / "freeze.json").open("x", encoding="utf-8") as stream:
        json.dump(freeze, stream, indent=2, allow_nan=False)
    print("MINSNR CANDIDATE FROZEN: " + str(output), flush=True)
    return report


def frozen_cache() -> dict:
    """Verify complete frozen record without deserializing any optimizer file."""
    current = verify_dependencies()
    output = _output_scope(OUTPUT)
    freeze = json.loads((output / "freeze.json").read_text(encoding="utf-8"))
    if freeze["final_candidate_step"] != 2400 or any(freeze[key] != current[key] for key in current):
        raise ValueError("Frozen ablation source/config/final step changed.")
    verify_hashes(freeze["protected_assets_unchanged"])
    expected_files = {"pilot.pt", "metrics.json", "declaration.json", "declared_inputs.pt", "raw_all100.png", "ema_all100.png",
                      *{f"checkpoint_{step:04d}.pt" for step in STEPS}}
    if set(freeze["files_sha256"]) != expected_files:
        raise ValueError("Incomplete frozen output manifest.")
    verify_hashes({str(output / name): value for name, value in freeze["files_sha256"].items()})
    cache = torch.load(output / "pilot.pt", map_location="cpu", weights_only=True)
    report = cache["report"]
    if (d._json_bytes(report["config"]) != d._json_bytes(CONFIG) or report["final_candidate_step"] != 2400
            or report["updates"] != 2400 or report["parameter_count"] != 157585
            or any(report[key] != current[key] for key in current)
            or report["base_pilot_sha256"] != BASE_PILOT_SHA256 or report["inputs_sha256"] != INPUT_SHA256
            or report["protected_assets_unchanged"] != freeze["protected_assets_unchanged"]
            or report["official_test_loaded"] is not False or report["unseen_audit_bank_used"] is not False):
        raise ValueError("Frozen cache configuration/provenance changed.")
    if [entry["step"] for entry in report["history"]] != list(STEPS):
        raise ValueError("Incomplete validation history.")
    for name in ("generation_noise", "training_ids", "validation_ids"):
        if d._tensor_sha256(cache[name]) != INPUT_SHA256[name]:
            raise ValueError("Frozen input identity changed: " + name)
    for kind in ("raw", "ema"):
        bank = cache[kind + "_checkpoints"]
        if [entry["step"] for entry in bank] != list(STEPS):
            raise ValueError("Incomplete checkpoint sequence.")
        for entry, metric in zip(bank, report["history"]):
            if (d._state_sha256(entry["state"]) != entry["state_sha256"]
                    or entry["unweighted_validation"] != metric[kind]
                    or entry["weighted_validation"] != metric["weighted_validation"][kind]
                    or entry["terminal_t199_validation"] != metric["terminal_t199_validation"][kind]):
                raise ValueError("Checkpoint state/metrics changed.")
            for name, value in {**entry["unweighted_validation"], **entry["weighted_validation"],
                                **entry["terminal_t199_validation"]}.items():
                d._score(value, name)
        if (bank[0]["state_sha256"] != BASE_INIT_SHA256
                or bank[-1]["state_sha256"] != freeze[kind + "_state_sha256"]
                or d._tensor_sha256(d._images(cache[kind + "_samples"])) != freeze[kind + "_samples_sha256"]):
            raise ValueError("Initial/final state or final samples changed.")
    return cache


def load_generator(state_kind: str = "raw") -> r.ResidualUNet:
    """Strict final2400 inference only; no optimizer, writes or global RNG change."""
    if state_kind not in ("raw", "ema"):
        raise ValueError("state_kind must be raw or ema.")
    cache = frozen_cache()
    model = _new_model()
    model.load_state_dict(cache[state_kind + "_checkpoints"][-1]["state"], strict=True)
    return model.eval().requires_grad_(False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--train", action="store_true", help="Explicitly launch the single declared 2400-update ablation")
    modes.add_argument("--preflight", action="store_true", help="Read-only readiness checks (default)")
    args = parser.parse_args()
    if args.train:
        run()
    else:
        print(json.dumps(preflight(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
