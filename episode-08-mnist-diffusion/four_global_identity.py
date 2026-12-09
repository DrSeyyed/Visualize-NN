"""Identity-input initialization-only control for the frozen global MLP.

Exact same class/forward/objective/sampler as the parent. Only initial input
weight and bias change. Default is disposable benchmark and read-only preflight;
main must explicitly launch --train. No import-time RNG draws or filesystem I/O.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
import torch
import diffusion as d
import pilot_fours as p
import four_optimized as o
import four_global_mlp as parent

FOLDER = d.ROOT / d.EPISODE
OUTPUT = FOLDER / "code/fours_global_identity_v1"
PARENT_SOURCE_SHA256 = "bf609b5c60c42b90a4a2cfd9db2b95720ab8f3bdb4b19c35c94cbbb68e0fb6fd"
PARENT_PINS = {
    str(FOLDER / "four_global_mlp.py"): PARENT_SOURCE_SHA256,
    str(FOLDER / "test_four_global_mlp.py"): "e357f6df82b0373aa42442f70fba79eaf84a13314172b24ef74e21474313b4de",
    str(FOLDER / "code/fours_global_mlp_v1/pilot.pt"): "65cbd4429de89a4b51eea1702d33f7bf3363030902be2bba20eb93f92ee00a27",
    str(FOLDER / "code/fours_global_mlp_v1/freeze.json"): "f6f72e96554d075f0999d2d69e36d50b56509d5e4e68e34cf1d434c539d8302d",
}
CONFIG = {**parent.CONFIG, "experiment": "four_global_identity_v1",
          "initialization_variant": "in_linear.weight=identity784,in_linear.bias=zero;all_other_initial_tensors_byte_equal_parent_seed42",
          "parent_source_sha256": PARENT_SOURCE_SHA256}
INITIAL_METRICS = dict(parent.INITIAL_METRICS)
GlobalMLPDenoiser = parent.GlobalMLPDenoiser

def _new_model() -> GlobalMLPDenoiser:
    model = parent._new_model()
    with torch.no_grad():
        model.in_linear.weight.copy_(torch.eye(784, dtype=torch.float32))
        model.in_linear.bias.zero_()
    return model

def fingerprints() -> dict:
    original = parent.fingerprints()["sources_sha256"]
    sources = {"candidate": p.file_sha256(Path(__file__)),
               "four_global_mlp": original["candidate"],
               **{name: value for name, value in original.items() if name != "candidate"}}
    return {"sources_sha256": sources, "config_sha256": hashlib.sha256(d._json_bytes(CONFIG)).hexdigest(),
            "source_fingerprint": hashlib.sha256(d._json_bytes({"sources": sources, "config": CONFIG})).hexdigest()}

def verify_hashes(hashes: dict) -> None:
    parent.verify_hashes(hashes)

def _bind_dependencies(protected: dict) -> tuple[dict, dict]:
    verify_hashes(PARENT_PINS)
    source = fingerprints()
    if source["sources_sha256"]["four_global_mlp"] != PARENT_SOURCE_SHA256:
        raise ValueError("Frozen parent MLP source changed.")
    return source, {**protected, **PARENT_PINS}

def dependencies() -> tuple[dict, dict]:
    _, protected = parent.dependencies()
    return _bind_dependencies(protected)

def prepare() -> dict:
    ready = parent.prepare()  # Pure data helper; no model/factory/global mutation.
    ready["source"], ready["protected"] = _bind_dependencies(ready["protected"])
    return ready

def benchmark() -> dict:
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = _new_model()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    clean = torch.rand((100, 1, 28, 28), generator=torch.Generator().manual_seed(901))
    generator, timings = torch.Generator().manual_seed(902), []
    for index in range(6):
        started = time.perf_counter()
        loss = d.train_batch(model, optimizer, clean, generator)
        o.update_ema(ema, model)
        if index:
            timings.append(time.perf_counter() - started)
    return {"parameter_count": sum(value.numel() for value in model.parameters()), "warmup_updates": 1,
            "timed_updates": 5, "timed_batch_seconds": timings, "mean_batch_seconds": sum(timings) / 5,
            "projected_2400_training_seconds": sum(timings) / 5 * 2400, "last_synthetic_v_mse": loss,
            "disposable_model": True, "real_training_updates": 0}

def preflight() -> dict:
    measured, ready = benchmark(), prepare()
    model = _new_model()  # Reset after all disposable synthetic updates.
    inputs = ready["inputs"]
    started = time.perf_counter()
    initial = p.evaluate_both(model, ready["validation"], inputs["validation_t"], inputs["validation_noise"])
    validation_seconds = time.perf_counter() - started
    if initial != INITIAL_METRICS:
        raise ValueError("Zero-v initial control differs from B.")
    forecast = measured["projected_2400_training_seconds"] + 42 * validation_seconds + 45
    return {**measured, **ready["source"], "initial_validation": initial,
            "validation_pass_seconds": validation_seconds, "projected_total_seconds_estimate": forecast,
            "forecast_overhead_assumption_seconds": 45, "forecast_below_five_minutes": forecast < 300,
            "protected_hashes_verified": len(ready["protected"]), "status": "READY for main review;real training not started"}

def run(output: Path = OUTPUT) -> dict:
    if output.resolve() != OUTPUT.resolve():
        raise ValueError("Only code/fours_global_identity_v1 is authorized.")
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    ready = prepare()
    inputs = ready["inputs"]
    raw = _new_model()
    ema = copy.deepcopy(raw).eval().requires_grad_(False)
    optimizer, generator = torch.optim.Adam(raw.parameters(), lr=.001), torch.Generator().manual_seed(43)
    declaration = {"config": CONFIG, **ready["source"], "parameter_count": sum(value.numel() for value in raw.parameters()),
                   "protected_assets_unchanged": ready["protected"], "official_test_loaded": False,
                   "unseen_audit_bank_used": False,
                   "comparison": "Initialization-only control versus frozen global MLP:identity input weight and zero input bias;all other initial tensors and controls identical.",
                   **{name + "_sha256": d._tensor_sha256(value) for name, value in inputs.items()}}
    output.mkdir(parents=True, exist_ok=False)
    with (output / "declaration.json").open("x") as stream:
        json.dump(declaration, stream, indent=2, allow_nan=False)
    with (output / "declared_inputs.pt").open("xb") as stream:
        torch.save(inputs, stream)
    history, raw_states, ema_states, loss_ema = [], [], [], None
    started = time.perf_counter()
    with (output / "training.log").open("x", buffering=1) as log:
        def record(step):
            measured = {kind: p.evaluate_both(model, ready["validation"], inputs["validation_t"], inputs["validation_noise"])
                        for kind, model in (("raw", raw), ("ema", ema))}
            if step == 0 and any(value != INITIAL_METRICS for value in measured.values()):
                raise ValueError("Initial zero-v metrics differ from B.")
            history.append({"step": step, "learning_rate": .001 if not step else o.learning_rate(step),
                            "training_v_ema": loss_ema, **measured, "elapsed_seconds": time.perf_counter() - started})
            raw_state, ema_state = d.clone_state(raw), d.clone_state(ema)
            for state, bank in ((raw_state, raw_states), (ema_state, ema_states)):
                bank.append({"step": step, "state": state, "state_sha256": d._state_sha256(state)})
            with (output / f"checkpoint_{step:04d}.pt").open("xb") as stream:
                torch.save({"step": step, "raw_state": raw_state, "ema_state": ema_state,
                            "optimizer": optimizer.state_dict(), "training_rng_state": generator.get_state(),
                            "metrics": history[-1], "declaration": declaration}, stream)
            with (output / "progress.json").open("w") as stream:
                json.dump({"step": step, "history": history}, stream, indent=2, allow_nan=False)
            message = f"GLOBAL_IDENTITY {step}/2400 | raw v {measured['raw']['v_mse']:.6f} | EMA v {measured['ema']['v_mse']:.6f} | {time.perf_counter()-started:.1f}s"
            print(message, flush=True)
            log.write(message + "\n")
        record(0)
        for step, indices in enumerate(inputs["batch_indices"], 1):
            optimizer.param_groups[0]["lr"] = o.learning_rate(step)
            loss = d.train_batch(raw, optimizer, ready["training"][indices], generator)
            o.update_ema(ema, raw)
            loss_ema = loss if loss_ema is None else .95 * loss_ema + .05 * loss
            if step % 120 == 0:
                record(step)
    training_seconds = time.perf_counter() - started
    raw_samples, ema_samples = p.generate(raw, inputs["generation_noise"]), p.generate(ema, inputs["generation_noise"])
    for kind, samples in (("raw", raw_samples), ("ema", ema_samples)):
        p.save_grid(samples, output / (kind + "_all100.png"), f"GLOBAL_IDENTITY width784 / {kind.upper()} final2400 / DDIM32 / all100")
    verify_hashes(ready["protected"])
    if fingerprints() != ready["source"]:
        raise ValueError("Candidate provenance changed during training.")
    report = {**declaration, "history": history, "updates": 2400, "batch_size": 100,
              "training_count": 5277, "validation_count": 565, "generation_seed": 730041,
              "generation_count": 100, "ddim_steps": 32, "training_seconds": training_seconds,
              "raw_diversity": p.nearest_training(raw_samples, ready["training"]),
              "ema_diversity": p.nearest_training(ema_samples, ready["training"]),
              "quality_gate": "PENDING all100 review;initialization-only control,not accepted quality fix."}
    with (output / "pilot.pt").open("xb") as stream:
        torch.save({"report": report, "raw_checkpoints": raw_states, "ema_checkpoints": ema_states,
                    "raw_samples": raw_samples, "ema_samples": ema_samples, "generation_noise": inputs["generation_noise"],
                    "training_ids": inputs["training_ids"], "validation_ids": inputs["validation_ids"]}, stream)
    with (output / "metrics.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    freeze = {**ready["source"], "pilot_sha256": p.file_sha256(output / "pilot.pt"),
              "raw_state_sha256": raw_states[-1]["state_sha256"], "ema_state_sha256": ema_states[-1]["state_sha256"]}
    with (output / "freeze.json").open("x") as stream:
        json.dump(freeze, stream, indent=2)
    print("GLOBAL_IDENTITY FROZEN: " + str(output), flush=True)
    return report

def load_generator(state_kind: str = "raw") -> GlobalMLPDenoiser:
    if state_kind not in ("raw", "ema"):
        raise ValueError("Choose raw or ema.")
    source, _ = dependencies()
    freeze = json.loads((OUTPUT / "freeze.json").read_text())
    if any(freeze[key] != source[key] for key in source) or p.file_sha256(OUTPUT / "pilot.pt") != freeze["pilot_sha256"]:
        raise ValueError("Frozen identity MLP source/config/cache changed.")
    cache = torch.load(OUTPUT / "pilot.pt", map_location="cpu", weights_only=True)
    report, bank = cache["report"], cache[state_kind + "_checkpoints"]
    if report["config"] != CONFIG or any(report[key] != source[key] for key in source) or [item["step"] for item in bank] != list(range(0, 2401, 120)):
        raise ValueError("Invalid MLP checkpoint provenance or sequence.")
    verify_hashes(report["protected_assets_unchanged"])
    if d._state_sha256(bank[-1]["state"]) != freeze[state_kind + "_state_sha256"]:
        raise ValueError("Final MLP tensor state changed.")
    model = _new_model().eval().requires_grad_(False)
    model.load_state_dict(bank[-1]["state"], strict=True)
    return model

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    run() if parser.parse_args().train else print(json.dumps(preflight(), indent=2, allow_nan=False))

if __name__ == "__main__":
    main()

