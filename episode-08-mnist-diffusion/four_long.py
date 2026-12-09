"""Separate continuation of frozen B2400 to a declared final global step12000.

Duration AND renewed learning rate change; this is not a pure duration ablation.
Default CLI is read-only preflight. Real training requires explicit --train.
No import-time filesystem access, random draws, optimization or output writes.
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

import diffusion as d
import pilot_fours as p
import four_optimized as o
import four_residual as r

FOLDER = d.ROOT / d.EPISODE
OUTPUT = FOLDER / "code/fours_long_v1"
BASE_FOLDER = FOLDER / "code/fours_residual_v1"
BASE_CHECKPOINT = BASE_FOLDER / "checkpoint_2400.pt"
BASE_CHECKPOINT_SHA256 = "91beb963c1267049fd415f85bdb284caa5f81985a644245e569076256da10ffd"
BASE_PILOT_SHA256 = "9d2e8666f9cfb81ab631d2d43bbbbcf61f4b13ccd5a9aecd40bd76313743ce20"
BASE_CONFIG_SHA256 = "04953dca9f0826a161de764e5fda79d9b78835e74d20dbb8f71305ae83307ef4"
PINNED_SOURCES = {
    "diffusion": "fbd572f103c52315c2df5b03520d194aeec1da24de90f68be5b20510810a0a1d",
    "pilot_fours": "713bfbc1d9c39ed7402610d6f28f87b0e296f4b7f59806228596fc8fcbdd8ac8",
    "four_optimized": "8e5c8b5eba4eea69c951d61d41a65da26d4b8113db8459266bdc091bcdb49e85",
    "four_residual": "088c433f17346d3093c210f0e1784fbae1ce33e542622c5c94a07643ad2ebe95",
    "four_wide": "00f9a608f7cb75364b3f18aafbb423d4dc8702909515481b5eb99ea2667e4fe7",
}
CONFIG = {**r.CONFIG, "experiment": "four_only_long_v1", "updates": 12000,
          "resume_global_step": 2400, "additional_updates": 9600,
          "learning_rate": .0002, "checkpoint_every": 600, "validate_every": 240,
          "learning_rate_schedule": "linear from1e-5 at2400 to2e-4 at2520; constant through9600; cosine to1e-5 at12000",
          "development_grid_steps": [4800, 7200, 9600], "final_candidate_step": 12000}


def learning_rate(step: int) -> float:
    if type(step) is not int or not 2400 <= step <= 12000:
        raise ValueError("Global step must be an integer in2400..12000.")
    if step <= 2520:
        return 1e-5 + (.0002 - 1e-5) * ((step - 2400) / 120)
    if step <= 9600:
        return .0002
    return 1e-5 + (.0002 - 1e-5) * (1 + math.cos(math.pi * (step - 9600) / 2400)) / 2


def _new_model() -> r.ResidualUNet:
    return r._new_model()


def tree_sha256(value) -> str:
    """Exact nested optimizer/RNG/state fingerprint, independent of torch serialization."""
    digest = hashlib.sha256()

    def visit(item) -> None:
        if isinstance(item, torch.Tensor):
            digest.update(d._json_bytes(["tensor", str(item.dtype), list(item.shape)]))
            digest.update(item.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(b"dict")
            for key in sorted(item, key=repr):
                visit(key)
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode())
            for child in item:
                visit(child)
        else:
            digest.update(d._json_bytes([type(item).__name__, item]))
    visit(value)
    return digest.hexdigest()


def fingerprints() -> dict:
    sources = {"candidate": p.file_sha256(Path(__file__)),
               **{name: p.file_sha256(FOLDER / (name + ".py")) for name in PINNED_SOURCES}}
    return {"sources_sha256": sources,
            "config_sha256": hashlib.sha256(d._json_bytes(CONFIG)).hexdigest(),
            "source_fingerprint": hashlib.sha256(d._json_bytes({"sources": sources, "config": CONFIG})).hexdigest()}


def verify_dependencies() -> dict:
    """Read/hash dependencies, without deserializing any optimizer or drawing RNG."""
    actual = fingerprints()
    if any(actual["sources_sha256"][name] != value for name, value in PINNED_SOURCES.items()):
        raise ValueError("A pinned frozen dependency source changed.")
    if hashlib.sha256(d._json_bytes(r.CONFIG)).hexdigest() != BASE_CONFIG_SHA256:
        raise ValueError("Frozen B configuration changed.")
    if p.file_sha256(BASE_CHECKPOINT) != BASE_CHECKPOINT_SHA256:
        raise ValueError("Frozen B2400 checkpoint changed.")
    if p.file_sha256(BASE_FOLDER / "pilot.pt") != BASE_PILOT_SHA256:
        raise ValueError("Frozen B pilot cache changed.")
    wide = FOLDER / "code/fours_wide_v1"
    if p.file_sha256(wide / "pilot.pt") != "7d24bf37791969a70da5e1d50d862393b2883185e8dcd156e3ca786130ebc685":
        raise ValueError("Frozen wide pilot cache changed.")
    return actual


def verify_hashes(hashes: dict[str, str]) -> None:
    if any(p.file_sha256(Path(path)) != expected for path, expected in hashes.items()):
        raise ValueError("A protected input changed.")


def verified_base() -> tuple[dict, dict, dict]:
    sources = verify_dependencies()
    checkpoint = torch.load(BASE_CHECKPOINT, map_location="cpu", weights_only=True)
    declaration = checkpoint["declaration"]
    if checkpoint["step"] != 2400 or declaration["config"] != r.CONFIG:
        raise ValueError("Expected the original B2400 configuration and global step.")
    if declaration["config_sha256"] != BASE_CONFIG_SHA256 or declaration["source_fingerprint"] != r.fingerprints()["source_fingerprint"]:
        raise ValueError("B checkpoint source/config fingerprints do not match.")
    expected_sources = {"candidate": PINNED_SOURCES["four_residual"],
                        **{name: PINNED_SOURCES[name] for name in ("diffusion", "pilot_fours", "four_optimized")}}
    if declaration["sources_sha256"] != expected_sources:
        raise ValueError("B checkpoint dependency provenance changed.")
    groups, states = checkpoint["optimizer"]["param_groups"], checkpoint["optimizer"]["state"]
    if len(groups) != 1 or groups[0]["lr"] != 1e-5 or len(states) != 88 or any(value["step"].item() != 2400 for value in states.values()):
        raise ValueError("Expected complete original B2400 Adam state.")
    protected = dict(declaration["untouched_input_hashes"])
    verify_hashes(protected)
    old = [*sorted(BASE_FOLDER.rglob("*")), *sorted((FOLDER / "code/fours_wide_v1").rglob("*")),
           *sorted((FOLDER / "code/fours_optimized_v1").rglob("*")),
           *[FOLDER / (name + ".py") for name in PINNED_SOURCES],
           *[FOLDER / name for name in ("test_four_residual.py", "test_four_optimized.py", "test_four_wide.py")]]
    protected.update({str(path): p.file_sha256(path) for path in old if path.is_file()})
    return checkpoint, protected, sources


def restore_state(checkpoint: dict) -> tuple[r.ResidualUNet, r.ResidualUNet, torch.optim.Adam, torch.Generator]:
    """Copy raw, EMA, complete Adam and independent local RNG; no optimizer step."""
    raw = _new_model()
    raw.load_state_dict(checkpoint["raw_state"], strict=True)
    ema = copy.deepcopy(raw).eval().requires_grad_(False)
    ema.load_state_dict(checkpoint["ema_state"], strict=True)
    optimizer = torch.optim.Adam(raw.parameters(), lr=1e-5)
    optimizer.load_state_dict(copy.deepcopy(checkpoint["optimizer"]))
    generator = torch.Generator().set_state(checkpoint["training_rng_state"].clone())
    return raw, ema, optimizer, generator


def prepare() -> dict:
    base, protected, sources = verified_base()
    clean, labels = d.load_mnist(d.ROOT, "train")
    training_ids, validation_ids = p.four_split_ids(labels)
    if (len(training_ids), len(validation_ids)) != (5277, 565):
        raise ValueError("Original four-only split counts changed.")
    order = torch.randperm(60000, generator=torch.Generator().manual_seed(42))[:6000]
    selected = labels[order] == 4
    times, corruption = d.fixed_noise(6000, 44)
    inputs = {"training_ids": training_ids, "validation_ids": validation_ids,
              "validation_t": times[selected].clone(), "validation_noise": corruption[selected].clone(),
              "generation_noise": p.declared_noise(), "batch_indices": p.batch_indices(5277, updates=12000)}
    original = torch.load(BASE_FOLDER / "declared_inputs.pt", map_location="cpu", weights_only=True)
    for name, value in inputs.items():
        if not torch.equal(value[:2400] if name == "batch_indices" else value, original[name]):
            raise ValueError("Continuation input/prefix differs from frozen B: " + name)
    raw, ema, optimizer, generator = restore_state(base)
    if sum(value.numel() for value in raw.parameters()) != 157585:
        raise ValueError("Continuation must use the original157585-parameter residual model.")
    return {"base": base, "protected": protected, "sources": sources, "inputs": inputs,
            "training": clean[training_ids].clone(), "validation": clean[validation_ids].clone(),
            "raw": raw, "ema": ema, "optimizer": optimizer, "generator": generator}


def preflight() -> dict:
    """Read-only real-state/data QA; performs zero training updates and no sampling."""
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    ready = prepare()
    inputs, base = ready["inputs"], ready["base"]
    metrics = {kind: p.evaluate_both(ready[kind], ready["validation"], inputs["validation_t"], inputs["validation_noise"]) for kind in ("raw", "ema")}
    if any(metrics[kind] != base["metrics"][kind] for kind in metrics):
        raise ValueError("Restored validation metrics differ from B2400.")
    return {"status": "READY; awaiting explicit main launch", "real_updates_performed": 0,
            "parameter_count": 157585, "resume_step": 2400, "final_step": 12000,
            "additional_updates": 9600, "validation": metrics, **ready["sources"],
            "base_checkpoint_sha256": BASE_CHECKPOINT_SHA256,
            "raw_state_sha256": d._state_sha256(d.clone_state(ready["raw"])),
            "ema_state_sha256": d._state_sha256(d.clone_state(ready["ema"])),
            "optimizer_sha256": tree_sha256(ready["optimizer"].state_dict()),
            "training_rng_sha256": d._tensor_sha256(ready["generator"].get_state()),
            "protected_hashes": len(ready["protected"]),
            "first_continued_learning_rate": learning_rate(2401)}


def _output_scope(output: Path, must_be_new: bool = False) -> Path:
    output = output.resolve()
    if output != OUTPUT.resolve():
        raise ValueError("Only code/fours_long_v1 is authorized.")
    if must_be_new and output.exists():
        raise FileExistsError("Refusing existing continuation output: " + str(output))
    return output


def run(output: Path = OUTPUT) -> dict:
    output = _output_scope(output, must_be_new=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    ready = prepare()
    raw, ema, optimizer, generator = (ready[name] for name in ("raw", "ema", "optimizer", "generator"))
    inputs, base, protected = ready["inputs"], ready["base"], ready["protected"]
    declaration = {"config": CONFIG, **ready["sources"], "parameter_count": 157585,
                   "base_checkpoint_sha256": BASE_CHECKPOINT_SHA256,
                   "base_raw_state_sha256": d._state_sha256(base["raw_state"]),
                   "base_ema_state_sha256": d._state_sha256(base["ema_state"]),
                   "base_optimizer_sha256": tree_sha256(base["optimizer"]),
                   "base_training_rng_sha256": d._tensor_sha256(base["training_rng_state"]),
                   **{name + "_sha256": d._tensor_sha256(value) for name, value in inputs.items()},
                   "protected_assets_unchanged": protected,
                   "comparison": "Duration plus renewed learning rate; not a pure duration ablation.",
                   "final_candidate_step": 12000, "official_test_loaded": False, "unseen_audit_bank_used": False,
                   "python_version": platform.python_version(), "torch_version": str(torch.__version__)}
    output.mkdir(parents=True, exist_ok=False)
    with (output / "declaration.json").open("x", encoding="utf-8") as stream:
        json.dump(declaration, stream, indent=2, allow_nan=False)
    with (output / "declared_inputs.pt").open("xb") as stream:
        torch.save(inputs, stream)
    history, checkpoint_metrics, raw_states, ema_states = [], [], [], []
    loss_ema = base["metrics"]["training_v_ema"]
    started = time.perf_counter()
    log = (output / "training.log").open("x", encoding="utf-8", buffering=1)

    def record(step: int, validation_due: bool, checkpoint_due: bool) -> None:
        measured = {kind: p.evaluate_both(model, ready["validation"], inputs["validation_t"], inputs["validation_noise"])
                    for kind, model in (("raw", raw), ("ema", ema))}
        metric = {"step": step, "learning_rate": learning_rate(step), "training_v_ema": loss_ema,
                  **measured, "elapsed_seconds": time.perf_counter() - started}
        if validation_due:
            history.append(metric)
        if checkpoint_due:
            checkpoint_metrics.append(metric)
            raw_state, ema_state = d.clone_state(raw), d.clone_state(ema)
            for kind, state, bank in (("raw", raw_state, raw_states), ("ema", ema_state, ema_states)):
                bank.append({"step": step, "state": state, "state_sha256": d._state_sha256(state), "metrics": measured[kind]})
            with (output / f"checkpoint_{step:05d}.pt").open("xb") as stream:
                torch.save({"step": step, "raw_state": raw_state, "ema_state": ema_state,
                            "optimizer": optimizer.state_dict(), "training_rng_state": generator.get_state(),
                            "metrics": metric, "declaration": declaration}, stream)
        with (output / "progress.json").open("w", encoding="utf-8") as stream:
            json.dump({"step": step, "history": history, "checkpoint_metrics": checkpoint_metrics}, stream, indent=2, allow_nan=False)
        message = f"LONG {step:5d}/12000 | raw v {measured['raw']['v_mse']:.6f} eps {measured['raw']['epsilon_mse']:.6f} | EMA v {measured['ema']['v_mse']:.6f} eps {measured['ema']['epsilon_mse']:.6f} | {time.perf_counter()-started:.1f}s"
        print(message, flush=True)
        log.write(message + "\n")

    try:
        record(2400, True, True)
        for step in range(2401, 12001):
            optimizer.param_groups[0]["lr"] = learning_rate(step)
            loss = d.train_batch(raw, optimizer, ready["training"][inputs["batch_indices"][step - 1]], generator)
            o.update_ema(ema, raw)
            loss_ema = .95 * loss_ema + .05 * loss
            if step % 240 == 0 or step % 600 == 0:
                record(step, step % 240 == 0, step % 600 == 0)
            if step in CONFIG["development_grid_steps"]:
                for kind, model in (("raw", raw), ("ema", ema)):
                    samples = p.generate(model, inputs["generation_noise"])
                    p.save_grid(samples, output / f"{kind}_step{step:05d}_all100.png", f"LONG / {kind} global{step} / same100 development starts / DDIM32")
        training_seconds = time.perf_counter() - started
        raw_samples, ema_samples = p.generate(raw, inputs["generation_noise"]), p.generate(ema, inputs["generation_noise"])
        p.save_grid(raw_samples, output / "raw_all100.png", "LONG / RAW final12000 / DDIM32 / no checkpoint selection")
        p.save_grid(ema_samples, output / "ema_all100.png", "LONG / EMA0.995 final12000 / DDIM32 / no checkpoint selection")
        verify_hashes(protected)
        if fingerprints() != ready["sources"]:
            raise ValueError("Continuation source provenance changed during the run.")
        report = {**declaration, "history": history, "checkpoint_metrics": checkpoint_metrics,
                  "updates": 12000, "additional_updates": 9600, "batch_size": 100,
                  "training_count": 5277, "validation_count": 565, "generation_seed": 730041,
                  "generation_count": 100, "ddim_steps": 32, "parameter_ema_decay": .995,
                  "training_seconds": training_seconds, "total_seconds": time.perf_counter() - started,
                  "raw_diversity": p.nearest_training(raw_samples, ready["training"]),
                  "ema_diversity": p.nearest_training(ema_samples, ready["training"]),
                  "quality_gate": "PENDING main all100 review and independent audit; final12000 only."}
        # Generator cache deliberately contains no optimizer state.
        with (output / "pilot.pt").open("xb") as stream:
            torch.save({"report": report, "raw_checkpoints": raw_states, "ema_checkpoints": ema_states,
                        "raw_samples": raw_samples, "ema_samples": ema_samples,
                        "generation_noise": inputs["generation_noise"], "training_ids": inputs["training_ids"],
                        "validation_ids": inputs["validation_ids"]}, stream)
        with (output / "metrics.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        freeze = {**ready["sources"], "pilot_sha256": p.file_sha256(output / "pilot.pt"),
                  "raw_state_sha256": raw_states[-1]["state_sha256"], "ema_state_sha256": ema_states[-1]["state_sha256"],
                  "raw_samples_sha256": d._tensor_sha256(raw_samples), "ema_samples_sha256": d._tensor_sha256(ema_samples),
                  "final_candidate_step": 12000, "protected_assets_unchanged": protected}
        with (output / "freeze.json").open("x", encoding="utf-8") as stream:
            json.dump(freeze, stream, indent=2, allow_nan=False)
        print("LONG CANDIDATE FROZEN: " + str(output), flush=True)
        return report
    finally:
        log.close()


def load_generator(state_kind: str = "raw") -> r.ResidualUNet:
    """Load only final12000 raw/EMA generator with strict frozen provenance.

    No optimizer deserialization, writes, RNG mutation, training or sampling.
    """
    if state_kind not in ("raw", "ema"):
        raise ValueError("state_kind must be raw or ema.")
    current = verify_dependencies()
    output = _output_scope(OUTPUT)
    freeze = json.loads((output / "freeze.json").read_text(encoding="utf-8"))
    if any(freeze[key] != current[key] for key in current) or freeze["final_candidate_step"] != 12000:
        raise ValueError("Frozen continuation provenance changed.")
    verify_hashes(freeze["protected_assets_unchanged"])
    if p.file_sha256(output / "pilot.pt") != freeze["pilot_sha256"]:
        raise ValueError("Frozen continuation cache changed.")
    cache = torch.load(output / "pilot.pt", map_location="cpu", weights_only=True)
    report = cache["report"]
    if report["config"] != CONFIG or report["final_candidate_step"] != 12000 or any(report[key] != current[key] for key in current):
        raise ValueError("Continuation cache configuration/provenance changed.")
    checkpoints = cache[state_kind + "_checkpoints"]
    if [item["step"] for item in checkpoints] != list(range(2400, 12001, 600)):
        raise ValueError("Incomplete continuation checkpoint sequence.")
    final = checkpoints[-1]
    if d._state_sha256(final["state"]) != freeze[state_kind + "_state_sha256"] or final["state_sha256"] != freeze[state_kind + "_state_sha256"]:
        raise ValueError("Final generator tensor state changed.")
    model = _new_model()
    model.load_state_dict(final["state"], strict=True)
    return model.eval().requires_grad_(False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--train", action="store_true", help="Explicitly launch the declared9600 additional updates after review")
    modes.add_argument("--preflight", action="store_true", help="Read-only readiness checks (default)")
    args = parser.parse_args()
    if args.train:
        run()
    else:
        print(json.dumps(preflight(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
