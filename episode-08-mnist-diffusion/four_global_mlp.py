"""Whole-image dense architecture alternative; direct, unweighted v prediction.

Width784/two FiLM residual blocks:3,910,592 parameters, not the compact UNet.
No analytic output skip, preconditioning, template, attention or convolution.
Default CLI is disposable synthetic benchmark plus read-only real-data preflight.
Real training requires --train after main review. Import has no RNG/I/O effects.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import diffusion as d
import pilot_fours as p
import four_optimized as o

FOLDER = d.ROOT / d.EPISODE
OUTPUT = FOLDER / "code/fours_global_mlp_v1"
BASE = FOLDER / "code/fours_residual_v1"
LONG_FREEZE = FOLDER / "code/fours_long_v1/freeze.json"
PINS = {"diffusion": "fbd572f103c52315c2df5b03520d194aeec1da24de90f68be5b20510810a0a1d",
        "pilot_fours": "713bfbc1d9c39ed7402610d6f28f87b0e296f4b7f59806228596fc8fcbdd8ac8",
        "four_optimized": "8e5c8b5eba4eea69c951d61d41a65da26d4b8113db8459266bdc091bcdb49e85",
        "four_residual": "088c433f17346d3093c210f0e1784fbae1ce33e542622c5c94a07643ad2ebe95"}
INPUT_PINS = {str(BASE / "pilot.pt"): "9d2e8666f9cfb81ab631d2d43bbbbcf61f4b13ccd5a9aecd40bd76313743ce20",
              str(BASE / "declared_inputs.pt"): "4bdeb63daef5ca75497210d0759eeb9d6dc0853d65c344b7905fb49e63b9d2c1",
              str(LONG_FREEZE): "140a8a4e2092cb75d2b661362c7b47b0759e13d093b2f1dc3b32f1f1a13f4e11"}
CONFIG = {"experiment": "four_global_mlp_v1", "architecture": "fully_connected_residual_FiLM",
          "input_output_dim": 784, "hidden_width": 784, "residual_blocks": 2,
          "normalization": "LayerNorm", "activation": "SiLU", "time_embedding_dim": 32,
          "time_hidden_dim": 64, "time_frequencies": "16, exp(-log10000*i/16),raw t,cos then sin",
          "output": "direct v,zero initialized Linear784to784", "loss": "unweighted_v_mse",
          "optimizer": "Adam", "learning_rate_schedule": "o.learning_rate:1e-3 through1200,cosine to1e-5 at2400",
          "parameter_ema_decay": .995, "seed": 42, "shuffle_seed": 42, "training_noise_seed": 43,
          "validation_noise_seed": 44, "generation_seed": 730041, "generation_count": 100,
          "digit": 4, "training_count": 5277, "validation_count": 565,
          "updates": 2400, "batch_size": 100, "checkpoint_every": 120, "ddim_steps": 32,
          "schedule_sampler": "frozen diffusion.SCHEDULE and ddim_sample", "cpu_threads": 4,
          "deterministic_algorithms": True, "device": "cpu", "dtype": "float32"}
INITIAL_METRICS = {"v_mse": .9632500853632382, "epsilon_mse": .4837853190398117}

class MLPBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1, self.linear1 = nn.LayerNorm(784), nn.Linear(784, 784)
        self.norm2, self.time = nn.LayerNorm(784), nn.Linear(64, 1568)
        self.linear2 = nn.Linear(784, 784)
        nn.init.zeros_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        h = self.linear1(F.silu(self.norm1(x)))
        scale, shift = self.time(F.silu(embedding)).chunk(2, dim=1)
        return x + self.linear2(F.silu(self.norm2(h) * (1 + scale) + shift))

class GlobalMLPDenoiser(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.time_mlp = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 64))
        self.in_linear = nn.Linear(784, 784)
        self.blocks = nn.ModuleList([MLPBlock(), MLPBlock()])
        self.out_norm, self.out_linear = nn.LayerNorm(784), nn.Linear(784, 784)
        nn.init.zeros_(self.out_linear.weight)
        nn.init.zeros_(self.out_linear.bias)

    def forward_features(self, x_t: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:
        x_t, t = d._images(x_t), d._times(t, len(x_t))
        frequencies = torch.exp(-math.log(10000) * torch.arange(16, dtype=torch.float32) / 16)
        angles = t.float()[:, None] * frequencies[None, :]
        embedding = self.time_mlp(torch.cat((angles.cos(), angles.sin()), dim=1))
        flat = x_t.flatten(1)
        features = {"input": x_t, "flat_input": flat, "time_embedding": embedding}
        hidden = self.in_linear(flat)
        features["hidden0"] = hidden
        for index, block in enumerate(self.blocks, 1):
            hidden = block(hidden, embedding)
            features[f"hidden{index}"] = hidden
        v_pred = self.out_linear(F.silu(self.out_norm(hidden))).reshape_as(x_t)
        alpha = d.SCHEDULE.extract(t, len(x_t))
        return {**features, "v_pred": v_pred, "noise_pred": (1 - alpha).sqrt() * x_t + alpha.sqrt() * v_pred}

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x_t, t)["noise_pred"]

def _new_model() -> GlobalMLPDenoiser:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return GlobalMLPDenoiser().cpu().float()

def fingerprints() -> dict:
    sources = {"candidate": p.file_sha256(Path(__file__)),
               **{name: p.file_sha256(FOLDER / (name + ".py")) for name in PINS}}
    return {"sources_sha256": sources, "config_sha256": hashlib.sha256(d._json_bytes(CONFIG)).hexdigest(),
            "source_fingerprint": hashlib.sha256(d._json_bytes({"sources": sources, "config": CONFIG})).hexdigest()}

def verify_hashes(hashes: dict) -> None:
    if any(p.file_sha256(Path(path)) != value for path, value in hashes.items()):
        raise ValueError("A protected frozen input changed.")

def dependencies() -> tuple[dict, dict]:
    source = fingerprints()
    if any(source["sources_sha256"][name] != value for name, value in PINS.items()):
        raise ValueError("A pinned frozen source changed.")
    verify_hashes(INPUT_PINS)
    protected = {**json.loads(LONG_FREEZE.read_text())["protected_assets_unchanged"], **INPUT_PINS,
                 **{str(FOLDER / (name + ".py")): value for name, value in PINS.items()}}
    verify_hashes(protected)
    return source, protected

def prepare() -> dict:
    source, protected = dependencies()
    clean, labels = d.load_mnist(d.ROOT, "train")
    train_ids, val_ids = p.four_split_ids(labels)
    if (len(train_ids), len(val_ids)) != (5277, 565):
        raise ValueError("Original four split changed.")
    order = torch.randperm(60000, generator=torch.Generator().manual_seed(42))[:6000]
    selected = labels[order] == 4
    times, noise = d.fixed_noise(6000, 44)
    inputs = {"training_ids": train_ids, "validation_ids": val_ids,
              "validation_t": times[selected].clone(), "validation_noise": noise[selected].clone(),
              "generation_noise": p.declared_noise(), "batch_indices": p.batch_indices(5277)}
    original = torch.load(BASE / "declared_inputs.pt", map_location="cpu", weights_only=True)
    if any(not torch.equal(value, original[name]) for name, value in inputs.items()):
        raise ValueError("Data,corruption,batches or declared starts differ from B.")
    return {"source": source, "protected": protected, "inputs": inputs,
            "training": clean[train_ids].clone(), "validation": clean[val_ids].clone()}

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
        raise ValueError("Only code/fours_global_mlp_v1 is authorized.")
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
                   "comparison": "Whole-image dense architecture alternative,not proof of root cause;all other training controls match B.",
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
            message = f"GLOBAL_MLP {step}/2400 | raw v {measured['raw']['v_mse']:.6f} | EMA v {measured['ema']['v_mse']:.6f} | {time.perf_counter()-started:.1f}s"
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
        p.save_grid(samples, output / (kind + "_all100.png"), f"GLOBAL_MLP width784 / {kind.upper()} final2400 / DDIM32 / all100")
    verify_hashes(ready["protected"])
    if fingerprints() != ready["source"]:
        raise ValueError("Candidate provenance changed during training.")
    report = {**declaration, "history": history, "updates": 2400, "batch_size": 100,
              "training_count": 5277, "validation_count": 565, "generation_seed": 730041,
              "generation_count": 100, "ddim_steps": 32, "training_seconds": training_seconds,
              "raw_diversity": p.nearest_training(raw_samples, ready["training"]),
              "ema_diversity": p.nearest_training(ema_samples, ready["training"]),
              "quality_gate": "PENDING all100 review;architecture alternative,not accepted quality fix."}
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
    print("GLOBAL_MLP FROZEN: " + str(output), flush=True)
    return report

def load_generator(state_kind: str = "raw") -> GlobalMLPDenoiser:
    if state_kind not in ("raw", "ema"):
        raise ValueError("Choose raw or ema.")
    source, _ = dependencies()
    freeze = json.loads((OUTPUT / "freeze.json").read_text())
    if any(freeze[key] != source[key] for key in source) or p.file_sha256(OUTPUT / "pilot.pt") != freeze["pilot_sha256"]:
        raise ValueError("Frozen MLP source/config/cache changed.")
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
