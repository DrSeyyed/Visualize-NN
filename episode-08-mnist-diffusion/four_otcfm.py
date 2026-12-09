"""Paired I-CFM / exact balanced minibatch OT-CFM, sigma=0, from scratch.

Tong et al., https://arxiv.org/abs/2302.00482, equations 14--17. Each OT
batch uses every occurrence once, rather than TorchCFM's default resampling.
Import has no I/O, RNG draws, CUDA queries, or training. Main owns GPU release.
generate(model, noise, steps=64) returns samples, raw terminal, steps and nfe.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import diffusion as d
import four_residual as r
import four_wgan_gp as w
import four_patch_transformer_cuda as h

FOLDER = Path(__file__).resolve().parent
OUTPUT = FOLDER / "code/fours_otcfm_v1"
PLAN = FOLDER / "code/otcfm_plan.json"
MANIFEST = FOLDER / "code/cuda_environment.json"
VARIANTS = ("icfm", "otcfm")
SOURCE_NAMES = ("four_otcfm.py", "test_four_otcfm.py",
                "four_ot_assignment.py", "test_four_ot_assignment.py")
PINS = {
    str(FOLDER / "four_wgan_gp.py"): "ca82f801f2c46d9f0d142d4b627cf53d068faa059eb0d48dac4cfb420f34369b",
    str(FOLDER / "test_four_wgan_gp.py"): "ea170d3882c148fdb466afc02ea7475950b89812f7dd39ab98297ecc3a1df23e",
    str(FOLDER / "four_residual.py"): "088c433f17346d3093c210f0e1784fbae1ce33e542622c5c94a07643ad2ebe95",
    str(FOLDER / "four_patch_transformer_cuda.py"): "87f6079e47a3298bf5f994fff871096d5654eb5f4237e08169a787dac19d5744",
    str(w.c.CPU_REFERENCE / "declared_inputs.pt"): "65382313e4d0f439d9ca0eba737505fda461e930986811d9e4f1813959d32ad5",
    str(MANIFEST): "1a884123b5b4159435df5b7adf1fa85743e5793f1b0b1684b6c4f29d2fdc6f1e",
}
CONFIG = {
    "experiment": "fours_otcfm_v1", "variants": list(VARIANTS),
    "architecture": "frozen ResidualUNet components; continuous199t; direct velocity",
    "parameters": 157585, "time": "float32 N in [0,1];16 sinusoidal frequencies",
    "initialization": "CPU42;CPU/all-CUDA fork;identical independent initial states",
    "pretrained_weights": False, "sigma": 0., "path": "(1-t)*x0+t*x1",
    "target": "x1-x0", "loss": "mean squared velocity over samples and pixels",
    "pairing": "I:stored order;OT:exact CPU float64 squared-pixel balanced assignment",
    "occurrences": "all100 columns once;including repeated image identities",
    "training_count": 5277, "validation_count": 565,
    "data": "unfiltered original TRAIN grayscale fours;affine[-1,1]",
    "updates_per_variant": 2400, "total_optimizer_updates": 4800,
    "batch_size": 100, "checkpoint_every": 120, "states_per_variant": 21,
    "optimizer": "Adam", "lr": .001, "final_lr": 1e-5,
    "lr_schedule": "constant1..1200;cosine1201..2400", "betas": [.9, .999],
    "eps": 1e-8, "weight_decay": 0., "gradient_clipping": False, "ema_decay": .995,
    "training_rng": "privateCPU43:Gaussian(N,1,28,28) then uniform(N);same both runs",
    "validation_rng": "privateCPU44:Gaussian565 then uniform565;fixed before updates",
    "validation_coupling": "ONE full565x565 assignment;independent of evaluation chunks",
    "validation_tasks": ["independent_velocity_mse", "ot_velocity_mse"],
    "metric_note": "fixed task regression MSE;not accuracy or sample quality;no state selection",
    "generation_seed": 730041, "generation_count": 100,
    "integrator": "explicit Heun t0..t1;no intermediate clipping", "steps": 64, "nfe": 128,
    "inference_chunk": 100, "inference_padding": "repeat first item of tail to100;discard padding only",
    "terminal": "save raw normalized tensor;view=clamp[-1,1] affine[0,1]",
    "dtype": "float32", "training_torch": "2.11.0+cu128", "AMP": False, "TF32": False,
    "selection": "final2400 raw and EMA;all100 starts;no new generation bank",
}


def _sha(path):
    return w.p.file_sha256(Path(path))


def _digest(value):
    return hashlib.sha256(d._json_bytes(value)).hexdigest()


def _variant(variant):
    if variant not in VARIANTS:
        raise ValueError("Choose icfm or otcfm.")
    return variant


def _guard_device(device, gpu_released=False, *, seed=False):
    """Metadata checks precede every CUDA query, transfer, or random-state fork."""
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("CPU or CUDA required.")
    if device.type == "cuda" or seed and torch.version.cuda is not None:
        h._require_cuda_release(gpu_released)
    return device


def _images(value, device="cpu"):
    device = torch.device(device)
    if (not isinstance(value, torch.Tensor) or value.device != device
            or value.dtype != torch.float32 or value.ndim != 4 or not len(value)
            or tuple(value.shape[1:]) != (1, 28, 28) or not bool(torch.isfinite(value).all())):
        raise ValueError("Expected finite same-device float32 (N,1,28,28).")
    return value


def _times(value, count, device):
    if (not isinstance(value, torch.Tensor) or value.device != torch.device(device)
            or value.dtype != torch.float32 or tuple(value.shape) != (count,)
            or not bool(torch.isfinite(value).all()) or not bool(((value >= 0) & (value <= 1)).all())):
        raise ValueError("Expected continuous float32 N times in [0,1].")
    return value


def _device(model):
    tensors = [*model.parameters(), *model.buffers()]
    device = tensors[0].device if tensors else torch.device("cpu")
    if any(t.device != device or t.is_floating_point() and t.dtype != torch.float32 for t in tensors):
        raise ValueError("Field tensors must share a device and use float32.")
    return device


class VelocityUNet(r.ResidualUNet):
    """Exact parent components/initialization; continuous times and raw field only."""

    _gpu_released = False

    def forward_features(self, x, t):
        device = _guard_device(self.in_conv.weight.device, self._gpu_released)
        x = _images(x, device)
        t = _times(t, len(x), device)
        frequencies = torch.exp(-math.log(10000) * torch.arange(16, dtype=torch.float32, device=device) / 16)
        angles = (199 * t[:, None]) * frequencies[None, :]
        embedding = self.time_mlp(torch.cat((angles.cos(), angles.sin()), dim=1))
        e28 = self.encoder28(self.in_conv(x), embedding)
        e14 = self.encoder14(self.down14(e28), embedding)
        e7 = self.encoder7(self.down7(e14), embedding)
        attention = self.attention7(e7)
        middle = self.middle7(attention, embedding)
        up14 = self.up14(F.interpolate(middle, scale_factor=2, mode="nearest"))
        dec14 = self.decoder14(torch.cat((up14, e14), dim=1), embedding)
        up28 = self.up28(F.interpolate(dec14, scale_factor=2, mode="nearest"))
        dec28 = self.decoder28(torch.cat((up28, e28), dim=1), embedding)
        velocity = self.out_conv(F.silu(self.out_norm(dec28)))
        return {"input": x, "time_embedding": embedding, "encoder28": e28,
                "encoder14": e14, "encoder7": e7, "attention7": attention,
                "middle7": middle, "decoder14": dec14, "decoder28": dec28, "velocity": velocity}

    def forward(self, x, t):
        return self.forward_features(x, t)["velocity"]

    def generate(self, noise, steps=64):
        return generate(self, noise, steps)


def new_models(device="cpu", *, gpu_released=False):
    target = _guard_device(device, gpu_released, seed=True)
    with h.isolated_rng(42), torch.device("cpu"):
        control = VelocityUNet().float()
        treatment = copy.deepcopy(control)
    if sum(p.numel() for p in control.parameters()) != 157585:
        raise ValueError("Frozen residual architecture changed.")
    for model in (control, treatment):
        model._gpu_released = gpu_released
    return control.to(target), treatment.to(target)


def _portable(state):
    # No manual_seed and no CUDA queries, including under a CUDA-enabled build.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = VelocityUNet().float()
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


@contextmanager
def _training(model):
    modes = [(module, module.training) for module in model.modules()]
    model.train()
    try:
        yield
    finally:
        for module, mode in modes:
            module.training = mode


def squared_cost(x0, x1):
    """Detached CPU float64 norm+matmul cost, with roundoff-only clamping."""
    _images(x0); _images(x1)
    if x0.shape != x1.shape:
        raise ValueError("Equal-size source/target batches required.")
    a, b = x0.detach().flatten(1).double(), x1.detach().flatten(1).double()
    norms = a.square().sum(1)[:, None] + b.square().sum(1)[None, :]
    cost = norms - 2 * (a @ b.T)
    tolerance = 64 * torch.finfo(torch.float64).eps * max(1., norms.max().item())
    if not bool(torch.isfinite(cost).all()) or cost.min().item() < -tolerance:
        raise ArithmeticError("Nonfinite or materially negative squared distance.")
    return cost.clamp_min(0).numpy().copy()


def verify_assignment(cost, result):
    """Independently check a permutation and its primal/dual optimality proof."""
    cost = np.asarray(cost)
    if (cost.dtype != np.float64 or cost.ndim != 2 or not len(cost)
            or cost.shape[0] != cost.shape[1] or not np.isfinite(cost).all()):
        raise ValueError("Finite square float64 cost required.")
    n = len(cost)
    permutation = np.asarray(result["permutation"])
    u, v = (np.asarray(result[name], dtype=np.float64) for name in ("row_potential", "column_potential"))
    if (permutation.shape != (n,) or not np.issubdtype(permutation.dtype, np.integer)
            or not np.array_equal(np.sort(permutation), np.arange(n))
            or u.shape != (n,) or v.shape != (n,) or not np.isfinite(u).all() or not np.isfinite(v).all()):
        raise ValueError("Invalid occurrence permutation or dual potentials.")
    primal = float(cost[np.arange(n), permutation].sum())
    dual = float(u.sum() + v.sum())
    violation = float(max(0., (u[:, None] + v[None, :] - cost).max()))
    tolerance = 64 * np.finfo(np.float64).eps * n * max(1., float(np.abs(cost).max()))
    scalars = [result[k] for k in ("primal_cost", "dual_cost", "max_dual_violation")]
    if (not np.isfinite(scalars).all() or violation > tolerance
            or abs(primal - dual) > n * tolerance
            or np.abs(cost[np.arange(n), permutation] - u - v[permutation]).max() > tolerance
            or abs(float(result["primal_cost"]) - primal) > n * tolerance
            or abs(float(result["dual_cost"]) - dual) > n * tolerance
            or abs(float(result["max_dual_violation"]) - violation) > tolerance):
        raise ValueError("Assignment optimality certificate failed.")
    return {"permutation": torch.from_numpy(permutation.astype(np.int64, copy=True)),
            "primal_cost": primal, "dual_cost": dual, "max_dual_violation": violation,
            "duality_gap": primal - dual, "certificate_tolerance": tolerance}


def optimal_assignment(x0, x1):
    cost = squared_cost(x0, x1)
    solver = importlib.import_module("four_ot_assignment")
    result = solver.solve_assignment(cost.copy())
    return verify_assignment(cost, result)


def pair_batch(x0, real, variant):
    _variant(variant); _images(x0); _images(real)
    if x0.shape != real.shape:
        raise ValueError("Equal source and real occurrence counts required.")
    if variant == "otcfm":
        certificate = optimal_assignment(x0, real)
        permutation = certificate["permutation"]
        diagnostic = {k: v for k, v in certificate.items() if k != "permutation"}
    else:
        permutation = torch.arange(len(real))
        diagnostic = {}
    paired = real.detach()[permutation].clone()
    return {"real": paired, "permutation": permutation, "certificate": diagnostic,
            "pairing_cost_mean": (paired.double() - x0.detach().double()).square().flatten(1).sum(1).mean().item()}


def flow_path(x0, x1, t, *, gpu_released=False):
    device = _guard_device(x0.device, gpu_released)
    _images(x0, device); _images(x1, device); _times(t, len(x0), device)
    if x0.shape != x1.shape:
        raise ValueError("Path endpoint shapes differ.")
    weight = t[:, None, None, None]
    return (1 - weight) * x0 + weight * x1, x1 - x0


def draw_training(rng, count):
    if rng.device.type != "cpu" or type(count) is not int or count < 1:
        raise ValueError("Private CPU generator and positive count required.")
    return (torch.randn((count, 1, 28, 28), generator=rng, dtype=torch.float32, device="cpu"),
            torch.rand(count, generator=rng, dtype=torch.float32, device="cpu"))


def fixed_validation(real):
    """Exactly one full-N coupling (N=565 for the actual held-out set)."""
    _images(real)
    noise, times = draw_training(torch.Generator(device="cpu").manual_seed(44), len(real))
    values = {"validation_real": real.detach().clone(), "validation_noise": noise, "validation_t": times}
    for variant in VARIANTS:
        paired = pair_batch(noise, real, variant)
        x, target = flow_path(noise, paired["real"], times)
        values.update({f"validation_{variant}_permutation": paired["permutation"],
                       f"validation_{variant}_x": x, f"validation_{variant}_target": target})
        if variant == "otcfm":
            certificate = paired["certificate"]
    return values, certificate


def new_optimizer(model):
    return torch.optim.Adam(model.parameters(), lr=.001, betas=(.9, .999), eps=1e-8, weight_decay=0.)


def _finite_gradients(model):
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and (parameter.grad is None or not bool(torch.isfinite(parameter.grad).all())):
            raise ArithmeticError("Missing/nonfinite gradient before Adam: " + name)


def train_batch(model, optimizer, real, rng, variant, *, gpu_released=False):
    """One update; real endpoints stay CPU for detached exact assignment."""
    device = _guard_device(_device(model), gpu_released)
    _variant(variant); _images(real)
    if not bool(((real >= -1) & (real <= 1)).all()):
        raise ValueError("Real grayscale endpoints must be normalized [-1,1].")
    noise, times = draw_training(rng, len(real))
    paired = pair_batch(noise, real, variant)
    x, target = flow_path(noise, paired["real"], times)
    optimizer.zero_grad(set_to_none=True)
    with _training(model):
        prediction = model(x.to(device), times.to(device))
        _images(prediction, device)
        if prediction.shape != target.shape:
            raise ValueError("Velocity shape differs from target.")
        loss = F.mse_loss(prediction, target.to(device))
        if not bool(torch.isfinite(loss)):
            raise ArithmeticError("Nonfinite velocity objective.")
        loss.backward()
        _finite_gradients(model)
        optimizer.step()
    return {"velocity_mse": loss.item(), "pairing_cost_mean": paired["pairing_cost_mean"],
            "assignment": paired["certificate"], "noise_sha256": d._tensor_sha256(noise),
            "t_sha256": d._tensor_sha256(times), "permutation_sha256": d._tensor_sha256(paired["permutation"])}


def evaluate(model, inputs, *, chunk_size=100, gpu_released=False):
    device = _guard_device(_device(model), gpu_released)
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Positive evaluation chunk size required.")
    times = inputs["validation_t"]
    _times(times, len(times), "cpu")
    scores = {}
    with h.evaluating(model):
        for variant, key in zip(VARIANTS, CONFIG["validation_tasks"], strict=True):
            x, target = (inputs[f"validation_{variant}_{suffix}"] for suffix in ("x", "target"))
            _images(x); _images(target)
            if x.shape != target.shape or len(x) != len(times):
                raise ValueError("Fixed validation task dimensions differ.")
            total = 0.
            for start in range(0, len(x), chunk_size):
                stop = start + chunk_size
                prediction = model(x[start:stop].to(device), times[start:stop].to(device))
                _images(prediction, device)
                if prediction.shape != target[start:stop].shape:
                    raise ValueError("Validation velocity shape differs.")
                error = prediction - target[start:stop].to(device)
                total += error.double().square().sum().item()
            scores[key] = total / target.numel()
    return scores


def generate(model, noise, steps=64):
    """Portable CPU Heun64, 128 NFE per trajectory, fixed padded chunks100."""
    if _device(model).type != "cpu":
        raise RuntimeError("Portable generation requires a CPU field.")
    if type(steps) is not int or steps != 64:
        raise ValueError("The frozen sampler uses exactly64 Heun steps.")
    _images(noise)
    terminals = []
    with h.cpu_runtime(), h.evaluating(model):
        for start in range(0, len(noise), 100):
            initial = noise[start:start + 100]
            count = len(initial)
            x = torch.cat((initial, initial[:1].expand(100 - count, -1, -1, -1))).clone()
            for step in range(64):
                t = torch.full((100,), step / 64, dtype=torch.float32, device="cpu")
                t_next = torch.full((100,), (step + 1) / 64, dtype=torch.float32, device="cpu")
                k1 = model(x, t)
                _images(k1)
                k2 = model(x + k1 / 64, t_next)
                _images(k2)
                if k1.shape != x.shape or k2.shape != x.shape:
                    raise ValueError("Sampler velocity shape differs.")
                x = x + (k1 + k2) / 128
            _images(x)
            terminals.append(x[:count].clone())
        terminal = torch.cat(terminals)
        samples = (terminal.clamp(-1, 1) + 1) / 2
    return {"samples": samples, "terminal": terminal, "steps": 64, "nfe": 128}


def terminal_diagnostics(terminal):
    _images(terminal)
    overshoot = (terminal.abs() - 1).clamp_min(0)
    return {"minimum": terminal.min().item(), "maximum": terminal.max().item(),
            "outside_fraction": (terminal.abs() > 1).float().mean().item(),
            "mean_overshoot": overshoot.mean().item(), "max_overshoot": overshoot.max().item()}


def fingerprint():
    sources = {name: _sha(FOLDER / name) for name in SOURCE_NAMES}
    return {"sources_sha256": sources, "config_sha256": _digest(CONFIG),
            "source_fingerprint": _digest({"sources": sources, "config": CONFIG, "pins": PINS})}


def _input_hashes(inputs):
    return {name: d._tensor_sha256(value) for name, value in inputs.items()}


def _verify_plan(plan_sha256):
    if not isinstance(plan_sha256, str) or len(plan_sha256) != 64 or _sha(PLAN) != plan_sha256:
        raise ValueError("Main must supply the exact frozen plan SHA256.")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if (plan["variants"] != list(VARIANTS) or plan["budget"]["total_optimizer_updates"] != 4800
            or plan["budget"]["updates_per_variant"] != 2400 or plan["budget"]["batch_size"] != 100
            or plan["data"]["parent_inputs_sha256"] != PINS[str(w.c.CPU_REFERENCE / "declared_inputs.pt")]
            or "full565x565" not in plan["validation"]["ot_coupling"]):
        raise ValueError("Frozen plan contradicts the paired full565 protocol.")
    return {"path": str(PLAN), "sha256": plan_sha256}


def prepare(*, plan_sha256=None):
    """Read-only CPU provenance/data/validation preparation; no model updates."""
    w.c.verify_hashes(PINS)
    plan = None if plan_sha256 is None else _verify_plan(plan_sha256)
    ready = w.prepare()  # Frozen helper verifies the full long schedule and C8 prefix bitwise.
    inputs = {name: value[:2400].clone() if name == "batch_indices" else value.clone()
              for name, value in ready["inputs"].items()}
    if tuple(inputs["batch_indices"].shape) != (2400, 100):
        raise ValueError("Need the exact original2400 batches.")
    parent = torch.load(w.c.CPU_REFERENCE / "declared_inputs.pt", map_location="cpu", weights_only=True)
    if any(not torch.equal(inputs[name], parent[name]) for name in inputs):
        raise ValueError("C8 parent prefix/input bit verification failed.")
    values, certificate = fixed_validation(ready["validation"])
    inputs.update(values)
    source = fingerprint()
    protected = {**ready["protected"], **PINS,
                 **{str(FOLDER / name): digest for name, digest in source["sources_sha256"].items()}}
    if plan is not None:
        protected[str(PLAN)] = plan_sha256
    w.c.verify_hashes(protected)
    return {"source": source, "protected": protected, "inputs": inputs,
            "training": ready["training"], "validation": ready["validation"],
            "training_gray_sha256": d._tensor_sha256(ready["training_gray"]),
            "validation_gray_sha256": d._tensor_sha256(ready["validation_gray"]),
            "input_sha256": _input_hashes(inputs), "validation_assignment": certificate,
            "experiment_plan": plan, "manifest_sha256": PINS[str(MANIFEST)]}


def _output_scope(output):
    output = Path(output)
    if output.resolve() != OUTPUT.resolve():
        raise ValueError("Only the declared new output directory is allowed.")
    if output.exists():
        raise FileExistsError(output)


def cpu_preflight(*, plan_sha256=None):
    if torch.version.cuda is not None:
        raise RuntimeError("Use the existing CPU-only interpreter;GPU remains reserved.")
    with h.cpu_runtime():
        ready = prepare(plan_sha256=plan_sha256)
        control, treatment = new_models()
        if d._state_sha256(d.clone_state(control)) != d._state_sha256(d.clone_state(treatment)):
            raise ValueError("Paired initialization differs.")
        return {**ready["source"], "parameters_per_variant": 157585,
                "protected_hashes_verified": len(ready["protected"]), "input_sha256": ready["input_sha256"],
                "validation_assignment": ready["validation_assignment"], "experiment_plan": ready["experiment_plan"],
                "real_training_updates": 0, "GPU_operations": 0, "new_generation_banks": 0,
                "status": "CPU_READY;Main owns GPU benchmark and actual launch"}


def benchmark_cuda(*, gpu_released=False):
    """Disposable synthetic N100 updates and CPU assignment; never reads MNIST."""
    h._require_cuda_release(gpu_released)
    with h.cuda_runtime(gpu_released=True):
        models = new_models("cuda:0", gpu_released=True)
        real = torch.linspace(-1, 1, 100 * 784, dtype=torch.float32).reshape(100, 1, 28, 28)
        times, results = {}, {}
        torch.cuda.reset_peak_memory_stats()
        for variant, model in zip(VARIANTS, models, strict=True):
            ema = copy.deepcopy(model).eval().requires_grad_(False)
            optimizer, rng = new_optimizer(model), torch.Generator(device="cpu").manual_seed(43)
            measured = []
            for index in range(4):
                torch.cuda.synchronize(); start = time.perf_counter()
                result = train_batch(model, optimizer, real, rng, variant, gpu_released=True)
                w.o.update_ema(ema, model)
                torch.cuda.synchronize()
                if index:
                    measured.append(time.perf_counter() - start)
            times[variant] = measured
            results[variant] = result
        synthetic565 = torch.linspace(-1, 1, 565 * 784, dtype=torch.float32).reshape(565, 1, 28, 28)
        start = time.perf_counter(); inputs, certificate = fixed_validation(synthetic565)
        full565_seconds = time.perf_counter() - start
        torch.cuda.synchronize(); start = time.perf_counter()
        evaluate(models[0], inputs, gpu_released=True)
        torch.cuda.synchronize(); evaluation_seconds = time.perf_counter() - start
        portable = _portable(h.cpu_clone(models[0].state_dict()))
        synthetic_noise, _ = draw_training(torch.Generator(device="cpu").manual_seed(901), 100)
        start = time.perf_counter(); generate(portable, synthetic_noise)
        generation_seconds = time.perf_counter() - start
        projection = sum(sum(t) / len(t) * 2400 for t in times.values())
        return {"synthetic_batch_size": 100, "real_training_updates": 0, "actual_data_loaded": False,
                "warmup_updates_per_variant": 1, "timed_updates_per_variant": 3,
                "update_seconds": times, "last_synthetic_metrics": results,
                "projected_4800_updates_seconds": projection,
                "synthetic_full565_preparation_seconds": full565_seconds,
                "synthetic_full565_certificate": certificate,
                "evaluation_two_tasks_seconds": evaluation_seconds,
                "cpu_generation100_heun64_seconds": generation_seconds,
                "projected_total_excluding_checkpoint_io_seconds": projection + full565_seconds + 84 * evaluation_seconds + 4 * generation_seconds,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def run(authorized=False, gpu_released=False, *, plan_sha256=None, source_pins=None, output=OUTPUT):
    """Two independent2400-update runs. Only Main may explicitly release/launch."""
    if not authorized or not gpu_released:
        raise RuntimeError("Main training authorization AND GPU release are required.")
    _output_scope(output)
    if source_pins is None or set(source_pins) != set(SOURCE_NAMES):
        raise ValueError("Main must pin model/test/solver/solver-test bytes before launch.")
    if fingerprint()["sources_sha256"] != source_pins:
        raise ValueError("Launch source pins changed.")
    _verify_plan(plan_sha256)
    with h.cuda_runtime(gpu_released=True):
        ready = prepare(plan_sha256=plan_sha256)
        models = new_models("cuda:0", gpu_released=True)
        initial = [d._state_sha256(h.cpu_clone(model.state_dict())) for model in models]
        if initial[0] != initial[1]:
            raise ValueError("Paired initial weights differ.")
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        declaration = {"config": CONFIG, **ready["source"], "experiment_plan": ready["experiment_plan"],
                       "input_sha256": ready["input_sha256"], "validation_assignment": ready["validation_assignment"],
                       "initial_state_sha256": initial[0], "protected_assets_unchanged": ready["protected"],
                       "training_gray_sha256": ready["training_gray_sha256"],
                       "validation_gray_sha256": ready["validation_gray_sha256"],
                       "manifest_sha256": ready["manifest_sha256"],
                       "runtime": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                                   "dtype": "float32", "AMP": False, "TF32": False},
                       "official_test_loaded": False, "new_generation_banks": 0}
        w._write_json(output / "declaration.json", declaration)
        w._write_pt(output / "declared_inputs.pt", ready["inputs"])
        reports = {}
        for variant, model in zip(VARIANTS, models, strict=True):
            folder = output / variant
            folder.mkdir(exist_ok=False)
            ema = copy.deepcopy(model).eval().requires_grad_(False)
            optimizer, rng = new_optimizer(model), torch.Generator(device="cpu").manual_seed(43)
            report = {**copy.deepcopy(declaration), "variant": variant, "history": [], "updates": 2400,
                      "batch_size": 100, "real_image_presentations": 240000}
            raw_states, ema_states = [], []
            start = time.perf_counter()
            last = {}

            def record(step):
                if fingerprint() != ready["source"]:
                    raise ValueError("Pinned source/config changed after launch.")
                metric = {"step": step, "learning_rate": .001 if not step else w.o.learning_rate(step),
                          **last, "raw": evaluate(model, ready["inputs"], gpu_released=True),
                          "ema": evaluate(ema, ready["inputs"], gpu_released=True)}
                report["history"].append(metric)
                raw, averaged = (h.cpu_clone(m.state_dict()) for m in (model, ema))
                for bank, state in ((raw_states, raw), (ema_states, averaged)):
                    bank.append({"step": step, "state": state, "state_sha256": d._state_sha256(state)})
                w._write_pt(folder / f"checkpoint_{step:04d}.pt",
                            {"step": step, "raw_state": raw, "ema_state": averaged,
                             "optimizer": h.cpu_clone(optimizer.state_dict()), "training_rng_state": rng.get_state().clone(),
                             "metric": metric, "source": ready["source"], "experiment_plan": ready["experiment_plan"]})
                print(json.dumps({"variant": variant, **metric}), flush=True)

            record(0)
            for step, indices in enumerate(ready["inputs"]["batch_indices"], 1):
                optimizer.param_groups[0]["lr"] = w.o.learning_rate(step)
                last = train_batch(model, optimizer, ready["training"][indices], rng, variant, gpu_released=True)
                w.o.update_ema(ema, model)
                if step % 120 == 0:
                    record(step)
            torch.cuda.synchronize()
            report["training_and_checkpoints_seconds"] = time.perf_counter() - start
            banks = {}
            for kind, states in (("raw", raw_states), ("ema", ema_states)):
                bank = generate(_portable(states[-1]["state"]), ready["inputs"]["generation_noise"])
                banks[kind + "_samples"], banks[kind + "_terminal"] = bank["samples"], bank["terminal"]
                report[kind + "_samples_sha256"] = d._tensor_sha256(bank["samples"])
                report[kind + "_terminal_sha256"] = d._tensor_sha256(bank["terminal"])
                report[kind + "_terminal_diagnostics"] = terminal_diagnostics(bank["terminal"])
                w.p.save_grid(bank["samples"], folder / f"final_{kind}_all100.png",
                              f"{variant.upper()} final2400 {kind.upper()} / Heun64 128NFE / all100")
            w.c.verify_hashes(ready["protected"])
            if fingerprint() != ready["source"] or _input_hashes(ready["inputs"]) != ready["input_sha256"]:
                raise ValueError("Bound source/config/inputs changed.")
            report["final_state_sha256"] = {"raw": raw_states[-1]["state_sha256"], "ema": ema_states[-1]["state_sha256"]}
            report["total_seconds"] = time.perf_counter() - start
            w._write_json(folder / "metrics.json", report)
            w._write_pt(folder / "pilot.pt", {"report": report, "raw_checkpoints": raw_states,
                        "ema_checkpoints": ema_states, **banks, **ready["inputs"]})
            w._write_json(folder / "freeze.json", {**ready["source"], "variant": variant,
                          "pilot_sha256": _sha(folder / "pilot.pt"), "metrics_sha256": _sha(folder / "metrics.json"),
                          "final_state_sha256": report["final_state_sha256"], "experiment_plan": ready["experiment_plan"]})
            reports[variant] = report
        w.c.verify_hashes(ready["protected"])
        return {"config": CONFIG, "reports": reports, "total_optimizer_updates": 4800}


def load_generator(variant="otcfm", state_kind="raw"):
    """Only load a verified final cache; never train, seed, or query CUDA."""
    _variant(variant)
    if state_kind not in ("raw", "ema"):
        raise ValueError("Choose raw or ema;no loss-based selection.")
    folder = OUTPUT / variant
    freeze = json.loads((folder / "freeze.json").read_text(encoding="utf-8"))
    if (any(freeze[key] != value for key, value in fingerprint().items()) or freeze["variant"] != variant
            or _sha(folder / "pilot.pt") != freeze["pilot_sha256"]
            or _sha(folder / "metrics.json") != freeze["metrics_sha256"]):
        raise ValueError("Frozen source/cache changed.")
    cache = torch.load(folder / "pilot.pt", map_location="cpu", weights_only=True)
    report = cache["report"]
    w.c.verify_hashes(report["protected_assets_unchanged"])
    if (report["config"] != CONFIG or report["variant"] != variant
            or [item["step"] for item in report["history"]] != list(range(0, 2401, 120))
            or report["experiment_plan"] != freeze["experiment_plan"]):
        raise ValueError("Frozen report differs.")
    for name, digest in report["input_sha256"].items():
        if d._tensor_sha256(cache[name]) != digest:
            raise ValueError("Cached fixed input changed: " + name)
    for kind in ("raw", "ema"):
        bank = cache[kind + "_checkpoints"]
        if ([item["step"] for item in bank] != list(range(0, 2401, 120))
                or any(d._state_sha256(item["state"]) != item["state_sha256"] for item in bank)
                or bank[-1]["state_sha256"] != freeze["final_state_sha256"][kind]):
            raise ValueError("Frozen checkpoint sequence/state differs.")
        for suffix in ("samples", "terminal"):
            if d._tensor_sha256(cache[kind + "_" + suffix]) != report[kind + "_" + suffix + "_sha256"]:
                raise ValueError("Cached final bank changed.")
    return _portable(cache[state_kind + "_checkpoints"][-1]["state"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--authorized", action="store_true")
    parser.add_argument("--gpu-released", action="store_true")
    parser.add_argument("--benchmark-gpu", action="store_true")
    parser.add_argument("--plan-sha256")
    parser.add_argument("--source-pins", type=json.loads, help="JSON object:four SOURCE_NAMES mapped to frozenSHA256")
    args = parser.parse_args()
    if args.train and args.benchmark_gpu:
        parser.error("Choose training or synthetic benchmark.")
    result = (run(args.authorized, args.gpu_released, plan_sha256=args.plan_sha256, source_pins=args.source_pins)
              if args.train else benchmark_cuda(gpu_released=args.gpu_released) if args.benchmark_gpu
              else cpu_preflight(plan_sha256=args.plan_sha256))
    print(json.dumps(result, indent=2))
