"""Fresh convolutional WGAN-GP; CPU preflight by default, GPU release required.

2400 generator cycles / 12000 critic batches is a larger, different-family
budget, not the diffusion film contract. Raw grayscale fours, no binarization,
pretraining, sample selection, or image conditioning. Import has no side effects.
Recipe reference: https://arxiv.org/abs/1704.00028, Algorithm 1 (not a reproduction).
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path
import torch
from torch import nn
import diffusion as d
import pilot_fours as p
import four_optimized as o
import four_pixelcnn_cuda as c
import four_patch_transformer_cuda as h

FOLDER = d.ROOT / d.EPISODE
OUTPUT = FOLDER / "code/fours_wgan_gp_v1"
SCHEDULE = FOLDER / "code/fours_long_v1/declared_inputs.pt"
MANIFEST = FOLDER / "code/cuda_environment.json"
PLAN = FOLDER / "code/wgan_gp_plan.json"
PINS = {**c.PINS,
        str(PLAN): "05891fbe039faa56876bf1bde5620a5814ad8154bd8d46a5d2e30b54a2dba18f",
        str(SCHEDULE): "0c1c495a3b4ea1b09ac76d86c20ce075c96b4ce3565cf6ea1d34a1da4e377811",
        str(MANIFEST): "1a884123b5b4159435df5b7adf1fa85743e5793f1b0b1684b6c4f29d2fdc6f1e",
        str(FOLDER / "four_pixelcnn_cuda.py"): "b9e85efe5f11e5b14f227f8bc46ab6c6f5d5ae82e38b227360a6dea37360fbf4",
        str(FOLDER / "four_patch_transformer_cuda.py"): "87f6079e47a3298bf5f994fff871096d5654eb5f4237e08169a787dac19d5744"}
BATCH_SHA = "fc9285fbf92b1c66764ede8330d635969f89e3139d0e3721a98946cce361b41b"
CONFIG = {"experiment": "fours_wgan_gp_v1", "family": "from-scratch convolutional WGAN-GP",
          "generator": "z128-linear128x7x7-GN8-ReLU-deconv64-GN8-ReLU-deconv32-GN8-ReLU-conv1-tanh",
          "critic": "conv32-s2-LReLU.2-conv64-s2-LReLU.2-conv128-LReLU.2-linear1;no normalization",
          "initialization": "CPU42 normal(0,.02) conv/linear;zero bias;GN weight1 bias0",
          "data": "original unfiltered 5277/565 digit4 split;grayscale normalized [-1,1]",
          "latent_dim": 128, "generator_cycles": 2400, "critic_steps_per_cycle": 5,
          "critic_updates": 12000, "batch_size": 100, "checkpoint_every": 120,
          "gradient_penalty": 10., "gradient_norm_sqrt_epsilon": 1e-12,
          "optimizer": "Adam", "learning_rate": 1e-4, "betas": [0., .9], "adam_epsilon": 1e-8,
          "weight_decay": 0., "gradient_clipping": False, "ema_decay": .995,
          "training_noise": "private CPU generator43:each critic zD then alpha;then generator zG",
          "batch_schedule_sha256": BATCH_SHA, "generation_noise": "stored730041 first128 flattened coordinates",
          "selection": "fixed final2400 raw+EMA;all100/no filtering", "threads": 4,
          "runtime": "torch2.11.0+cu128 deterministic CUDA float32;CPU portable generation",
          "amp": False, "tf32": False, "budget_note": "12000D+2400G;not matched to old2400 diffusion updates",
          "metrics_note": "critic scores/GP diagnostics are not likelihood, accuracy, or a true Wasserstein distance"}


def _images(value, device):
    return c.validate_images(value, torch.device(device))


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(128, 128 * 7 * 7)
        self.net = nn.Sequential(nn.GroupNorm(8, 128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.GroupNorm(8, 32), nn.ReLU(),
            nn.Conv2d(32, 1, 3, padding=1), nn.Tanh())

    def forward(self, z):
        if (z.dtype != torch.float32 or z.device != self.linear.weight.device
                or z.ndim != 2 or z.shape[1] != 128 or not len(z) or not bool(torch.isfinite(z).all())):
            raise ValueError("Expected finite same-device float32 N x128 latent.")
        return self.net(self.linear(z).reshape(-1, 128, 7, 7))

    def generate(self, noise):
        return generate(self, noise)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.LeakyReLU(.2),
            nn.Conv2d(32, 64, 4, 2, 1), nn.LeakyReLU(.2),
            nn.Conv2d(64, 128, 3, padding=1), nn.LeakyReLU(.2), nn.Flatten(), nn.Linear(6272, 1))

    def forward(self, images):
        return self.net(_images(images, self.net[0].weight.device)).flatten()


def _initialize(module):
    if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0., .02)
        if module.bias is not None: nn.init.zeros_(module.bias)
    elif isinstance(module, nn.GroupNorm):
        nn.init.ones_(module.weight); nn.init.zeros_(module.bias)


def new_models(device="cpu", *, gpu_released=False):
    """Seed42 CPU initialization, preserving CPU and all available CUDA RNGs."""
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"): raise ValueError("CPU or CUDA required.")
    if not gpu_released and (target.type == "cuda" or torch.version.cuda is not None):
        raise RuntimeError("GPU is reserved; use original CPU-only interpreter for CPU preflight.")
    if torch.version.cuda is not None: c._require_cublas_environment()
    with h.isolated_rng(42), torch.device("cpu"):
        generator, critic = Generator(), Critic()
        generator.apply(_initialize); critic.apply(_initialize)
    return generator.to(target), critic.to(target)


@contextmanager
def _modes(generator, critic, generator_training, critic_training):
    modes = [(module, module.training) for root in (generator, critic) for module in root.modules()]
    generator.train(generator_training); critic.train(critic_training)
    try: yield
    finally:
        for module, mode in modes: module.training = mode


def gradient_penalty(critic, real, fake, alpha):
    """Detached interpolation; second-order parameter gradient remains live."""
    _images(real, real.device); _images(fake, real.device)
    if (fake.shape != real.shape or alpha.shape != (len(real), 1, 1, 1)
            or alpha.dtype != torch.float32 or alpha.device != real.device
            or not bool(torch.isfinite(alpha).all()) or not bool(((alpha >= 0) & (alpha <= 1)).all())):
        raise ValueError("Invalid interpolation tensors.")
    interpolated = (alpha * real.detach() + (1 - alpha) * fake.detach()).detach().requires_grad_(True)
    scores = critic(interpolated)
    gradient, = torch.autograd.grad(scores.sum(), interpolated, create_graph=True)
    norms = (gradient.flatten(1).square().sum(1) + 1e-12).sqrt()
    return (norms - 1).square().mean(), norms


def _draw_noise(rng, batch_size, device):
    if rng.device.type != "cpu": raise ValueError("Private CPU RNG required.")
    return torch.randn((batch_size, 128), generator=rng, dtype=torch.float32).to(device)


def _finite_gradients(model):
    """Every trainable parameter participates; zero gradients are valid."""
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and (parameter.grad is None or not bool(torch.isfinite(parameter.grad).all())):
            raise ArithmeticError("Missing/nonfinite gradient before Adam: " + name)


def train_critic(generator, critic, optimizer, real, rng):
    """One critic-only Adam update; no generator gradients or state changes."""
    _images(real, next(critic.parameters()).device)
    generator.zero_grad(set_to_none=True); optimizer.zero_grad(set_to_none=True)
    with _modes(generator, critic, False, True):
        z = _draw_noise(rng, len(real), real.device)
        alpha = torch.rand((len(real), 1, 1, 1), generator=rng, dtype=torch.float32).to(real.device)
        with torch.no_grad(): fake = generator(z)
        real_score, fake_score = critic(real), critic(fake.detach())
        penalty, norms = gradient_penalty(critic, real, fake, alpha)
        loss = fake_score.mean() - real_score.mean() + 10 * penalty
        if not bool(torch.isfinite(loss)): raise ArithmeticError("Nonfinite critic objective.")
        loss.backward(); _finite_gradients(critic); optimizer.step()
    return {"critic_loss": loss.item(), "real_score": real_score.mean().item(),
            "fake_score": fake_score.mean().item(), "gradient_penalty": penalty.item(),
            "gradient_norm_mean": norms.mean().item()}


def train_generator(generator, critic, optimizer, rng, batch_size=100):
    """One generator-only update; critic parameter flags/modes restored exactly."""
    optimizer.zero_grad(set_to_none=True); critic.zero_grad(set_to_none=True)
    flags = [(parameter, parameter.requires_grad) for parameter in critic.parameters()]
    try:
        for parameter, _ in flags: parameter.requires_grad_(False)
        with _modes(generator, critic, True, False):
            fake = generator(_draw_noise(rng, batch_size, next(generator.parameters()).device))
            loss = -critic(fake).mean()
            if not bool(torch.isfinite(loss)): raise ArithmeticError("Nonfinite generator objective.")
            loss.backward(); _finite_gradients(generator); optimizer.step()
        return {"generator_loss": loss.item()}
    finally:
        for parameter, flag in flags: parameter.requires_grad_(flag)


def generate(generator, noise):
    """CPU decode of passed Gaussian coordinates only; no new random draws."""
    _images(noise, "cpu")
    if next(generator.parameters()).device.type != "cpu": raise ValueError("Portable generation is CPU only.")
    z = noise.flatten(1)[:, :128].contiguous()
    with h.evaluating(generator): return (generator(z) + 1) / 2


def fingerprint():
    sources = {name: p.file_sha256(Path(module.__file__)) for name, module in
               (("diffusion", d), ("pilot_fours", p), ("four_optimized", o),
                ("four_pixelcnn_cuda", c), ("four_patch_transformer_cuda", h))}
    sources["candidate"] = p.file_sha256(Path(__file__))
    return {"sources_sha256": sources,
            "config_sha256": hashlib.sha256(d._json_bytes(CONFIG)).hexdigest(),
            "source_fingerprint": hashlib.sha256(d._json_bytes({"sources": sources, "config": CONFIG, "pins": PINS})).hexdigest()}


def validate_schedule(batches):
    if (batches.dtype != torch.long or batches.device.type != "cpu" or tuple(batches.shape) != (12000, 100)
            or d._tensor_sha256(batches) != BATCH_SHA): raise ValueError("Frozen 12000-batch tensor changed.")
    flat = batches.flatten(); passes, remainder = divmod(flat.numel(), 5277)
    complete = flat[:passes * 5277].reshape(passes, 5277)
    if not torch.equal(complete.sort(1).values, torch.arange(5277).expand_as(complete)):
        raise ValueError("Schedule does not contain uninterrupted complete passes.")
    tail = flat[passes * 5277:]
    if (not bool(((flat >= 0) & (flat < 5277)).all()) or len(tail.unique()) != remainder):
        raise ValueError("Invalid partial pass.")
    return {"complete_passes": passes, "remaining_images": remainder,
            "real_image_presentations": flat.numel()}


def prepare():
    """Read stored tensors and original train archive once; never regenerate RNG."""
    c.verify_hashes(PINS)
    reference = torch.load(c.CPU_REFERENCE / "pilot.pt", map_location="cpu", weights_only=True)
    report = reference["report"]
    if report["config"] != c.parent.CONFIG: raise ValueError("Parent configuration changed.")
    protected = {**report["protected_assets_unchanged"], **PINS}
    for name, digest in report["sources_sha256"].items():
        path = FOLDER / ("four_pixelcnn.py" if name == "candidate" else name + ".py")
        protected[str(path)] = digest
    c.verify_hashes(protected)
    parent = torch.load(c.CPU_REFERENCE / "declared_inputs.pt", map_location="cpu", weights_only=True)
    for name, value in parent.items():
        if d._tensor_sha256(value) != report[name + "_sha256"]: raise ValueError("Parent tensor changed:" + name)
    stored = torch.load(SCHEDULE, map_location="cpu", weights_only=True)
    inputs = {name: stored[name] for name in ("training_ids", "validation_ids", "batch_indices", "generation_noise")}
    schedule_validation = validate_schedule(inputs["batch_indices"])
    for name in ("training_ids", "validation_ids", "generation_noise"):
        if not torch.equal(inputs[name], parent[name]): raise ValueError("Long/parent declared inputs differ.")
    if not torch.equal(inputs["batch_indices"][:2400], parent["batch_indices"]): raise ValueError("Batch prefix changed.")
    train_ids, val_ids = inputs["training_ids"], inputs["validation_ids"]
    ids = torch.cat((train_ids, val_ids))
    if (train_ids.dtype != torch.long or val_ids.dtype != torch.long or tuple(train_ids.shape) != (5277,)
            or tuple(val_ids.shape) != (565,) or len(ids.unique()) != 5842
            or not bool(((ids >= 0) & (ids < 60000)).all())): raise ValueError("Invalid original four split.")
    clean, labels = d.load_mnist(d.ROOT, "train")
    if not bool((labels[ids] == 4).all()): raise ValueError("Non-four training/validation image.")
    for name, selected in (("training_binary", train_ids), ("validation_binary", val_ids)):
        if not torch.equal(parent[name], (clean[selected] >= .5).float()): raise ValueError("Original archive mismatch.")
    noise = _images(inputs["generation_noise"], "cpu")
    if len(noise) != 100 or not torch.equal(reference["generation_noise"], noise): raise ValueError("Known100 noise mismatch.")
    for path in (Path(__file__), FOLDER / "test_four_wgan_gp.py"):
        protected[str(path)] = p.file_sha256(path)
    return {"source": fingerprint(), "protected": protected, "inputs": inputs,
            "experiment_plan": {"path": str(PLAN), "sha256": PINS[str(PLAN)]},
            "schedule_validation": schedule_validation,
            "training_gray": clean[train_ids].clone(), "validation_gray": clean[val_ids].clone(),
            "training": clean[train_ids] * 2 - 1, "validation": clean[val_ids] * 2 - 1}


def _write_json(path, value):
    with path.open("x", encoding="utf-8") as stream: json.dump(value, stream, indent=2, allow_nan=False)


def _write_pt(path, value):
    with path.open("xb") as stream: torch.save(value, stream)


def _output_scope(output):
    if Path(output).resolve() != OUTPUT.resolve(): raise ValueError("Only the declared new output directory is allowed.")
    if Path(output).exists(): raise FileExistsError(output)


def _optimizers(generator, critic):
    kwargs = dict(lr=1e-4, betas=(0., .9), eps=1e-8, weight_decay=0.)
    return torch.optim.Adam(generator.parameters(), **kwargs), torch.optim.Adam(critic.parameters(), **kwargs)


def evaluate(generator, critic, validation, noise):
    """Fixed held-out critic diagnostic, not density/semantic quality measurement."""
    with _modes(generator, critic, False, False), torch.inference_mode():
        real = torch.cat([critic(validation[i:i + 100]) for i in range(0, len(validation), 100)]).mean().item()
        fake = critic(generator(noise.flatten(1)[:, :128].to(validation.device))).mean().item()
    return {"validation_real_critic_mean": real, "known100_fake_critic_mean": fake, "critic_mean_difference": real - fake}


def cpu_preflight():
    if torch.version.cuda is not None: raise RuntimeError("CPU preflight requires original CPU-only interpreter.")
    with h.cpu_runtime():
        ready = prepare(); generator, critic = new_models()
        c.verify_hashes(ready["protected"])
        return {**ready["source"], "generator_parameters": sum(x.numel() for x in generator.parameters()),
                "critic_parameters": sum(x.numel() for x in critic.parameters()),
                "protected_hashes_verified": len(ready["protected"]), "batch_schedule_sha256": BATCH_SHA,
                "experiment_plan": ready["experiment_plan"], "schedule_validation": ready["schedule_validation"],
                "status": "CPU_PREFLIGHT_ONLY;GPU benchmark/release and real training approval pending",
                "real_training_updates": 0, "GPU_operations": 0}


def benchmark_cuda(*, gpu_released=False):
    if not gpu_released: raise RuntimeError("GPU release is required before any GPU benchmark.")
    runtime = c.configure_cuda(); generator, critic = new_models("cuda:0", gpu_released=True)
    opt_g, opt_d = _optimizers(generator, critic); rng = torch.Generator().manual_seed(43)
    ema = copy.deepcopy(generator).eval().requires_grad_(False)
    real = torch.linspace(-1, 1, 100 * 784).reshape(100, 1, 28, 28).to("cuda:0")
    torch.cuda.reset_peak_memory_stats(); times = []
    for index in range(4):
        torch.cuda.synchronize(); start = time.perf_counter()
        for _ in range(5): train_critic(generator, critic, opt_d, real, rng)
        train_generator(generator, critic, opt_g, rng); o.update_ema(ema, generator)
        torch.cuda.synchronize()
        if index: times.append(time.perf_counter() - start)
    return {"runtime": runtime, "warmup_cycles": 1, "timed_cycles": 3, "cycle_seconds": times,
            "mean_cycle_seconds": sum(times) / 3, "projected_2400_cycles_seconds": sum(times) * 800,
            "forecast_excludes_21_checkpoint_IO_and_42_evaluations_and_CPU_sampling": True,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "real_training_updates": 0}


def run(authorized=False, gpu_released=False, *, output=OUTPUT):
    if not authorized or not gpu_released: raise RuntimeError("Main training authorization AND GPU release are required.")
    _output_scope(output); runtime = c.configure_cuda(); ready = prepare()
    generator, critic = new_models("cuda:0", gpu_released=True)
    ema = copy.deepcopy(generator).eval().requires_grad_(False)
    opt_g, opt_d = _optimizers(generator, critic); rng = torch.Generator().manual_seed(43)
    training, validation = ready["training"].to("cuda:0"), ready["validation"].to("cuda:0")
    batches = ready["inputs"]["batch_indices"].to("cuda:0")
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    report = {"config": CONFIG, **ready["source"], "runtime": runtime,
              "experiment_plan": ready["experiment_plan"], "schedule_validation": ready["schedule_validation"],
              "protected_assets_unchanged": ready["protected"], "manifest_sha256": PINS[str(MANIFEST)],
              "parameter_counts": {"generator": sum(x.numel() for x in generator.parameters()),
                                   "critic": sum(x.numel() for x in critic.parameters())},
              "input_sha256": {name: d._tensor_sha256(value) for name, value in ready["inputs"].items()},
              "training_gray_sha256": d._tensor_sha256(ready["training_gray"]),
              "validation_gray_sha256": d._tensor_sha256(ready["validation_gray"]), "history": []}
    _write_json(output / "declaration.json", report)
    _write_pt(output / "declared_inputs.pt", ready["inputs"])
    raw_states, ema_states, critic_states = [], [], []
    start = time.perf_counter(); last = {}

    def record(step):
        metric = {"step": step, "critic_updates": step * 5, **last,
                  "raw": evaluate(generator, critic, validation, ready["inputs"]["generation_noise"]),
                  "ema": evaluate(ema, critic, validation, ready["inputs"]["generation_noise"])}
        report["history"].append(metric)
        raw, averaged, disc = (d.clone_state(model) for model in (generator, ema, critic))
        for bank, state in ((raw_states, raw), (ema_states, averaged), (critic_states, disc)):
            bank.append({"step": step, "state": state, "state_sha256": d._state_sha256(state)})
        snapshot = {"step": step, "critic_updates": step * 5, "raw_state": raw, "ema_state": averaged,
                    "critic_state": disc, "generator_optimizer": h.cpu_clone(opt_g.state_dict()),
                    "critic_optimizer": h.cpu_clone(opt_d.state_dict()), "training_rng_state": rng.get_state().clone(),
                    "source": ready["source"], "metric": metric}
        _write_pt(output / f"checkpoint_{step:04d}.pt", snapshot)
        _write_json(output / f"metrics_{step:04d}.json", metric)
        print(json.dumps(metric), flush=True)

    record(0)
    for step in range(1, 2401):
        values = [train_critic(generator, critic, opt_d, training[batches[(step - 1) * 5 + index]], rng)
                  for index in range(5)]
        last = {key: sum(value[key] for value in values) / 5 for key in values[0]}
        last.update(train_generator(generator, critic, opt_g, rng)); o.update_ema(ema, generator)
        if step % 120 == 0: record(step)
    torch.cuda.synchronize(); report["training_and_checkpoints_seconds"] = time.perf_counter() - start
    banks = {}
    # Portable CPU construction/loading does not seed or query CUDA.
    with h.cpu_runtime():
        for kind, states in (("raw", raw_states), ("ema", ema_states)):
            model = _portable(states[-1]["state"])
            samples = generate(model, ready["inputs"]["generation_noise"])
            banks[kind + "_samples"] = samples
            report[kind + "_samples_sha256"] = d._tensor_sha256(samples)
            report[kind + "_nearest_training"] = p.nearest_training(samples, ready["training_gray"])
            p.save_grid(samples, output / f"final_{kind}_all100.png", f"WGAN-GP final2400 {kind.upper()} /12000 critic updates")
    c.verify_hashes(ready["protected"])
    report["final_state_sha256"] = {"raw": raw_states[-1]["state_sha256"], "ema": ema_states[-1]["state_sha256"],
                                    "critic": critic_states[-1]["state_sha256"]}
    _write_json(output / "metrics.json", report)
    _write_pt(output / "pilot.pt", {"report": report, "raw_checkpoints": raw_states, "ema_checkpoints": ema_states,
              "critic_checkpoints": critic_states, **banks, **ready["inputs"]})
    _write_json(output / "freeze.json", {**ready["source"], "pilot_sha256": p.file_sha256(output / "pilot.pt"),
                "metrics_sha256": p.file_sha256(output / "metrics.json"), "final_state_sha256": report["final_state_sha256"]})
    return report


def _portable(state):
    # Loading overwrites every tensor; CPU-only fork avoids resetting/querying CUDA RNG.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"): model = Generator()
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def load_generator(state_kind="raw"):
    if state_kind not in ("raw", "ema"): raise ValueError("Choose raw or ema.")
    freeze = json.loads((OUTPUT / "freeze.json").read_text(encoding="utf-8"))
    if any(freeze[key] != value for key, value in fingerprint().items()): raise ValueError("Candidate source/config changed.")
    if (p.file_sha256(OUTPUT / "pilot.pt") != freeze["pilot_sha256"]
            or p.file_sha256(OUTPUT / "metrics.json") != freeze["metrics_sha256"]): raise ValueError("Final cache changed.")
    cache = torch.load(OUTPUT / "pilot.pt", map_location="cpu", weights_only=True); report = cache["report"]
    c.verify_hashes(report["protected_assets_unchanged"])
    if report["config"] != CONFIG or len(report["history"]) != 21: raise ValueError("Invalid final report.")
    for kind in ("raw", "ema", "critic"):
        bank = cache[kind + "_checkpoints"]
        if ([item["step"] for item in bank] != list(range(0, 2401, 120))
                or any(d._state_sha256(item["state"]) != item["state_sha256"] for item in bank)
                or bank[-1]["state_sha256"] != freeze["final_state_sha256"][kind]):
            raise ValueError("Checkpoint sequence/state changed.")
    validate_schedule(cache["batch_indices"])
    for name in ("training_ids", "validation_ids", "generation_noise", "batch_indices"):
        if d._tensor_sha256(cache[name]) != report["input_sha256"][name]: raise ValueError("Cached inputs changed.")
    for kind in ("raw", "ema"):
        if d._tensor_sha256(cache[kind + "_samples"]) != report[kind + "_samples_sha256"]: raise ValueError("Cached samples changed.")
    return _portable(cache[state_kind + "_checkpoints"][-1]["state"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--train", action="store_true")
    parser.add_argument("--authorized", action="store_true"); parser.add_argument("--gpu-released", action="store_true")
    parser.add_argument("--benchmark-gpu", action="store_true"); args = parser.parse_args()
    result = (run(args.authorized, args.gpu_released) if args.train else
              benchmark_cuda(gpu_released=args.gpu_released) if args.benchmark_gpu else cpu_preflight())
    print(json.dumps(result, indent=2))
