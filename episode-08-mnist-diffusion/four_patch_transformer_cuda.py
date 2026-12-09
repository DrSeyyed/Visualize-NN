"""Lossless binary 2x2 patch autoregression; CPU preflight is the default.

Educational adaptation of https://proceedings.mlr.press/v119/chen20s.html and
https://arxiv.org/abs/1706.03762, not a reproduction or a novelty claim. Each
28x28 image becomes 196 exact TL/TR/BL/BR bit codes, with no learned codec.
Imports do not read artifacts or draw random numbers. CUDA work requires an
explicit release argument; real training additionally requires authorization.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

FOLDER = Path(__file__).absolute().parent
OUTPUT = FOLDER / "code/fours_patch_transformer_cuda_v1"
PARENT = FOLDER / "code/fours_pixelcnn_v1"
PARENT_INPUT_SHA = "65382313e4d0f439d9ca0eba737505fda461e930986811d9e4f1813959d32ad5"
PARENT_PILOT_SHA = "9f0639998f0e83d199226482e8add769679a1d31fa43f9afc4085f3fb0bffacb"
CUDA_MANIFEST_SHA = "1a884123b5b4159435df5b7adf1fa85743e5793f1b0b1684b6c4f29d2fdc6f1e"
PINS = {
    "four_pixelcnn": "3f4a24da237089c06a69a1aea8c25a5b28cf63f0fbc80888a1d8abe14585e88b",
    "diffusion": "fbd572f103c52315c2df5b03520d194aeec1da24de90f68be5b20510810a0a1d",
    "pilot_fours": "713bfbc1d9c39ed7402610d6f28f87b0e296f4b7f59806228596fc8fcbdd8ac8",
    "four_optimized": "8e5c8b5eba4eea69c951d61d41a65da26d4b8113db8459266bdc091bcdb49e85",
    "four_residual": "088c433f17346d3093c210f0e1784fbae1ce33e542622c5c94a07643ad2ebe95",
    "four_global_mlp": "bf609b5c60c42b90a4a2cfd9db2b95720ab8f3bdb4b19c35c94cbbb68e0fb6fd",
}
BOS, LENGTH, CATEGORIES = 16, 196, 16
INPUT_NAMES = ("training_ids", "validation_ids", "batch_indices", "generation_noise",
               "training_binary", "validation_binary")
CONFIG = {
    "experiment": "fours_patch_transformer_cuda_v1", "architecture": "causal_pre_LN_Transformer",
    "representation": "clean>=0.5;lossless2x2;TL/TR/BL/BR weights1/2/4/8;raster14x14",
    "sequence_length": 196, "input_vocabulary": 17, "output_categories": 16, "bos": 16,
    "width": 128, "heads": 4, "blocks": 4, "feedforward": 512, "activation": "GELU",
    "dropout": .1, "positions": "learned196", "normalization": "per-token LayerNorm only",
    "initialization": "Linear/Embedding N(0,.02),bias0,LayerNorm1/0", "initialization_seed": 42,
    "dropout_seed": 43, "optimizer": "AdamW", "betas": [.9, .95], "epsilon": 1e-8,
    "weight_decay_ndim_ge_2": .01, "weight_decay_other": 0., "gradient_norm_clip": 1.,
    "learning_rate": "linear warmup1..100 to3e-4;hold through1200;cosine to3e-6 at2400",
    "ema_decay": .995, "updates": 2400, "batch_size": 100, "checkpoint_every": 120,
    "training_count": 5277, "validation_count": 565, "generation_seed": 730041,
    "generation_count": 100, "temperature": 1., "sampling": "first196 saved Gaussian values;float64 normalCDF/categorical inverseCDF",
    "loss": "mean categorical CE/patch;exact normalized binary density;not accuracy",
    "training_device": "cuda", "training_torch": "2.11.0+cu128", "generation_device": "cpu",
    "dtype": "float32", "AMP": False, "TF32": False, "deterministic_algorithms": True,
    "SDPA": "MATH", "cublas_workspace_config": ":4096:8", "cpu_threads": 4,
    "pretrained_weights": False, "learned_decoder": False,
}


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _all_cuda_devices() -> list[int]:
    # The CPU build must not query/initialize a reserved CUDA runtime.
    return [] if torch.version.cuda is None else list(range(torch.cuda.device_count()))


@contextmanager
def isolated_rng(seed: int | None = None):
    """Protect CPU AND every available CUDA device from manual_seed's effects."""
    with torch.random.fork_rng(devices=_all_cuda_devices()):
        if seed is not None:
            torch.manual_seed(seed)
        yield


@contextmanager
def evaluating(model: nn.Module):
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.inference_mode():
            yield
    finally:
        for module, mode in modes:
            module.training = mode


def _images(images: torch.Tensor) -> torch.Tensor:
    if (not isinstance(images, torch.Tensor) or images.device.type != "cpu"
            or images.dtype != torch.float32 or images.ndim != 4 or len(images) == 0
            or tuple(images.shape[1:]) != (1, 28, 28) or not bool(torch.isfinite(images).all())):
        raise ValueError("Expected finite nonempty float32 CPU (N,1,28,28).")
    return images


def _codes(codes: torch.Tensor, *, complete: bool = True) -> torch.Tensor:
    if (not isinstance(codes, torch.Tensor) or codes.dtype != torch.long or codes.ndim != 2
            or len(codes) == 0 or not 1 <= codes.shape[1] <= LENGTH
            or (complete and codes.shape[1] != LENGTH)
            or not bool(((codes >= 0) & (codes < CATEGORIES)).all())):
        raise ValueError("Expected nonempty long (N,196) patch codes in 0..15.")
    return codes


def images_to_codes(images: torch.Tensor) -> torch.Tensor:
    """Threshold once, then encode exact TL=1,TR=2,BL=4,BR=8 bits."""
    images = _images(images)
    if not bool(((images >= 0) & (images <= 1)).all()):
        raise ValueError("Clean pixels must lie in [0,1].")
    pixels = (images[:, 0] >= .5).long()
    codes = (pixels[:, 0::2, 0::2] + 2 * pixels[:, 0::2, 1::2]
             + 4 * pixels[:, 1::2, 0::2] + 8 * pixels[:, 1::2, 1::2])
    return codes.flatten(1)


def codes_to_images(codes: torch.Tensor) -> torch.Tensor:
    codes = _codes(codes)
    bits = ((codes.unsqueeze(-1) >> torch.arange(4, device=codes.device)) & 1).float()
    return bits.reshape(-1, 14, 14, 2, 2).permute(0, 1, 3, 2, 4).reshape(-1, 1, 28, 28)


def teacher_inputs(codes: torch.Tensor) -> torch.Tensor:
    codes = _codes(codes, complete=False)
    return torch.cat((torch.full_like(codes[:, :1], BOS), codes[:, :-1]), dim=1)


class CausalAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(128, 384)
        self.projection = nn.Linear(128, 128)
        self.residual_dropout = nn.Dropout(.1)

    def forward(self, hidden: torch.Tensor, cache: tuple | None = None, *, incremental=False):
        batch, length, _ = hidden.shape
        q, k, v = self.qkv(hidden).reshape(batch, length, 3, 4, 32).permute(2, 0, 3, 1, 4).unbind(0)
        if cache is not None:
            k, v = torch.cat((cache[0], k), dim=2), torch.cat((cache[1], v), dim=2)
        # A single query sees precisely the cached past plus current CONDITION.
        # is_causal=True would incorrectly align that query with only key zero.
        with sdpa_kernel(SDPBackend.MATH):
            attended = F.scaled_dot_product_attention(q, k, v, dropout_p=.1 if self.training else 0.,
                                                     is_causal=not incremental)
        result = self.residual_dropout(self.projection(attended.transpose(1, 2).reshape(batch, length, 128)))
        return result, (k, v)


class CausalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(128)
        self.attention = CausalAttention()
        self.norm2 = nn.LayerNorm(128)
        self.feedforward = nn.Sequential(nn.Linear(128, 512), nn.GELU(), nn.Dropout(.1),
                                         nn.Linear(512, 128), nn.Dropout(.1))

    def forward(self, hidden, cache=None, *, incremental=False):
        attention, updated = self.attention(self.norm1(hidden), cache, incremental=incremental)
        hidden = hidden + attention
        return hidden + self.feedforward(self.norm2(hidden)), updated


class PatchTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(17, 128)
        self.position_embedding = nn.Embedding(196, 128)
        self.embedding_dropout = nn.Dropout(.1)
        self.blocks = nn.ModuleList([CausalBlock() for _ in range(4)])
        self.final_norm = nn.LayerNorm(128)
        self.head = nn.Linear(128, 16)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0., std=.02)
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward_inputs(self, conditions: torch.Tensor) -> torch.Tensor:
        if (conditions.dtype != torch.long or conditions.ndim != 2 or len(conditions) == 0
                or not 1 <= conditions.shape[1] <= LENGTH
                or not bool((conditions[:, 0] == BOS).all())
                or not bool(((conditions[:, 1:] >= 0) & (conditions[:, 1:] < 16)).all())):
            raise ValueError("Conditions must be [BOS,codes[:-1]], with at most196 positions.")
        positions = torch.arange(conditions.shape[1], device=conditions.device)
        hidden = self.embedding_dropout(self.token_embedding(conditions) + self.position_embedding(positions))
        for block in self.blocks:
            hidden, _ = block(hidden)
        return self.head(self.final_norm(hidden))

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """Teacher-forced logits for EVERY target, including the first/last."""
        return self.forward_inputs(teacher_inputs(codes))

    def generate(self, initial_noise: torch.Tensor) -> dict:
        return generate(self, initial_noise)


def new_model() -> PatchTransformer:
    with isolated_rng(42):
        return PatchTransformer().cpu().float()


_new_model = new_model


class KVCache:
    """Per-call CPU inference cache; never stored in the model or reused."""
    def __init__(self, model: PatchTransformer, batch: int):
        if model.training or any(m.training for m in model.modules()):
            raise ValueError("KV inference requires all modules in evaluation mode.")
        if any(t.device.type != "cpu" or t.dtype != torch.float32 for t in model.parameters()):
            raise ValueError("Portable KV inference is float32 CPU only.")
        if type(batch) is not int or batch < 1:
            raise ValueError("A nonempty batch is required.")
        self.model, self.batch, self.position = model, batch, 0
        self.layers: list[Any] = [None] * 4

    def step(self, condition: torch.Tensor) -> torch.Tensor:
        if (condition.dtype != torch.long or condition.device.type != "cpu"
                or condition.shape != (self.batch,) or self.position >= LENGTH
                or not bool((condition == BOS).all() if self.position == 0
                            else ((condition >= 0) & (condition < 16)).all())):
            raise ValueError("Expected BOS first, then one previous code per batch item.")
        hidden = self.model.embedding_dropout(self.model.token_embedding(condition[:, None])
                 + self.model.position_embedding.weight[self.position][None, None, :])
        for index, block in enumerate(self.model.blocks):
            hidden, self.layers[index] = block(hidden, self.layers[index], incremental=True)
        self.position += 1
        return self.model.head(self.model.final_norm(hidden))[:, 0]


def cached_teacher_logits(model: PatchTransformer, codes: torch.Tensor) -> torch.Tensor:
    codes = _codes(codes)
    if codes.device.type != "cpu":
        raise ValueError("CPU codes required.")
    with evaluating(model):
        cache = KVCache(model, len(codes))
        conditions = teacher_inputs(codes)
        return torch.stack([cache.step(conditions[:, position]) for position in range(LENGTH)], dim=1)


def noise_to_uniforms(initial_noise: torch.Tensor) -> torch.Tensor:
    noise = _images(initial_noise).flatten(1)[:, :LENGTH].double()
    uniforms = .5 * (1 + torch.erf(noise / math.sqrt(2)))
    return torch.minimum(uniforms, torch.nextafter(torch.ones_like(uniforms), torch.zeros_like(uniforms)))


def categorical_quantile(probabilities: torch.Tensor, uniforms: torch.Tensor) -> torch.Tensor:
    if (probabilities.device.type != "cpu" or uniforms.device.type != "cpu"
            or probabilities.dtype != torch.float64 or uniforms.dtype != torch.float64
            or probabilities.shape[:-1] != uniforms.shape or probabilities.shape[-1] != 16
            or not bool(torch.isfinite(probabilities).all()) or not bool(torch.isfinite(uniforms).all())
            or not bool(((probabilities >= 0) & (probabilities <= 1)).all())
            or not bool(((uniforms >= 0) & (uniforms <= 1)).all())
            or not bool(torch.allclose(probabilities.sum(-1), torch.ones_like(uniforms), atol=1e-12, rtol=0))):
        raise ValueError("Expected normalized16-way float64 CPU probabilities and aligned uniforms in[0,1].")
    cdf = probabilities.cumsum(-1)
    # Normalize accumulated roundoff too: trailing zero-mass categories must
    # remain unreachable even at nextafter(1,0).
    cdf = (cdf / cdf[..., -1:]).clamp(max=1.)
    cdf[..., -1] = 1.
    clipped = torch.minimum(uniforms, torch.nextafter(torch.ones_like(uniforms), torch.zeros_like(uniforms)))
    return (clipped[..., None] >= cdf).sum(-1)


def generate(model: PatchTransformer, initial_noise: torch.Tensor) -> dict:
    uniforms = noise_to_uniforms(initial_noise)
    codes = torch.empty((len(uniforms), LENGTH), dtype=torch.long)
    logits = torch.empty((len(uniforms), LENGTH, 16), dtype=torch.float32)
    with evaluating(model):
        cache = KVCache(model, len(uniforms))
        condition = torch.full((len(uniforms),), BOS, dtype=torch.long)
        for position in range(LENGTH):
            logits[:, position] = cache.step(condition)
            condition = categorical_quantile(logits[:, position].double().softmax(-1), uniforms[:, position])
            codes[:, position] = condition
    return {"samples": codes_to_images(codes), "codes": codes, "code_grids": codes.reshape(-1, 14, 14),
            "uniforms": uniforms, "cached_logits": logits}


def verify_full_replay(model: PatchTransformer, generated: dict) -> dict:
    codes = _codes(generated["codes"])
    if not torch.equal(codes_to_images(codes), generated["samples"]):
        raise ValueError("Saved images do not decode exactly from retained codes.")
    with evaluating(model):
        logits = model(codes)
        replay = categorical_quantile(logits.double().softmax(-1), generated["uniforms"])
    return {"differing_decisions": int((replay != codes).sum()), "decisions": codes.numel(),
            "max_abs_cached_full_logits": float((logits - generated["cached_logits"]).abs().max()),
            "teacher": "[BOS,actual_generated_codes[:-1]];all196;temperature1"}


def verify_hashes(hashes: dict) -> None:
    for path, expected in hashes.items():
        if file_sha256(Path(path)) != expected:
            raise ValueError(f"Protected input changed: {path}")


def _parent_cache() -> dict:
    verify_hashes({str(PARENT / "declared_inputs.pt"): PARENT_INPUT_SHA,
                   str(PARENT / "pilot.pt"): PARENT_PILOT_SHA,
                   **{str(FOLDER / (name + ".py")): sha for name, sha in PINS.items()}})
    return torch.load(PARENT / "pilot.pt", map_location="cpu", weights_only=True)


def dependencies() -> tuple[dict, dict]:
    """Pin the frozen CPU lineage, its136 protected assets, and our own files."""
    report = _parent_cache()["report"]
    if (report["sources_sha256"]["candidate"] != PINS["four_pixelcnn"]
            or report["config"]["channels"] != 8 or report["updates"] != 2400
            or len(report["protected_assets_unchanged"]) != 136):
        raise ValueError("Expected the frozen CPU C8 parent and its136 protected assets.")
    protected = {**report["protected_assets_unchanged"],
                 str(PARENT / "declared_inputs.pt"): PARENT_INPUT_SHA,
                 str(PARENT / "pilot.pt"): PARENT_PILOT_SHA,
                 **{str(FOLDER / (name + ".py")): sha for name, sha in PINS.items()}}
    own_files = [Path(__file__), FOLDER / "test_four_patch_transformer_cuda.py"]
    manifest = FOLDER / "code/cuda_environment.json"
    if manifest.is_file():
        verify_hashes({str(manifest): CUDA_MANIFEST_SHA})
        own_files.append(manifest)
    own = {str(path): file_sha256(path) for path in own_files}
    protected.update(own)
    verify_hashes(protected)
    sources = {**{name: sha for name, sha in PINS.items()}, **own}
    fingerprint = {"sources_sha256": sources, "config_sha256": hashlib.sha256(_json_bytes(CONFIG)).hexdigest(),
                   "source_fingerprint": hashlib.sha256(_json_bytes({"sources": sources, "config": CONFIG})).hexdigest()}
    return fingerprint, protected


def validate_inputs(inputs: dict, parent: dict, clean: torch.Tensor, labels: torch.Tensor) -> None:
    """Validate SAVED identities/order/noise; never recreate RNG-dependent inputs."""
    import diffusion as d
    if set(inputs) != set(INPUT_NAMES):
        raise ValueError("Exactly the six frozen parent tensors are required.")
    for name in INPUT_NAMES:
        value = inputs[name]
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
            raise ValueError("Stored inputs must be CPU tensors.")
        if d._tensor_sha256(value) != parent["report"][name + "_sha256"]:
            raise ValueError(f"Parent tensor hash changed: {name}")
    training, validation = inputs["training_ids"], inputs["validation_ids"]
    for ids, count in ((training, 5277), (validation, 565)):
        if (ids.dtype != torch.long or ids.shape != (count,) or len(ids.unique()) != count
                or not bool(((ids >= 0) & (ids < 60000)).all()) or not bool((labels[ids] == 4).all())):
            raise ValueError("Frozen disjoint digit4 identities changed.")
    combined = torch.cat((training, validation))
    if (len(combined.unique()) != 5842
            or not torch.equal(combined.sort().values, torch.nonzero(labels == 4).flatten())):
        raise ValueError("Frozen four split is not disjoint/exhaustive.")
    for name in ("training_ids", "validation_ids", "generation_noise"):
        if not torch.equal(inputs[name], parent[name]):
            raise ValueError(f"Frozen parent cache and stored input disagree: {name}")
    batches = inputs["batch_indices"]
    if (batches.dtype != torch.long or batches.shape != (2400, 100)
            or not bool(((batches >= 0) & (batches < 5277)).all())):
        raise ValueError("Expected the original2400x100 saved batches.")
    for name, ids in (("training_binary", training), ("validation_binary", validation)):
        binary = _images(inputs[name])
        if not torch.equal(binary, (clean[ids] >= .5).float()):
            raise ValueError("Binary targets must exactly threshold MD5-verified training archive pixels.")
    if _images(inputs["generation_noise"]).shape != (100, 1, 28, 28):
        raise ValueError("Expected the unchanged known100 Gaussian bank.")


def prepare() -> dict:
    import diffusion as d
    source, protected = dependencies()
    parent = _parent_cache()
    inputs = torch.load(PARENT / "declared_inputs.pt", map_location="cpu", weights_only=True)
    clean, labels = d.load_mnist(d.ROOT, "train")  # MD5 checks; NEVER official-test archives.
    validate_inputs(inputs, parent, clean, labels)
    return {"source": source, "protected": protected, "inputs": inputs,
            "training_codes": images_to_codes(inputs["training_binary"]),
            "validation_codes": images_to_codes(inputs["validation_binary"])}


def cpu_clone(value: Any) -> Any:
    """Independent recursive CPU snapshots, including nested optimizer/RNG state."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu").clone()
    if isinstance(value, dict):
        return {key: cpu_clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_clone(item) for item in value)
    return copy.deepcopy(value)


def rng_snapshot(*, cuda: bool = False) -> dict:
    return {"cpu": torch.get_rng_state().clone(),
            "cuda": [state.cpu().clone() for state in torch.cuda.get_rng_state_all()] if cuda else []}


def snapshot(step: int, raw: nn.Module, ema: nn.Module, optimizer, metrics: dict, *, cuda=False) -> dict:
    return cpu_clone({"step": step, "raw_state": raw.state_dict(), "ema_state": ema.state_dict(),
                      "optimizer": optimizer.state_dict(), "rng": rng_snapshot(cuda=cuda), "metrics": metrics})


def learning_rate(step: int) -> float:
    if type(step) is not int or not 1 <= step <= 2400:
        raise ValueError("Update must lie in1..2400.")
    if step <= 100:
        return 3e-4 * step / 100
    if step <= 1200:
        return 3e-4
    return 3e-6 + .5 * (3e-4 - 3e-6) * (1 + math.cos(math.pi * (step - 1200) / 1200))


def new_optimizer(model: nn.Module) -> torch.optim.AdamW:
    groups = [{"params": [param for param in model.parameters() if param.ndim >= 2], "weight_decay": .01},
              {"params": [param for param in model.parameters() if param.ndim < 2], "weight_decay": 0.}]
    return torch.optim.AdamW(groups, lr=learning_rate(1), betas=(.9, .95), eps=1e-8, foreach=False)


def train_batch(model: PatchTransformer, optimizer, codes: torch.Tensor) -> dict:
    codes = _codes(codes)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(codes)
    if logits.dtype != torch.float32:
        raise ValueError("Training must use float32 without AMP.")
    loss = F.cross_entropy(logits.flatten(0, 1), codes.flatten())
    if not bool(torch.isfinite(loss)):
        raise ArithmeticError("Nonfinite patch NLL.")
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return {"nll_nats_per_patch": loss.item(), "unclipped_gradient_norm": norm.item()}


@torch.no_grad()
def update_ema(ema: nn.Module, raw: nn.Module) -> None:
    for target, source in zip(ema.parameters(), raw.parameters(), strict=True):
        target.mul_(.995).add_(source, alpha=.005)


def train_update(model: PatchTransformer, ema: nn.Module, optimizer, codes: torch.Tensor) -> dict:
    """Shared real/synthetic update order: backward, clip, optimizer, then EMA."""
    loss = train_batch(model, optimizer, codes)
    update_ema(ema, model)
    return loss


def density_metrics(nats_per_patch: float) -> dict:
    return {"nll_nats_per_patch": nats_per_patch, "nll_nats_per_pixel": nats_per_patch / 4,
            "bits_per_image": LENGTH * nats_per_patch / math.log(2)}


def evaluate(model: PatchTransformer, codes: torch.Tensor) -> dict:
    codes = _codes(codes)
    device = next(model.parameters()).device
    total = 0.
    with evaluating(model):
        for start in range(0, len(codes), 100):
            target = codes[start:start + 100].to(device)
            total += F.cross_entropy(model(target).flatten(0, 1), target.flatten(), reduction="sum").item()
    return density_metrics(total / codes.numel())


@contextmanager
def cpu_runtime():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def cpu_preflight() -> dict:
    """Read-only real-data checks; no real optimizer updates or GPU operations."""
    if torch.version.cuda is not None:
        raise RuntimeError("CPU preflight requires the original CPU-only environment; GPU remains reserved.")
    with cpu_runtime():
        ready = prepare()
        model = new_model()
        initial = evaluate(model, ready["validation_codes"])
        # Saved known bank only; these untrained samples are a sampler check.
        generated = generate(model, ready["inputs"]["generation_noise"])
        replay = verify_full_replay(model, generated)
        if replay["differing_decisions"]:
            raise ValueError("Untrained CPU cache/full categorical decisions disagree.")
        verify_hashes(ready["protected"])
        return {"status": "CPU_PREFLIGHT_READY;GPU release and training authorization pending",
                **ready["source"], "parameter_count": sum(p.numel() for p in model.parameters()),
                "initial_validation": initial, "known100_full_teacher_replay": replay,
                "protected_hashes_verified": len(ready["protected"]), "real_training_updates": 0,
                "GPU_operations": 0, "official_test_archives_loaded": False, "new_noise_banks": 0}


def _require_cuda_release(gpu_released: bool) -> None:
    # These checks precede ANY device availability, enumeration or allocation.
    if not gpu_released:
        raise RuntimeError("Main has not explicitly released the GPU after its paired PixelCNN trial.")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 externally before GPU queries.")
    if torch.__version__ != "2.11.0+cu128" or torch.version.cuda != "12.8":
        raise RuntimeError("CUDA work requires the reserved Torch2.11.0+cu128 environment.")


@contextmanager
def cuda_runtime(*, gpu_released: bool):
    _require_cuda_release(gpu_released)
    if not torch.cuda.is_available():
        raise RuntimeError("The released CUDA device is unavailable.")
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
           torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        with cpu_runtime(), isolated_rng(), torch.autocast("cuda", enabled=False):
            yield
    finally:
        (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
         torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) = old


def benchmark_cuda(*, gpu_released: bool = False) -> dict:
    """DISPOSABLE synthetic100:1warmup+3timed updates, only after GPU release."""
    with cuda_runtime(gpu_released=gpu_released):
        raw = new_model().cuda()
        ema = copy.deepcopy(raw).eval().requires_grad_(False)
        optimizer = new_optimizer(raw)
        torch.manual_seed(43)
        synthetic = torch.arange(100 * LENGTH).reshape(100, LENGTH).remainder(16).long().cuda()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for index in range(4):
            torch.cuda.synchronize()
            started = time.perf_counter()
            loss = train_update(raw, ema, optimizer, synthetic)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if index:
                times.append(elapsed)
        synthetic565 = synthetic.cpu().repeat(6, 1)[:565]
        validation_times = []
        for index in range(4):
            torch.cuda.synchronize()
            started = time.perf_counter()
            evaluate(raw, synthetic565)
            torch.cuda.synchronize()
            if index:
                validation_times.append(time.perf_counter() - started)
        peak_allocated, peak_reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        ready = prepare()
        portable = new_model().eval().requires_grad_(False)
        portable.load_state_dict(cpu_clone(raw.state_dict()), strict=True)
        started = time.perf_counter()
        bank = generate(portable, ready["inputs"]["generation_noise"])
        replay = verify_full_replay(portable, bank)
        bank_seconds = time.perf_counter() - started
        verify_hashes(ready["protected"])
        if replay["differing_decisions"]:
            raise ValueError("Synthetic-updated GPU weights fail portable CPU categorical replay.")
        training_seconds, validation_seconds = sum(times) / 3 * 2400, sum(validation_times) / 3
        return {"synthetic_batch_size": 100, "warmup_updates": 1, "timed_updates": 3,
                **ready["source"], "protected_hashes_verified": len(ready["protected"]),
                "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
                "device_name": torch.cuda.get_device_name(),
                "parameter_count": sum(param.numel() for param in raw.parameters()),
                "dtype": "float32", "AMP": torch.is_autocast_enabled("cuda"),
                "TF32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "TF32_cudnn": torch.backends.cudnn.allow_tf32,
                "SDPA": "MATH", "dropout_seed": 43,
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                "synchronized_batch_seconds": times, "mean_full565_validation_seconds": validation_seconds,
                "synchronized_full565_validation_seconds": validation_times,
                "peak_allocated_bytes": peak_allocated, "peak_reserved_bytes": peak_reserved,
                "projected_training_seconds": training_seconds, "portable_known100_bank_seconds": bank_seconds,
                "forecast_seconds": training_seconds + 42 * validation_seconds + 2 * bank_seconds,
                "forecast_excludes_checkpoint_IO_seconds": True, "real_training_updates": 0,
                "last_synthetic_loss": loss, "full_teacher_replay": replay}


def _write_pt(path: Path, value: Any) -> None:
    with path.open("xb") as stream:
        torch.save(cpu_clone(value), stream)


def _write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


class SamplingEquivalenceError(ValueError):
    """Both final banks and failure evidence have been persisted; do not load."""


def persist_final(output: Path, models: dict, noise: torch.Tensor, report: dict,
                  checkpoints: list[dict]) -> dict:
    """Save BOTH complete banks before checking/raising any sampler mismatch."""
    import pilot_fours as p
    banks, portable_models = {}, {}
    for kind in ("raw", "ema"):
        portable = new_model().eval().requires_grad_(False)
        portable.load_state_dict(cpu_clone(models[kind].state_dict()), strict=True)
        portable_models[kind] = portable
        banks[kind] = generate(portable, noise)
        _write_pt(output / (kind + "_generation.pt"), {"state": portable.state_dict(), **banks[kind]})
        p.save_grid(banks[kind]["samples"], output / (kind + "_all100.png"),
                    f"LOSSLESS PATCH TRANSFORMER {kind.upper()} final2400 / BINARY / all100")
    pending = {**report, "sampling_verification": "PENDING", "generation_seed": 730041,
               "generation_count": len(noise)}
    _write_json(output / "generation_pending.json", pending)
    replay, failures = {}, []
    for kind in ("raw", "ema"):
        try:
            replay[kind] = verify_full_replay(portable_models[kind], banks[kind])
            if replay[kind]["differing_decisions"] != 0:
                failures.append(f"{kind}: {replay[kind]['differing_decisions']} categorical mismatches")
        except Exception as error:
            failures.append(f"{kind}: {type(error).__name__}: {error}")
            replay[kind] = {"error": failures[-1]}
    final = {**pending, "sampling_verification": "FAILED" if failures else "VERIFIED",
             "full_teacher_replay": replay, "sampling_failures": failures,
             "quality_gate": "PENDING whole100 raw/EMA visual review;density is not accuracy"}
    cache = {"report": final, "generation_noise": noise,
             **{kind + "_checkpoints": [{"step": checkpoint["step"], "state": checkpoint[kind + "_state"]}
                                         for checkpoint in checkpoints] for kind in ("raw", "ema")},
             **{kind + "_" + name: value for kind in ("raw", "ema") for name, value in banks[kind].items()}}
    _write_pt(output / "pilot.pt", cache)
    _write_json(output / "metrics.json", final)
    import diffusion as d
    _write_json(output / "freeze.json", {**{key: final[key] for key in
                ("sources_sha256", "config_sha256", "source_fingerprint")},
                "pilot_sha256": file_sha256(output / "pilot.pt"),
                "sampling_verification": final["sampling_verification"],
                **{kind + "_state_sha256": d._state_sha256(cpu_clone(models[kind].state_dict()))
                   for kind in ("raw", "ema")}})
    if failures:
        raise SamplingEquivalenceError("Both final banks/cache/PNGs/reports retained: " + "; ".join(failures))
    return final


def run(output: Path = OUTPUT, *, gpu_released: bool = False, train_authorized: bool = False) -> dict:
    if output.resolve() != OUTPUT.resolve():
        raise ValueError("Only the new code/fours_patch_transformer_cuda_v1 output is authorized.")
    if output.exists():
        raise FileExistsError(output)
    if not train_authorized:
        raise RuntimeError("This is a CPU preflight prototype; main must explicitly authorize real training.")
    # No files are created until all release/environment/provenance guards pass.
    with cuda_runtime(gpu_released=gpu_released):
        ready = prepare()
        raw = new_model().cuda()
        ema = copy.deepcopy(raw).eval().requires_grad_(False)
        optimizer = new_optimizer(raw)
        torch.manual_seed(43)  # Private dropout stream, protected by the whole-run all-device fork.
        declaration = {"config": copy.deepcopy(CONFIG), **ready["source"],
                       "parameter_count": sum(param.numel() for param in raw.parameters()),
                       "protected_assets_unchanged": ready["protected"],
                       "official_test_archives_loaded": False, "reserved_audit_banks_used": False,
                       "saved_parent_inputs_reused": True, "AMP": False, "TF32": False}
        import diffusion as d
        declaration.update({name + "_sha256": d._tensor_sha256(tensor)
                            for name, tensor in ready["inputs"].items()})
        output.mkdir(parents=True, exist_ok=False)
        _write_json(output / "declaration.json", declaration)
        _write_pt(output / "declared_inputs.pt", ready["inputs"])
        history, checkpoints = [], []
        started = time.perf_counter()
        last_loss = None

        def record(step):
            measured = {kind: evaluate(model, ready["validation_codes"])
                        for kind, model in (("raw", raw), ("ema", ema))}
            metric = {"step": step, "learning_rate": 0. if step == 0 else learning_rate(step),
                      "last_training_loss": last_loss, **measured,
                      "elapsed_seconds": time.perf_counter() - started}
            history.append(metric)
            checkpoint = snapshot(step, raw, ema, optimizer, metric, cuda=True)
            checkpoints.append(checkpoint)
            _write_pt(output / f"checkpoint_{step:04d}.pt", checkpoint)
            _write_json(output / f"progress_{step:04d}.json", metric)
            print(f"PATCH TRANSFORMER {step}/2400 | raw CE {measured['raw']['nll_nats_per_patch']:.6f}"
                  f" | EMA CE {measured['ema']['nll_nats_per_patch']:.6f}", flush=True)

        record(0)
        training_codes = ready["training_codes"].cuda()
        for step, indices in enumerate(ready["inputs"]["batch_indices"], 1):
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step)
            last_loss = train_update(raw, ema, optimizer, training_codes[indices.cuda()])
            if step % 120 == 0:
                record(step)
        torch.cuda.synchronize()
        report = {**declaration, "updates": 2400, "history": history,
                  "final_selection": "final2400 raw AND EMA;no earlier-best substitution",
                  "training_seconds": time.perf_counter() - started}
        verify_hashes(ready["protected"])
        source, _ = dependencies()
        if source != ready["source"]:
            raise ValueError("Source/config changed during training.")
        return persist_final(output, {"raw": raw, "ema": ema}, ready["inputs"]["generation_noise"],
                             report, checkpoints)


def load_generator(state_kind: str = "raw") -> PatchTransformer:
    """Read-only portable final-state CPU loader; no optimizer or random draws."""
    if state_kind not in ("raw", "ema"):
        raise ValueError("Choose raw or ema.")
    import diffusion as d
    source, _ = dependencies()
    freeze = json.loads((OUTPUT / "freeze.json").read_text(encoding="utf-8"))
    if (any(freeze[key] != source[key] for key in source)
            or freeze["sampling_verification"] != "VERIFIED"
            or file_sha256(OUTPUT / "pilot.pt") != freeze["pilot_sha256"]):
        raise ValueError("Frozen provenance/cache failed or changed.")
    cache = torch.load(OUTPUT / "pilot.pt", map_location="cpu", weights_only=True)
    report = cache["report"]
    if (report["config"] != CONFIG or report["updates"] != 2400
            or report["sampling_verification"] != "VERIFIED"
            or report["sampling_failures"]
            or any(report["full_teacher_replay"][kind].get("differing_decisions") != 0
                   for kind in ("raw", "ema"))):
        raise ValueError("Refusing a bank without successful full categorical replay.")
    verify_hashes(report["protected_assets_unchanged"])
    for kind in ("raw", "ema"):
        bank = cache[kind + "_checkpoints"]
        if ([entry["step"] for entry in bank] != list(range(0, 2401, 120))
                or d._state_sha256(bank[-1]["state"]) != freeze[kind + "_state_sha256"]):
            raise ValueError("Invalid portable final checkpoint sequence/state.")
        codes = _codes(cache[kind + "_codes"])
        if codes.shape != (100, LENGTH) or not torch.equal(codes_to_images(codes), cache[kind + "_samples"]):
            raise ValueError("The complete100 retained codes/images are inconsistent.")
    model = new_model().eval().requires_grad_(False)
    model.load_state_dict(cache[state_kind + "_checkpoints"][-1]["state"], strict=True)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-released", action="store_true", help="Main explicitly released the reserved GPU")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--gpu-preflight", action="store_true", help="Disposable synthetic CUDA benchmark")
    group.add_argument("--train-authorized", action="store_true", help="Main explicitly authorized real2400-update run")
    args = parser.parse_args()
    if args.train_authorized:
        result = run(gpu_released=args.gpu_released, train_authorized=True)
    elif args.gpu_preflight:
        result = benchmark_cuda(gpu_released=args.gpu_released)
    else:
        result = cpu_preflight()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
