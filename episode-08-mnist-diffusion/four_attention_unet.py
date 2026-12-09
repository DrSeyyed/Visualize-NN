"""Deeper attention UNet architecture alternative; no pretrained weights.

Design reference only, not a reproduction claim:
https://raw.githubusercontent.com/openai/improved-diffusion/main/improved_diffusion/unet.py
Frozen r.ResBlock supplies FiLM/GN4 residual blocks. Frozen d supplies direct
unweighted v training, cosine schedule and stable DDIM32. Default CLI runs only
a disposable synthetic benchmark and read-only data preflight; --train is explicit.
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
import four_residual as r
import four_global_mlp as data_helper

FOLDER = d.ROOT / d.EPISODE
OUTPUT = FOLDER / "code/fours_attention_unet_v1"
EXTRA_PINS = {
    "four_global_mlp.py": "bf609b5c60c42b90a4a2cfd9db2b95720ab8f3bdb4b19c35c94cbbb68e0fb6fd",
    "test_four_global_mlp.py": "e357f6df82b0373aa42442f70fba79eaf84a13314172b24ef74e21474313b4de",
    "four_global_identity.py": "eaddd90aaa710fb68b3a454422fd4baf2e6ed2318e0b959223ad23e14df29456",
    "test_four_global_identity.py": "c94144c1e9bd3b3f4cf382837a2030e7cc05d2b7365e5b370ce42496e6481434",
    "four_minsnr.py": "0e386938f7600e5b4510cbbf3adab651e5b2f0f07c38cf0d854964d0a1dbfd0c",
    "test_four_minsnr.py": "fa5ffe7817e36eae9b966a8987fee50a2645d5ef63da684ff733a5dd78ecfeab",
    "code/fours_global_mlp_v1/pilot.pt": "65cbd4429de89a4b51eea1702d33f7bf3363030902be2bba20eb93f92ee00a27",
    "code/fours_global_mlp_v1/freeze.json": "f6f72e96554d075f0999d2d69e36d50b56509d5e4e68e34cf1d434c539d8302d",
    "code/fours_global_identity_v1/pilot.pt": "4ddce363812be32a69bf5c9d68ba57d18a4a669383fc2b2124979fc68bc7b8a9",
    "code/fours_global_identity_v1/freeze.json": "9c515531a9cf55b10529c61d69ba0cbe1d244692b8da183aa38f1f045f289123",
    "code/fours_minsnr_v1/pilot.pt": "3a183fb43ab76534dccc43c46921014a5ee69f409a1d24172ba2acee89276edd",
    "code/fours_minsnr_v1/freeze.json": "da30def8b802dededecd519fdb6313cabea36459015e3f5ccff3f08477a948e2"
}
CONFIG = {
    "experiment": "four_attention_unet_v1", "architecture": "three_scale_residual_attention_UNet",
    "channels": [16,32,64], "spatial_scales": [28,14,7], "residual_blocks": 12,
    "encoder_blocks_per_scale": 2, "middle_blocks": 2, "decoder_blocks_per_scale": 2,
    "attention_positions": ["encoder14","decoder14","middle7"], "attention_heads": 4,
    "attention_block_count": 3, "group_norm_groups": 4, "time_embedding_dim": 32,
    "time_hidden_dim": 64, "time_embedding": "exact r:raw t,16 frequencies,cos then sin",
    "time_conditioning": "r.ResBlock FiLM scale/shift", "upsampling": "nearest2 then3x3conv",
    "skip_connections": "concatenate encoder14/encoder28", "output": "direct v,zero3x3conv",
    "loss": "unweighted_v_mse", "optimizer": "Adam", "learning_rate_schedule": "o.learning_rate",
    "parameter_ema_decay": .995, "seed": 42, "shuffle_seed": 42, "training_noise_seed": 43,
    "validation_noise_seed": 44, "generation_seed": 730041, "generation_count": 100,
    "digit": 4, "training_count": 5277, "validation_count": 565, "updates": 2400,
    "batch_size": 100, "checkpoint_every": 120, "ddim_steps": 32,
    "schedule_sampler": "frozen diffusion.SCHEDULE and ddim_sample", "cpu_threads": 4,
    "deterministic_algorithms": True, "device": "cpu", "dtype": "float32"}
INITIAL_METRICS = dict(data_helper.INITIAL_METRICS)

class SpatialAttention(nn.Module):
    """Independent four-head block using the frozen r symmetric-scaling formula."""
    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels not in (32,64):
            raise ValueError("Declared attention widths are32 or64.")
        self.norm = nn.GroupNorm(4, channels)
        self.qkv = nn.Conv1d(channels, 3 * channels, 1)
        self.projection = nn.Conv1d(channels, channels, 1)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        head_dim = channels // 4
        q,k,v = self.qkv(self.norm(x).flatten(2)).reshape(batch,3,4,head_dim,-1).unbind(1)
        scale = head_dim ** -.25
        weights = torch.softmax(torch.matmul(q.transpose(-1,-2) * scale, k * scale), dim=-1)
        attended = torch.matmul(v, weights.transpose(-1,-2)).reshape(batch,channels,-1)
        return x + self.projection(attended).reshape(batch,channels,height,width)

class AttentionUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.time_mlp = nn.Sequential(nn.Linear(32,64),nn.SiLU(),nn.Linear(64,64))
        self.stem = nn.Conv2d(1,16,3,padding=1)
        self.enc28_blocks = nn.ModuleList([r.ResBlock(16,16),r.ResBlock(16,16)])
        self.down14 = nn.Conv2d(16,32,3,stride=2,padding=1)
        self.enc14_blocks = nn.ModuleList([r.ResBlock(32,32),r.ResBlock(32,32)])
        self.attn_enc14 = SpatialAttention(32)
        self.down7 = nn.Conv2d(32,64,3,stride=2,padding=1)
        self.enc7_blocks = nn.ModuleList([r.ResBlock(64,64),r.ResBlock(64,64)])
        self.middle1 = r.ResBlock(64,64)
        self.attn_mid7 = SpatialAttention(64)
        self.middle2 = r.ResBlock(64,64)
        self.up14 = nn.Conv2d(64,32,3,padding=1)
        self.dec14_blocks = nn.ModuleList([r.ResBlock(64,32),r.ResBlock(32,32)])
        self.attn_dec14 = SpatialAttention(32)
        self.up28 = nn.Conv2d(32,16,3,padding=1)
        self.dec28_blocks = nn.ModuleList([r.ResBlock(32,16),r.ResBlock(16,16)])
        self.out_norm = nn.GroupNorm(4,16)
        self.out_conv = nn.Conv2d(16,1,3,padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    @staticmethod
    def _stage(blocks, x, embedding):
        for block in blocks:
            x = block(x,embedding)
        return x

    def forward_features(self, x_t: torch.Tensor, t: torch.Tensor) -> dict[str,torch.Tensor]:
        x_t,t = d._images(x_t),d._times(t,len(x_t))
        frequencies = torch.exp(-math.log(10000) * torch.arange(16,dtype=torch.float32) / 16)
        angles = t.float()[:,None] * frequencies[None,:]
        embedding = self.time_mlp(torch.cat((angles.cos(),angles.sin()),dim=1))
        enc28 = self._stage(self.enc28_blocks,self.stem(x_t),embedding)
        enc14 = self.attn_enc14(self._stage(self.enc14_blocks,self.down14(enc28),embedding))
        enc7 = self._stage(self.enc7_blocks,self.down7(enc14),embedding)
        mid7 = self.middle2(self.attn_mid7(self.middle1(enc7,embedding)),embedding)
        up14 = self.up14(F.interpolate(mid7,scale_factor=2,mode="nearest"))
        dec14 = self.attn_dec14(self._stage(self.dec14_blocks,torch.cat((up14,enc14),dim=1),embedding))
        up28 = self.up28(F.interpolate(dec14,scale_factor=2,mode="nearest"))
        dec28 = self._stage(self.dec28_blocks,torch.cat((up28,enc28),dim=1),embedding)
        v_pred = self.out_conv(F.silu(self.out_norm(dec28)))
        alpha = d.SCHEDULE.extract(t,len(x_t))
        return {"input":x_t,"time":t,"time_embedding":embedding,"enc28":enc28,"enc14":enc14,
                "enc7":enc7,"mid7":mid7,"dec14":dec14,"dec28":dec28,
                "v_pred":v_pred,"noise_pred":(1-alpha).sqrt()*x_t+alpha.sqrt()*v_pred}

    def forward(self,x_t:torch.Tensor,t:torch.Tensor) -> torch.Tensor:
        return self.forward_features(x_t,t)["noise_pred"]

def _new_model() -> AttentionUNet:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return AttentionUNet().cpu().float()

def fingerprints() -> dict:
    original = data_helper.fingerprints()["sources_sha256"]
    sources = {"candidate":p.file_sha256(Path(__file__)),"four_global_mlp":original["candidate"],
               **{name:value for name,value in original.items() if name != "candidate"}}
    return {"sources_sha256":sources,"config_sha256":hashlib.sha256(d._json_bytes(CONFIG)).hexdigest(),
            "source_fingerprint":hashlib.sha256(d._json_bytes({"sources":sources,"config":CONFIG})).hexdigest()}

def verify_hashes(hashes:dict) -> None:
    data_helper.verify_hashes(hashes)

def _bind_dependencies(protected:dict) -> tuple[dict,dict]:
    extras = {str(FOLDER / name):value for name,value in EXTRA_PINS.items()}
    verify_hashes(extras)
    return fingerprints(),{**protected,**extras}

def dependencies() -> tuple[dict,dict]:
    _,protected = data_helper.dependencies()
    return _bind_dependencies(protected)

def prepare() -> dict:
    ready = data_helper.prepare()  # Read-only data helper; constructs no parent model.
    ready["source"],ready["protected"] = _bind_dependencies(ready["protected"])
    return ready

def benchmark() -> dict:
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = _new_model()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    clean = torch.rand((100, 1, 28, 28), generator=torch.Generator().manual_seed(901))
    generator, timings = torch.Generator().manual_seed(902), []
    for index in range(4):
        started = time.perf_counter()
        loss = d.train_batch(model, optimizer, clean, generator)
        o.update_ema(ema, model)
        if index:
            timings.append(time.perf_counter() - started)
    return {"parameter_count": sum(value.numel() for value in model.parameters()), "warmup_updates": 1,
            "timed_updates": 3, "timed_batch_seconds": timings, "mean_batch_seconds": sum(timings) / 3,
            "projected_2400_training_seconds": sum(timings) / 3 * 2400, "last_synthetic_v_mse": loss,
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
        raise ValueError("Only code/fours_attention_unet_v1 is authorized.")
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
                   "comparison": "Deeper three-scale attention UNet architecture alternative;not a promised fix or ignored-global-path claim;all training controls match B.",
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
            message = f"ATTENTION_UNET {step}/2400 | raw v {measured['raw']['v_mse']:.6f} | EMA v {measured['ema']['v_mse']:.6f} | {time.perf_counter()-started:.1f}s"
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
        p.save_grid(samples, output / (kind + "_all100.png"), f"ATTENTION_UNET 16/32/64 / {kind.upper()} final2400 / DDIM32 / all100")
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
    print("ATTENTION_UNET FROZEN: " + str(output), flush=True)
    return report

def load_generator(state_kind: str = "raw") -> AttentionUNet:
    if state_kind not in ("raw", "ema"):
        raise ValueError("Choose raw or ema.")
    source, _ = dependencies()
    freeze = json.loads((OUTPUT / "freeze.json").read_text())
    if any(freeze[key] != source[key] for key in source) or p.file_sha256(OUTPUT / "pilot.pt") != freeze["pilot_sha256"]:
        raise ValueError("Frozen attention UNet source/config/cache changed.")
    cache = torch.load(OUTPUT / "pilot.pt", map_location="cpu", weights_only=True)
    report, bank = cache["report"], cache[state_kind + "_checkpoints"]
    if report["config"] != CONFIG or any(report[key] != source[key] for key in source) or [item["step"] for item in bank] != list(range(0, 2401, 120)):
        raise ValueError("Invalid attention UNet checkpoint provenance or sequence.")
    verify_hashes(report["protected_assets_unchanged"])
    if d._state_sha256(bank[-1]["state"]) != freeze[state_kind + "_state_sha256"]:
        raise ValueError("Final attention UNet tensor state changed.")
    model = _new_model().eval().requires_grad_(False)
    model.load_state_dict(bank[-1]["state"], strict=True)
    return model

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",action="store_true")
    run() if parser.parse_args().train else print(json.dumps(preflight(),indent=2,allow_nan=False))

if __name__ == "__main__":
    main()

