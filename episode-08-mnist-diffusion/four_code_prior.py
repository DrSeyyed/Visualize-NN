"""Causal code prior trained from scratch over the frozen local Episode7 VQ-VAE.

This pipeline explicitly reuses a pretrained all-digit codec. Its NLL/perplexity
are not diffusion epsilon-MSE. No image-conditioned generation, filtering,
top-k, new sampling bank, or import-time I/O/RNG. Default CLI is preflight only.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib.util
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
import four_global_mlp as data_helper

FOLDER = d.ROOT / d.EPISODE
OUTPUT = FOLDER / "code/fours_code_prior_v1"
CODEC_SOURCE = d.ROOT / "episode-07-mnist-vqvae/vqvae.py"
CODEC_CACHE = d.ROOT / "episode-07-mnist-vqvae/code/verified_run.pt"
CODEC_PINS = {str(CODEC_SOURCE): "effc651b758a7e2059eede2990b379b2ef3b7e51d9938e8fb1b341c27584aef4",
              str(CODEC_CACHE): "aadad6912426c7de2e838005d29c506112f2dc70e87e1942856713849504ec89"}
CODEC_FP = "bdcb81a0f3e8fea9b7a82ea7fd85e33b94173c23c095cc817c76a0abcc600630"
CODEC_STATE = "9b786926fede22ffdd62581847db6397a64cea4a8015004ab42bfa64e6ca987a"
CONFIG = {"experiment": "four_code_prior_v1", "family": "causal_autoregressive_Transformer_over_frozen_VQ_codes",
          "codec": "own Episode7 final2400;pretrained on original54000 all-digit training images",
          "codec_parameters": 11337, "prior_trained_from_scratch": True, "whole_pipeline_from_scratch": False,
          "vocabulary": 32, "bos_token": 32, "input_embedding_tokens": 33, "sequence_length": 49,
          "flatten_order": "7x7 row-major", "blocks": 4, "width": 64, "heads": 4, "feedforward": 256,
          "norm_first": True, "activation": "GELU", "dropout": 0., "final_layer_norm": True,
          "embedding_initialization": "normal std0.02", "loss": "mean token cross_entropy nats over all49",
          "teacher_forcing": "BOS+codes[:-1] predicts codes", "optimizer": "Adam", "lr_schedule": "o.learning_rate",
          "ema_decay": .995, "updates": 2400, "batch_size": 100, "checkpoint_every": 120,
          "seed": 42, "shuffle_seed": 42, "training_count": 5277, "validation_count": 565,
          "generation_seed": 730041, "generation_count": 100, "temperature": 1.,
          "sampling": "first49 passed Gaussian values -> float64 GaussianCDF -> inverse categorical CDF",
          "cpu_threads": 4, "dtype": "float32", "device": "cpu", "deterministic_algorithms": True}

def valid_codes(codes: torch.Tensor) -> torch.Tensor:
    if (codes.device.type != "cpu" or codes.dtype != torch.long or codes.ndim != 2
            or codes.shape[1] != 49 or not len(codes) or not bool(((codes >= 0) & (codes < 32)).all())):
        raise ValueError("Expected nonempty CPU long N x49 code IDs in0..31.")
    return codes

def teacher_inputs(codes: torch.Tensor) -> torch.Tensor:
    codes = valid_codes(codes)
    return torch.cat((torch.full((len(codes),1),32,dtype=torch.long),codes[:,:-1]),dim=1)

class CodePrior(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token_embedding, self.position_embedding = nn.Embedding(33,64), nn.Embedding(49,64)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(64,4,256,dropout=0.,activation="gelu",
                                                               batch_first=True,norm_first=True) for _ in range(4)])
        self.norm, self.head = nn.LayerNorm(64), nn.Linear(64,32)
        nn.init.normal_(self.token_embedding.weight,std=.02)
        nn.init.normal_(self.position_embedding.weight,std=.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if (tokens.device.type != "cpu" or tokens.dtype != torch.long or tokens.ndim != 2
                or not len(tokens) or not 1 <= tokens.shape[1] <= 49 or not bool((tokens[:,0] == 32).all())
                or not bool(((tokens[:,1:] >= 0) & (tokens[:,1:] < 32)).all())):
            raise ValueError("Expected CPU long N xL prefix:BOS32 followed by0..31,L1..49.")
        length = tokens.shape[1]
        hidden = self.token_embedding(tokens) + self.position_embedding(torch.arange(length))[None,:,:]
        causal = torch.ones(length,length,dtype=torch.bool).triu(1)
        for block in self.blocks:
            hidden = block(hidden,src_mask=causal)
        return self.head(self.norm(hidden))

def _new_model() -> CodePrior:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return CodePrior().cpu().float()

def noise_to_uniforms(noise: torch.Tensor) -> torch.Tensor:
    noise = d._images(noise)
    return .5 * (1 + torch.erf(noise.flatten(1)[:,:49].double() / math.sqrt(2)))

def categorical_quantile(probabilities: torch.Tensor, uniforms: torch.Tensor) -> torch.Tensor:
    if (probabilities.device.type != "cpu" or probabilities.dtype != torch.float64
            or probabilities.ndim != 2 or probabilities.shape[1] != 32 or not len(probabilities)
            or uniforms.device.type != "cpu" or uniforms.dtype != torch.float64
            or tuple(uniforms.shape) != (len(probabilities),) or not bool(torch.isfinite(probabilities).all())
            or not bool(torch.isfinite(uniforms).all()) or not bool((probabilities >= 0).all())
            or not bool(((uniforms >= 0) & (uniforms <= 1)).all())
            or not torch.allclose(probabilities.sum(1),torch.ones(len(probabilities),dtype=torch.float64),atol=1e-12,rtol=0)):
        raise ValueError("Expected normalized float64 CPU N x32 probabilities and N uniforms in[0,1].")
    cumulative = probabilities.cumsum(1)
    cumulative[:,-1] = 1.
    upper = torch.nextafter(torch.ones_like(uniforms),torch.zeros_like(uniforms))
    return torch.searchsorted(cumulative.contiguous(),torch.minimum(uniforms,upper)[:,None].contiguous(),right=True).squeeze(1)

def generate_codes(prior: CodePrior, uniforms: torch.Tensor) -> torch.Tensor:
    if (uniforms.device.type != "cpu" or uniforms.dtype != torch.float64 or uniforms.ndim != 2
            or uniforms.shape[1] != 49 or not len(uniforms) or not bool(torch.isfinite(uniforms).all())
            or not bool(((uniforms >= 0) & (uniforms <= 1)).all())):
        raise ValueError("Expected finite CPU float64 N x49 uniforms in[0,1].")
    was_training = prior.training
    prior.eval()
    tokens = torch.full((len(uniforms),1),32,dtype=torch.long)
    try:
        with torch.inference_mode():
            for position in range(49):
                probabilities = prior(tokens)[:,-1].double().softmax(-1)
                sampled = categorical_quantile(probabilities,uniforms[:,position])
                tokens = torch.cat((tokens,sampled[:,None]),dim=1)
    finally:
        prior.train(was_training)
    return tokens[:,1:].clone()

def decode_codes(codec: nn.Module, codes: torch.Tensor) -> torch.Tensor:
    codes = valid_codes(codes)
    with torch.inference_mode():
        quantized = codec.codebook(codes.reshape(-1,7,7)).permute(0,3,1,2).contiguous()
        return torch.sigmoid(codec.deconv2(F.relu(codec.deconv1(quantized))))

class CodeGenerator(nn.Module):
    def __init__(self, prior: CodePrior, codec: nn.Module) -> None:
        super().__init__()
        self.prior, self.codec = prior,codec
        self.eval().requires_grad_(False)

    def generate(self, initial_noise: torch.Tensor) -> dict[str,torch.Tensor]:
        uniforms = noise_to_uniforms(initial_noise)
        codes = generate_codes(self.prior,uniforms)
        return {"samples":decode_codes(self.codec,codes),"codes":codes,"uniforms":uniforms}

    def forward(self, initial_noise: torch.Tensor) -> torch.Tensor:
        return self.generate(initial_noise)["samples"]

def dependencies() -> tuple[dict,dict]:
    _,protected = data_helper.dependencies()
    data_helper.verify_hashes(CODEC_PINS)
    if p.file_sha256(Path(data_helper.__file__)) != "bf609b5c60c42b90a4a2cfd9db2b95720ab8f3bdb4b19c35c94cbbb68e0fb6fd":
        raise ValueError("Frozen data helper changed.")
    watched = [*FOLDER.glob("*.py"),*sorted((FOLDER/"code").glob("fours_*/pilot.pt"))]
    protected = {**protected,**CODEC_PINS,**{str(path):p.file_sha256(path) for path in watched}}
    sources = {"candidate":p.file_sha256(Path(__file__)),"codec_source":CODEC_PINS[str(CODEC_SOURCE)],
               **{name:p.file_sha256(FOLDER/(name+".py")) for name in (*data_helper.PINS,"four_global_mlp")}}
    fingerprint = {"sources_sha256":sources,"config_sha256":hashlib.sha256(d._json_bytes(CONFIG)).hexdigest(),
                   "source_fingerprint":hashlib.sha256(d._json_bytes({"sources":sources,"config":CONFIG,"codec_cache":CODEC_PINS[str(CODEC_CACHE)]})).hexdigest()}
    return fingerprint,protected

def load_codec() -> tuple[nn.Module,dict]:
    data_helper.verify_hashes(CODEC_PINS)
    spec = importlib.util.spec_from_file_location("_frozen_episode7_codec",CODEC_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    recorded = module.load_run(CODEC_CACHE)  # Validates split/source;loads TRAIN archive only.
    if recorded["source_fingerprint"] != CODEC_FP or recorded["checkpoints"][-1]["step"] != 2400:
        raise ValueError("Frozen codec provenance/final step changed.")
    model = module._new_model().eval().requires_grad_(False)
    model.load_state_dict(recorded["checkpoints"][-1]["state"],strict=True)
    if d._state_sha256(model.state_dict()) != CODEC_STATE:
        raise ValueError("Frozen codec tensor state changed.")
    return model,{"source_fingerprint":CODEC_FP,"state_sha256":CODEC_STATE,
                  "training_ids":recorded["data_split"]["training_ids"],"validation_ids":recorded["data_split"]["validation_ids"]}

def prepare() -> dict:
    ready = data_helper.prepare()
    source,protected = dependencies()
    codec,metadata = load_codec()
    inputs = ready["inputs"]
    if (not bool(torch.isin(inputs["training_ids"],metadata["training_ids"]).all())
            or bool(torch.isin(inputs["validation_ids"],metadata["training_ids"]).any())):
        raise ValueError("Codec training split leaks prior holdouts or misses original training images.")
    with torch.inference_mode():
        encode = lambda images:torch.cat([codec.forward_features(images[start:start+100])["indices"].flatten(1)
                                         for start in range(0,len(images),100)])
        train_codes,validation_codes = encode(ready["training"]),encode(ready["validation"])
    declaration_inputs = {name:inputs[name] for name in ("training_ids","validation_ids","generation_noise","batch_indices")}
    declaration_inputs.update(training_codes=train_codes,validation_codes=validation_codes,
                              generation_uniforms=noise_to_uniforms(inputs["generation_noise"]))
    return {"source":source,"protected":protected,"codec":codec,"codec_metadata":metadata,
            "inputs":declaration_inputs,"training":ready["training"]}

def train_batch(prior: CodePrior, optimizer: torch.optim.Optimizer, codes: torch.Tensor) -> float:
    codes = valid_codes(codes)
    prior.train()
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(prior(teacher_inputs(codes)).reshape(-1,32),codes.reshape(-1))
    if not bool(torch.isfinite(loss)):
        raise ArithmeticError("Nonfinite code cross-entropy.")
    loss.backward()
    optimizer.step()
    return loss.item()

def evaluate(prior: CodePrior, codes: torch.Tensor) -> dict:
    codes = valid_codes(codes)
    was_training = prior.training
    prior.eval()
    total = 0.
    try:
        with torch.inference_mode():
            for start in range(0,len(codes),100):
                target = codes[start:start+100]
                total += F.cross_entropy(prior(teacher_inputs(target)).reshape(-1,32),target.reshape(-1),reduction="sum").item()
    finally:
        prior.train(was_training)
    nll = total / codes.numel()
    return {"nll_nats_per_token":nll,"perplexity":math.exp(nll)}

def code_copying(generated: torch.Tensor, training: torch.Tensor, training_ids: torch.Tensor) -> dict:
    generated,training = valid_codes(generated),valid_codes(training)
    distances = (generated[:,None,:] != training[None,:,:]).sum(-1)
    closest,indices = distances.min(1)
    exact = (distances == 0).sum(1)
    return {"exact_training_grid_matches_per_output":exact.tolist(),"outputs_matching_training_grid":int((exact>0).sum()),
            "distinct_generated_grids":len({row.numpy().tobytes() for row in generated}),
            "minimum_hamming_distance_per_output":closest.tolist(),"unique_nearest_training_ids":len(set(training_ids[indices].tolist())),
            "nearest_training_ids":training_ids[indices].tolist(),
            "interpretation":"Exact code-grid matches reproduce the frozen decoded training reconstruction,not necessarily the raw training pixels. No filtering or resampling."}

def benchmark() -> dict:
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    raw = _new_model()
    ema = copy.deepcopy(raw).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(raw.parameters(),lr=.001)
    codes = torch.randint(0,32,(100,49),generator=torch.Generator().manual_seed(901))
    durations = []
    for index in range(4):
        start = time.perf_counter()
        loss = train_batch(raw,optimizer,codes)
        o.update_ema(ema,raw)
        if index:durations.append(time.perf_counter()-start)
    return {"prior_parameters":sum(value.numel() for value in raw.parameters()),"warmup_updates":1,"timed_updates":3,
            "timed_batch_seconds":durations,"mean_batch_seconds":sum(durations)/3,
            "projected_training_seconds":sum(durations)/3*2400,"last_synthetic_nll":loss,"real_training_updates":0}

def preflight() -> dict:
    measured,ready = benchmark(),prepare()
    start = time.perf_counter()
    initial = evaluate(_new_model(),ready["inputs"]["validation_codes"])
    validation_seconds = time.perf_counter()-start
    return {**measured,**ready["source"],"initial_validation":initial,"validation_pass_seconds":validation_seconds,
            "projected_total_seconds_estimate":measured["projected_training_seconds"]+42*validation_seconds+30,
            "sampling_saving_overhead_assumption_seconds":30,"codec_parameters":11337,
            "codec_pretrained_on_54000_all_digits":True,"codec_training_holdout_overlap":0,
            "protected_hashes_verified":len(ready["protected"]),"status":"READY for review;real training remains OFF"}

def run(output: Path = OUTPUT) -> dict:
    if output.resolve() != OUTPUT.resolve():raise ValueError("Only code/fours_code_prior_v1 is authorized.")
    if output.exists():raise FileExistsError(output)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    ready = prepare()
    inputs,codec = ready["inputs"],ready["codec"]
    raw = _new_model()
    ema = copy.deepcopy(raw).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(raw.parameters(),lr=.001)
    declaration = {"config":CONFIG,**ready["source"],"prior_parameters":sum(value.numel() for value in raw.parameters()),
                   "codec_source_sha256":CODEC_PINS[str(CODEC_SOURCE)],"codec_cache_sha256":CODEC_PINS[str(CODEC_CACHE)],
                   "codec_state_sha256":CODEC_STATE,"codec_source_fingerprint":CODEC_FP,
                   "protected_assets_unchanged":ready["protected"],"official_test_images_loaded":False,"reserved_audit_banks_used":False,
                   **{name+"_sha256":d._tensor_sha256(value) for name,value in inputs.items()}}
    output.mkdir(parents=True,exist_ok=False)
    with (output/"declaration.json").open("x") as stream:json.dump(declaration,stream,indent=2,allow_nan=False)
    with (output/"declared_inputs.pt").open("xb") as stream:torch.save(inputs,stream)
    history,raw_states,ema_states,loss_ema = [],[],[],None
    started = time.perf_counter()
    with (output/"training.log").open("x",buffering=1) as log:
        def record(step):
            measured = {kind:evaluate(model,inputs["validation_codes"]) for kind,model in (("raw",raw),("ema",ema))}
            history.append({"step":step,"learning_rate":.001 if not step else o.learning_rate(step),"training_nll_ema":loss_ema,
                            **measured,"elapsed_seconds":time.perf_counter()-started})
            raw_state,ema_state = d.clone_state(raw),d.clone_state(ema)
            for state,bank in ((raw_state,raw_states),(ema_state,ema_states)):
                bank.append({"step":step,"state":state,"state_sha256":d._state_sha256(state)})
            with (output/f"checkpoint_{step:04d}.pt").open("xb") as stream:
                torch.save({"step":step,"raw_state":raw_state,"ema_state":ema_state,"optimizer":optimizer.state_dict(),
                            "metrics":history[-1],"global_rng_state":torch.get_rng_state().clone(),"declaration":declaration},stream)
            with (output/"progress.json").open("w") as stream:json.dump({"step":step,"history":history},stream,indent=2,allow_nan=False)
            message = f"CODE_PRIOR {step}/2400 | raw NLL {measured['raw']['nll_nats_per_token']:.6f} | EMA NLL {measured['ema']['nll_nats_per_token']:.6f} | {time.perf_counter()-started:.1f}s"
            print(message,flush=True);log.write(message+"\n")
        record(0)
        for step,indices in enumerate(inputs["batch_indices"],1):
            optimizer.param_groups[0]["lr"] = o.learning_rate(step)
            loss = train_batch(raw,optimizer,inputs["training_codes"][indices])
            o.update_ema(ema,raw)
            loss_ema = loss if loss_ema is None else .95*loss_ema+.05*loss
            if step%120 == 0:record(step)
    training_seconds = time.perf_counter()-started
    results = {}
    for kind,model in (("raw",raw),("ema",ema)):
        codes = generate_codes(model,inputs["generation_uniforms"])
        samples = decode_codes(codec,codes)
        p.save_grid(samples,output/(kind+"_all100.png"),f"CAUSAL CODE PRIOR {kind.upper()} final2400 / PRETRAINED OWN VQ CODEC / all100")
        results[kind] = {"codes":codes,"samples":samples,"code_copying":code_copying(codes,inputs["training_codes"],inputs["training_ids"]),
                         "pixel_nearest_training":p.nearest_training(samples,ready["training"])}
    data_helper.verify_hashes(ready["protected"])
    current,_ = dependencies()
    if current != ready["source"] or d._state_sha256(codec.state_dict()) != CODEC_STATE:raise ValueError("A frozen dependency or codec changed.")
    report = {**declaration,"history":history,"updates":2400,"training_seconds":training_seconds,"generation_seed":730041,"generation_count":100,
              "raw_code_copying":results["raw"]["code_copying"],"ema_code_copying":results["ema"]["code_copying"],
              "raw_diversity":results["raw"]["pixel_nearest_training"],"ema_diversity":results["ema"]["pixel_nearest_training"],
              "quality_gate":"PENDING whole100 raw/EMA review;pretrained codec pipeline,not accepted quality fix;NLL not diffusion MSE."}
    with (output/"pilot.pt").open("xb") as stream:
        torch.save({"report":report,"raw_checkpoints":raw_states,"ema_checkpoints":ema_states,"raw_codes":results["raw"]["codes"],
                    "ema_codes":results["ema"]["codes"],"raw_samples":results["raw"]["samples"],"ema_samples":results["ema"]["samples"],
                    "generation_noise":inputs["generation_noise"],"generation_uniforms":inputs["generation_uniforms"],
                    "training_ids":inputs["training_ids"],"validation_ids":inputs["validation_ids"]},stream)
    with (output/"metrics.json").open("x") as stream:json.dump(report,stream,indent=2,allow_nan=False)
    with (output/"freeze.json").open("x") as stream:
        json.dump({**ready["source"],"pilot_sha256":p.file_sha256(output/"pilot.pt"),"raw_state_sha256":raw_states[-1]["state_sha256"],
                   "ema_state_sha256":ema_states[-1]["state_sha256"],"codec_state_sha256":CODEC_STATE},stream,indent=2)
    print("CODE PRIOR FROZEN: "+str(output),flush=True)
    return report

def load_generator(state_kind: str = "raw") -> CodeGenerator:
    if state_kind not in ("raw","ema"):raise ValueError("Choose raw or ema.")
    current,_ = dependencies()
    freeze = json.loads((OUTPUT/"freeze.json").read_text())
    if any(freeze[key] != current[key] for key in current) or p.file_sha256(OUTPUT/"pilot.pt") != freeze["pilot_sha256"]:
        raise ValueError("Frozen code-prior provenance/cache changed.")
    cache = torch.load(OUTPUT/"pilot.pt",map_location="cpu",weights_only=True)
    report,bank = cache["report"],cache[state_kind+"_checkpoints"]
    if report["config"] != CONFIG or any(report[key] != current[key] for key in current) or [item["step"] for item in bank] != list(range(0,2401,120)):
        raise ValueError("Invalid code-prior checkpoint provenance.")
    data_helper.verify_hashes(report["protected_assets_unchanged"])
    if d._state_sha256(bank[-1]["state"]) != freeze[state_kind+"_state_sha256"]:raise ValueError("Final prior state changed.")
    prior = _new_model()
    prior.load_state_dict(bank[-1]["state"],strict=True)
    codec,_ = load_codec()
    return CodeGenerator(prior,codec)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",action="store_true")
    run() if parser.parse_args().train else print(json.dumps(preflight(),indent=2,allow_nan=False))

if __name__ == "__main__":main()
