"""Paired C8/C32 PixelCNN control/treatment in ONE verified CUDA runtime.

Parent architecture/masks/objective/schedule are frozen. Old torch2.15 CPU C8
remains a separate reference. Training/evaluation use deterministic CUDA fp32;
saved weights and all generation use the frozen parent-compatible CPU sampler.
Set CUBLAS_WORKSPACE_CONFIG=:4096:8 externally BEFORE process/CUDA startup.
Import performs no CUDA queries, I/O, RNG draws, or environment mutation.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path
import torch
from torch.nn import functional as F
import diffusion as d
import pilot_fours as p
import four_optimized as o
import four_pixelcnn as parent

FOLDER = d.ROOT/d.EPISODE
OUTPUT = FOLDER/"code/fours_pixelcnn_cuda_v1"
CPU_REFERENCE = FOLDER/"code/fours_pixelcnn_v1"
PINS = {str(FOLDER/"four_pixelcnn.py"):"3f4a24da237089c06a69a1aea8c25a5b28cf63f0fbc80888a1d8abe14585e88b",
        str(CPU_REFERENCE/"declared_inputs.pt"):"65382313e4d0f439d9ca0eba737505fda461e930986811d9e4f1813959d32ad5",
        str(CPU_REFERENCE/"pilot.pt"):"9f0639998f0e83d199226482e8add769679a1d31fa43f9afc4085f3fb0bffacb"}
CONFIG = {**{key:value for key,value in parent.CONFIG.items() if key!="channels"},
          "experiment":"four_pixelcnn_cuda_v1","paired_channels":[8,32],
          "device":"CUDA training/evaluation;CPU portable weights and parent cached generation",
          "expected_training_torch":"2.11.0+cu128","amp":False,"tf32":False,
          "cudnn_deterministic":True,"cudnn_benchmark":False,"cublas_workspace_config":":4096:8",
          "input_policy":"load frozen CPU C8 declared tensors;never regenerate old RNG across versions",
          "comparison":"C8 control vs C32 treatment on same new CUDA runtime;old CPU2.15 C8 is a separate reference"}

def validate_images(images:torch.Tensor,device:torch.device,binary:bool=False)->torch.Tensor:
    if (not isinstance(images,torch.Tensor) or images.dtype!=torch.float32 or images.device!=torch.device(device)
            or images.ndim!=4 or tuple(images.shape[1:])!=(1,28,28) or not len(images)
            or not bool(torch.isfinite(images).all())):
        raise ValueError("Expected finite nonempty same-device float32 N x1x28x28.")
    if binary and not bool(((images==0)|(images==1)).all()):raise ValueError("Binary BCE targets required.")
    return images

class DevicePixelCNN(parent.GatedPixelCNN):
    """Only validation changes; parent stacks, masks, head and forward math stay identical."""
    def forward_features(self,image:torch.Tensor)->dict:
        image=validate_images(image,self.initial_vertical.weight.device)
        pre=self.initial_vertical(image)
        vertical=parent.gate(pre)
        horizontal=parent.gate(self.initial_horizontal(image)+self.initial_vertical_to_horizontal(pre))
        for block in self.blocks:vertical,horizontal=block(vertical,horizontal)
        return {"input":image,"vertical":vertical,"horizontal":horizontal,"logits":self.head(horizontal)}

def _require_cublas_environment()->None:
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG")!=":4096:8":
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 externally before CUDA first use.")

def _fork_devices()->list[int]:
    # CPU-only builds never query CUDA. CUDA builds require the external guard first.
    if torch.version.cuda is None:return []
    _require_cublas_environment()
    return list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []

def _new_model(channels:int,device:str|torch.device="cpu",portable_parent:bool=False):
    if type(channels) is not int or channels not in (8,32):raise ValueError("Choose paired C8 or C32.")
    target=torch.device(device)
    if target.type not in ("cpu","cuda") or portable_parent and target.type!="cpu":raise ValueError("Invalid model device.")
    devices=_fork_devices()
    with torch.random.fork_rng(devices=devices):
        # manual_seed also resets CUDA RNGs, hence the OUTER all-device fork.
        torch.manual_seed(42)
        model=(parent.GatedPixelCNN(channels) if portable_parent else DevicePixelCNN(channels)).cpu().float()
        return model.to(target)

def configure_cuda()->dict:
    _require_cublas_environment()  # Must precede every CUDA availability/device query.
    if str(torch.__version__)!=CONFIG["expected_training_torch"]:raise RuntimeError("Use the declared torch2.11.0+cu128 environment.")
    if not torch.cuda.is_available():raise RuntimeError("Verified CUDA device is unavailable.")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    if torch.is_autocast_enabled():raise RuntimeError("AMP/autocast must be disabled.")
    properties=torch.cuda.get_device_properties(0)
    return {"torch":str(torch.__version__),"python":platform.python_version(),"cuda":torch.version.cuda,
            "cudnn":torch.backends.cudnn.version(),"device_name":properties.name,"device_index":0,
            "total_memory_bytes":properties.total_memory,"cublas_workspace_config":os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "dtype":"float32","amp":False,"matmul_tf32":torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32":torch.backends.cudnn.allow_tf32,"cudnn_deterministic":torch.backends.cudnn.deterministic,
            "cudnn_benchmark":torch.backends.cudnn.benchmark,"deterministic_algorithms":torch.are_deterministic_algorithms_enabled()}

def fingerprint()->dict:
    sources={"candidate":p.file_sha256(Path(__file__)),"parent":p.file_sha256(Path(parent.__file__)),
             "diffusion":p.file_sha256(Path(d.__file__)),"pilot_fours":p.file_sha256(Path(p.__file__)),
             "four_optimized":p.file_sha256(Path(o.__file__))}
    return {"sources_sha256":sources,"config_sha256":hashlib.sha256(d._json_bytes(CONFIG)).hexdigest(),
            "source_fingerprint":hashlib.sha256(d._json_bytes({"sources":sources,"config":CONFIG,"pins":PINS})).hexdigest()}

def verify_hashes(values:dict)->None:
    if any(p.file_sha256(Path(path))!=expected for path,expected in values.items()):raise ValueError("Frozen input hash changed.")

def prepare(manifest:Path|None=None)->dict:
    """Load stored tensors, validate against original archive, no shuffle/noise regeneration."""
    verify_hashes(PINS)
    reference=torch.load(CPU_REFERENCE/"pilot.pt",map_location="cpu",weights_only=True)
    report=reference["report"]
    if report["config"]!=parent.CONFIG:raise ValueError("Parent configuration changed.")
    expected_config=hashlib.sha256(d._json_bytes(parent.CONFIG)).hexdigest()
    if report["config_sha256"]!=expected_config:raise ValueError("Parent config fingerprint mismatch.")
    for name,digest in report["sources_sha256"].items():
        source=FOLDER/("four_pixelcnn.py" if name=="candidate" else name+".py")
        if p.file_sha256(source)!=digest:raise ValueError("Parent dependency source changed.")
    protected={**report["protected_assets_unchanged"],**PINS}
    verify_hashes(protected)
    inputs=torch.load(CPU_REFERENCE/"declared_inputs.pt",map_location="cpu",weights_only=True)
    required={"training_ids","validation_ids","batch_indices","generation_noise","training_binary","validation_binary"}
    if set(inputs)!=required:raise ValueError("Unexpected frozen tensor inventory.")
    for name,value in inputs.items():
        if value.device.type!="cpu" or d._tensor_sha256(value)!=report[name+"_sha256"]:raise ValueError("Stored tensor hash mismatch:"+name)
    train_ids,val_ids,batches=inputs["training_ids"],inputs["validation_ids"],inputs["batch_indices"]
    if (train_ids.dtype!=torch.long or val_ids.dtype!=torch.long or tuple(train_ids.shape)!=(5277,)
            or tuple(val_ids.shape)!=(565,) or batches.dtype!=torch.long or tuple(batches.shape)!=(2400,100)
            or not bool(((batches>=0)&(batches<5277)).all())
            or not bool(((torch.cat((train_ids,val_ids))>=0)&(torch.cat((train_ids,val_ids))<60000)).all())
            or len(train_ids.unique())!=5277 or len(val_ids.unique())!=565 or bool(torch.isin(train_ids,val_ids).any())):
        raise ValueError("Invalid frozen split/batch IDs.")
    clean,labels=d.load_mnist(d.ROOT,"train")  # Only original TRAIN archives are read.
    for name,ids in (("training_binary",train_ids),("validation_binary",val_ids)):
        validate_images(inputs[name],torch.device("cpu"),binary=True)
        if not bool((labels[ids]==4).all()) or not torch.equal(inputs[name],(clean[ids]>=.5).float()):
            raise ValueError("Stored binary targets differ from original unfiltered digit4 images.")
    validate_images(inputs["generation_noise"],torch.device("cpu"))
    if len(inputs["generation_noise"])!=100:raise ValueError("Need all100 frozen Gaussian starts.")
    if not torch.equal(reference["generation_noise"],inputs["generation_noise"]):raise ValueError("Parent noise tensors disagree.")
    watched=[Path(__file__),FOLDER/"test_four_pixelcnn_cuda.py"]
    if manifest is not None:
        manifest=manifest.resolve()
        if not manifest.is_file():raise FileNotFoundError(manifest)
        watched.append(manifest)
    protected.update({str(path):p.file_sha256(path) for path in watched})
    return {"source":fingerprint(),"protected":protected,"inputs":inputs,"training_gray":clean[train_ids].clone(),
            "manifest":None if manifest is None else str(manifest)}

def train_batch(model,optimizer,targets)->float:
    validate_images(targets,model.initial_vertical.weight.device,binary=True)
    model.train();optimizer.zero_grad(set_to_none=True)
    loss=F.binary_cross_entropy_with_logits(model(targets),targets)
    if not bool(torch.isfinite(loss)):raise ArithmeticError("Nonfinite CUDA pixel NLL.")
    loss.backward();optimizer.step()
    return loss.item()

def evaluate(model,targets)->dict:
    validate_images(targets,model.initial_vertical.weight.device,binary=True)
    was_training=model.training;model.eval();total=0.
    try:
        with torch.inference_mode():
            for start in range(0,len(targets),100):
                batch=targets[start:start+100]
                total+=F.binary_cross_entropy_with_logits(model(batch),batch,reduction="sum").item()
    finally:model.train(was_training)
    nll=total/targets.numel()
    return {"nll_nats_per_pixel":nll,"bits_per_pixel":nll/math.log(2),"bits_per_image":nll*784/math.log(2)}

def cpu_preflight(manifest:Path|None=None)->dict:
    ready=prepare(manifest)
    counts={str(channels):sum(value.numel() for value in _new_model(channels).parameters()) for channels in (8,32)}
    return {**ready["source"],"allocated_parameters":counts,"protected_hashes_verified":len(ready["protected"]),
            "frozen_inputs_sha256":PINS[str(CPU_REFERENCE/"declared_inputs.pt")],"data_regenerated":False,
            "real_training_updates":0,"status":"CPU preflight only;CUDA benchmarking requires main environment clearance"}

def benchmark_cuda(channels:int)->dict:
    runtime=configure_cuda()
    model=_new_model(channels,"cuda:0");ema=copy.deepcopy(model).eval().requires_grad_(False)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-4)
    # Synthetic workload only; no Gaussian bank is drawn.
    targets=(torch.rand((100,1,28,28),generator=torch.Generator().manual_seed(901))>=.5).float().to("cuda:0")
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();times=[]
    for index in range(4):
        torch.cuda.synchronize();started=time.perf_counter()
        loss=train_batch(model,optimizer,targets);o.update_ema(ema,model)
        torch.cuda.synchronize()
        if index:times.append(time.perf_counter()-started)
    maximum=torch.cuda.max_memory_allocated()
    return {"channels":channels,"runtime":runtime,"allocated_parameters":sum(value.numel() for value in model.parameters()),
            "warmup_updates":1,"timed_updates":3,"batch_seconds":times,"mean_batch_seconds":sum(times)/3,
            "projected_training_seconds":sum(times)/3*2400,"peak_allocated_bytes":maximum,"last_synthetic_nll":loss,
            "real_training_updates":0}

def cuda_preflight(manifest:Path|None=None)->dict:
    runtime=configure_cuda();ready=prepare(manifest);benchmarks=[]
    for channels in (8,32):
        measured=benchmark_cuda(channels)
        model=_new_model(channels,"cuda:0").eval().requires_grad_(False)
        validation=ready["inputs"]["validation_binary"].to("cuda:0")
        torch.cuda.synchronize();started=time.perf_counter();initial=evaluate(model,validation);torch.cuda.synchronize()
        seconds=time.perf_counter()-started
        measured.update(initial_validation=initial,validation_pass_seconds=seconds,
                        projected_total_seconds=measured["projected_training_seconds"]+42*seconds+30)
        benchmarks.append(measured)
        del model,validation;torch.cuda.empty_cache()
    return {**ready["source"],"runtime":runtime,"benchmarks":benchmarks,"environment_manifest":ready["manifest"],
            "protected_hashes_verified":len(ready["protected"]),"status":"GPU disposable benchmarks only;main must review before paired training"}

def _variant_folder(channels:int)->Path:
    if type(channels) is not int or channels not in (8,32):raise ValueError("Choose C8 or C32.")
    return OUTPUT/("c"+str(channels))

def cpu_snapshot(value):
    """Independent CPU-only tensor snapshot, including nested optimizer state."""
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {key:cpu_snapshot(item) for key,item in value.items()}
    if isinstance(value,list):return [cpu_snapshot(item) for item in value]
    if isinstance(value,tuple):return tuple(cpu_snapshot(item) for item in value)
    return copy.deepcopy(value)

def cpu_teacher_decision_check(model,samples,initial_noise)->dict:
    """Diagnostics only:never replace,filter or resample any cached output."""
    with torch.inference_mode():
        full=model(samples).double().sigmoid()
        expected=parent.bernoulli_quantile(full,parent.noise_to_uniforms(initial_noise))
    differences=expected!=samples
    per_image=differences.flatten(1).sum(1)
    return {"mismatches":int(differences.sum()),"pixels_checked":samples.numel(),
            "per_image_mismatches":per_image.tolist(),
            "one_based_affected_images":(torch.nonzero(per_image).flatten()+1).tolist()}

def _run_variant(channels,ready,runtime,gpu_inputs):
    output=_variant_folder(channels);output.mkdir(exist_ok=False)
    raw=_new_model(channels,"cuda:0");ema=copy.deepcopy(raw).eval().requires_grad_(False)
    optimizer=torch.optim.Adam(raw.parameters(),lr=.001,weight_decay=1e-4)
    declaration={"config":CONFIG,"channels":channels,"runtime":runtime,**ready["source"],
                 "protected_assets_unchanged":ready["protected"],"environment_manifest":ready["manifest"],
                 "parent_cpu_reference_sha256":PINS[str(CPU_REFERENCE/"pilot.pt")],
                 "official_test_images_loaded":False,"new_sampling_banks_drawn":False,
                 **{name+"_sha256":d._tensor_sha256(value) for name,value in ready["inputs"].items()}}
    with (output/"declaration.json").open("x") as stream:json.dump(declaration,stream,indent=2,allow_nan=False)
    history,raw_states,ema_states,loss_ema=[],[],[],None;started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    with (output/"training.log").open("x",buffering=1) as log:
        def record(step):
            measured={kind:evaluate(model,gpu_inputs["validation_binary"]) for kind,model in (("raw",raw),("ema",ema))}
            history.append({"step":step,"learning_rate":.001 if not step else o.learning_rate(step),"training_nll_ema":loss_ema,
                            **measured,"elapsed_seconds":time.perf_counter()-started})
            raw_state,ema_state=d.clone_state(raw),d.clone_state(ema)
            for state,bank in ((raw_state,raw_states),(ema_state,ema_states)):
                bank.append({"step":step,"state":state,"state_sha256":d._state_sha256(state)})
            with (output/f"checkpoint_{step:04d}.pt").open("xb") as stream:
                torch.save(cpu_snapshot({"step":step,"raw_state":raw_state,"ema_state":ema_state,"optimizer":optimizer.state_dict(),
                            "cpu_rng_state":torch.get_rng_state(),"cuda_rng_states":torch.cuda.get_rng_state_all(),
                            "metrics":history[-1],"declaration":declaration}),stream)
            with (output/"progress.json").open("w") as stream:json.dump({"step":step,"history":history},stream,indent=2,allow_nan=False)
            message=f"CUDA_C{channels} {step}/2400 | raw NLL {measured['raw']['nll_nats_per_pixel']:.6f} | EMA {measured['ema']['nll_nats_per_pixel']:.6f} | {time.perf_counter()-started:.1f}s"
            print(message,flush=True);log.write(message+"\n")
        record(0)
        for step,indices in enumerate(gpu_inputs["batch_indices"],1):
            optimizer.param_groups[0]["lr"]=o.learning_rate(step)
            loss=train_batch(raw,optimizer,gpu_inputs["training_binary"][indices]);o.update_ema(ema,raw)
            loss_ema=loss if loss_ema is None else .95*loss_ema+.05*loss
            if step%120==0:record(step)
    torch.cuda.synchronize();training_seconds=time.perf_counter()-started;maximum=torch.cuda.max_memory_allocated();results={}
    for kind,bank in (("raw",raw_states),("ema",ema_states)):
        cpu_model=_new_model(channels,"cpu",portable_parent=True).eval().requires_grad_(False)
        cpu_model.load_state_dict(bank[-1]["state"],strict=True)
        samples=parent.generate(cpu_model,ready["inputs"]["generation_noise"])["samples"]
        teacher_check=cpu_teacher_decision_check(cpu_model,samples,ready["inputs"]["generation_noise"])
        mismatches=teacher_check["mismatches"]
        p.save_grid(samples,output/(kind+"_all100.png"),f"CUDA paired C{channels} {kind.upper()} final2400 / CPU SAMPLING / BINARY all100")
        results[kind]={"samples":samples,"teacher_decision_mismatches":mismatches,
                       "teacher_decision_diagnostics":teacher_check,
                       "diversity":p.nearest_training(samples,ready["training_gray"])}
    verify_hashes(ready["protected"])
    if fingerprint()!=ready["source"]:raise ValueError("Source/config changed during paired run.")
    report={**declaration,"history":history,"updates":2400,"training_seconds":training_seconds,"peak_allocated_bytes":maximum,
            "sampling_runtime":{"torch":str(torch.__version__),"device":"cpu","sampler":"frozen parent RasterCache"},
            "raw_diversity":results["raw"]["diversity"],"ema_diversity":results["ema"]["diversity"],
            "raw_teacher_mismatches":results["raw"]["teacher_decision_mismatches"],"ema_teacher_mismatches":results["ema"]["teacher_decision_mismatches"],
            "raw_teacher_decision_diagnostics":results["raw"]["teacher_decision_diagnostics"],
            "ema_teacher_decision_diagnostics":results["ema"]["teacher_decision_diagnostics"],
            "sampler_consistency_passed":all(results[kind]["teacher_decision_mismatches"]==0 for kind in ("raw","ema")),
            "quality_gate":"PENDING whole100 raw/EMA review;paired new-runtime capacity comparison only;old CPU2.15 is separate."}
    with (output/"pilot.pt").open("xb") as stream:
        torch.save({"report":report,"raw_checkpoints":raw_states,"ema_checkpoints":ema_states,
                    "raw_samples":results["raw"]["samples"],"ema_samples":results["ema"]["samples"],
                    "generation_noise":ready["inputs"]["generation_noise"]},stream)
    with (output/"metrics.json").open("x") as stream:json.dump(report,stream,indent=2,allow_nan=False)
    with (output/"freeze.json").open("x") as stream:
        json.dump({**ready["source"],"channels":channels,"pilot_sha256":p.file_sha256(output/"pilot.pt"),
                   "raw_state_sha256":raw_states[-1]["state_sha256"],"ema_state_sha256":ema_states[-1]["state_sha256"],
                   "sampler_consistency_passed":report["sampler_consistency_passed"]},stream,indent=2)
    if not report["sampler_consistency_passed"]:
        raise AssertionError("CPU sampler mismatch;both complete raw/EMA banks,PNGs,metrics and freeze were preserved at "+str(output))
    return report

def run_pair(output:Path=OUTPUT,manifest:Path|None=None)->dict:
    if output.resolve()!=OUTPUT.resolve():raise ValueError("Only the declared paired CUDA root is permitted.")
    if output.exists():raise FileExistsError(output)
    runtime=configure_cuda();ready=prepare(manifest)
    gpu_inputs={name:ready["inputs"][name].to("cuda:0") for name in ("training_binary","validation_binary","batch_indices")}
    output.mkdir(parents=True,exist_ok=False)
    with (output/"declaration.json").open("x") as stream:
        json.dump({"config":CONFIG,**ready["source"],"runtime":runtime,"protected_assets_unchanged":ready["protected"]},stream,indent=2)
    with (output/"declared_inputs.pt").open("xb") as stream:torch.save(ready["inputs"],stream)
    reports={}
    for channels in (8,32):
        reports[str(channels)]=_run_variant(channels,ready,runtime,gpu_inputs)
        torch.cuda.empty_cache()
    verify_hashes(ready["protected"])
    with (output/"paired_metrics.json").open("x") as stream:json.dump(reports,stream,indent=2,allow_nan=False)
    return reports

def load_generator(channels:int,state_kind:str="raw"):
    """Read-only CPU loader; no optimizer or CUDA training, all RNGs preserved."""
    output=_variant_folder(channels)
    if state_kind not in ("raw","ema"):raise ValueError("Choose raw or ema.")
    verify_hashes(PINS);current=fingerprint();freeze=json.loads((output/"freeze.json").read_text())
    if freeze["channels"]!=channels or any(freeze[key]!=current[key] for key in current) or p.file_sha256(output/"pilot.pt")!=freeze["pilot_sha256"]:
        raise ValueError("Frozen CUDA generator provenance changed.")
    cache=torch.load(output/"pilot.pt",map_location="cpu",weights_only=True);report=cache["report"];bank=cache[state_kind+"_checkpoints"]
    if report.get("raw_teacher_mismatches")!=0 or report.get("ema_teacher_mismatches")!=0:
        raise ValueError("Sampler mismatch report is not eligible for generator loading.")
    if report["config"]!=CONFIG or report["channels"]!=channels or any(report[key]!=current[key] for key in current) or [entry["step"] for entry in bank]!=list(range(0,2401,120)):
        raise ValueError("Invalid paired checkpoint/config provenance.")
    verify_hashes(report["protected_assets_unchanged"])
    if d._state_sha256(bank[-1]["state"])!=freeze[state_kind+"_state_sha256"]:raise ValueError("Final CPU tensor state changed.")
    model=_new_model(channels,"cpu",portable_parent=True).eval().requires_grad_(False)
    model.load_state_dict(bank[-1]["state"],strict=True)
    return model

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group();modes.add_argument("--benchmark-cuda",action="store_true");modes.add_argument("--train",action="store_true")
    parser.add_argument("--manifest",type=Path)
    args=parser.parse_args()
    result=run_pair(manifest=args.manifest) if args.train else cuda_preflight(args.manifest) if args.benchmark_cuda else cpu_preflight(args.manifest)
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":main()
