"""Unconditional binary gated PixelCNN feasibility pilot; default is preflight.

Design reference:https://arxiv.org/abs/1606.05328 (vertical/horizontal stacks).
Representation changes to clean>=.5, with no image filtering. No codec/pretraining,
spatial normalization, attention or target shift. Main selected C8 with unchanged
ten blocks/masks/dilations. C32 is available only as an explicit disposable benchmark.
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
import four_global_mlp as data_helper

FOLDER = d.ROOT/d.EPISODE
OUTPUT = FOLDER/"code/fours_pixelcnn_v1"
DILATIONS = (1,2,4,1,2,4,1,2,4,8)
CONFIG = {"experiment":"four_pixelcnn_v1","family":"gated_vertical_horizontal_PixelCNN",
          "channels":8,"residual_blocks":10,"dilations":list(DILATIONS),"initial_kernel":[7,7],
          "initial_vertical_mask":"A:strictly previous rows","initial_horizontal_mask":"A:strictly left",
          "block_vertical_mask":"B:previous and current feature row","block_horizontal_mask":"B:left and center feature",
          "mask_dtype":"bool","gates":"tanh(a)*sigmoid(b)","representation":"clean>=0.5 deterministic binary,no image filtering",
          "normalization":None,"pretrained_weights":False,"loss":"Bernoulli BCEwithlogits averaged over784pixels",
          "optimizer":"Adam","weight_decay":1e-4,"learning_rate_schedule":"o.learning_rate","ema_decay":.995,
          "updates":2400,"batch_size":100,"checkpoint_every":120,"seed":42,"shuffle_seed":42,
          "training_count":5277,"validation_count":565,"generation_seed":730041,"generation_count":100,
          "sampling":"all784 passed Gaussian values->float64GaussianCDF; raster Bernoulli inverseCDF;all-zero initial prefix",
          "cpu_threads":4,"dtype":"float32","device":"cpu","deterministic_algorithms":True}

class MaskedConv(nn.Conv2d):
    def __init__(self,incoming:int,outgoing:int,kernel:tuple,stack:str,kind:str,dilation:int=1):
        if stack not in ("vertical","horizontal") or kind not in ("A","B"):raise ValueError("Invalid mask.")
        super().__init__(incoming,outgoing,kernel,padding=(kernel[0]//2*dilation,kernel[1]//2*dilation),dilation=dilation)
        mask = torch.zeros_like(self.weight,dtype=torch.bool)
        if stack == "vertical":mask[:,:,:kernel[0]//2+(kind=="B"),:] = True
        else:mask[:,:,:,:kernel[1]//2+(kind=="B")] = True
        self.register_buffer("mask",mask)

    def forward(self,x):
        return F.conv2d(x,self.weight*self.mask,self.bias,self.stride,self.padding,self.dilation,self.groups)

def gate(value):
    a,b = value.chunk(2,dim=1)
    return a.tanh()*b.sigmoid()

class GatedBlock(nn.Module):
    def __init__(self,channels:int,dilation:int):
        super().__init__()
        self.vertical = MaskedConv(channels,2*channels,(3,3),"vertical","B",dilation)
        self.horizontal = MaskedConv(channels,2*channels,(1,3),"horizontal","B",dilation)
        self.vertical_to_horizontal = nn.Conv2d(2*channels,2*channels,1)
        self.horizontal_residual = nn.Conv2d(channels,channels,1)

    def forward(self,vertical,horizontal):
        pre = self.vertical(vertical)
        return gate(pre),horizontal+self.horizontal_residual(gate(self.horizontal(horizontal)+self.vertical_to_horizontal(pre)))

class GatedPixelCNN(nn.Module):
    def __init__(self,channels:int=8):
        super().__init__()
        if channels not in (8,32):raise ValueError("Only selected C8 or explicit disposable C32 benchmark.")
        self.channels = channels
        self.initial_vertical = MaskedConv(1,2*channels,(7,7),"vertical","A")
        self.initial_horizontal = MaskedConv(1,2*channels,(1,7),"horizontal","A")
        self.initial_vertical_to_horizontal = nn.Conv2d(2*channels,2*channels,1)
        self.blocks = nn.ModuleList([GatedBlock(channels,dilation) for dilation in DILATIONS])
        self.head = nn.Sequential(nn.ReLU(),nn.Conv2d(channels,channels,1),nn.ReLU(),nn.Conv2d(channels,1,1))

    def forward_features(self,image:torch.Tensor)->dict:
        image = d._images(image)
        pre = self.initial_vertical(image)
        vertical = gate(pre)
        horizontal = gate(self.initial_horizontal(image)+self.initial_vertical_to_horizontal(pre))
        for block in self.blocks:vertical,horizontal = block(vertical,horizontal)
        return {"input":image,"vertical":vertical,"horizontal":horizontal,"logits":self.head(horizontal)}

    def forward(self,image):return self.forward_features(image)["logits"]

    def generate(self,initial_noise):return generate(self,initial_noise)

def _new_model(channels:int|None=None)->GatedPixelCNN:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return GatedPixelCNN(CONFIG["channels"] if channels is None else channels).cpu().float()

def noise_to_uniforms(noise):
    return .5*(1+torch.erf(d._images(noise).double()/math.sqrt(2)))

def bernoulli_quantile(probabilities,uniforms):
    if (probabilities.shape != uniforms.shape or probabilities.dtype != torch.float64 or uniforms.dtype != torch.float64
            or probabilities.device.type != "cpu" or uniforms.device.type != "cpu"
            or not bool(torch.isfinite(probabilities).all()) or not bool(torch.isfinite(uniforms).all())
            or not bool(((probabilities>=0)&(probabilities<=1)).all()) or not bool(((uniforms>=0)&(uniforms<=1)).all())):
        raise ValueError("Expected aligned finite float64 CPU probabilities/uniforms in[0,1].")
    upper = torch.nextafter(torch.ones_like(uniforms),torch.zeros_like(uniforms))
    return (torch.minimum(uniforms,upper)>=1-probabilities).float()

class RasterCache:
    """Exact receptive-field cache:vertical rows once,horizontal pixels in order."""
    def __init__(self,model,batch):
        self.model = model
        self.vertical = [torch.zeros(batch,model.channels,28,28) for _ in range(11)]

    @staticmethod
    def row(conv,image,y):
        ph,pw = conv.padding;dh,dw = conv.dilation;kh,kw = conv.kernel_size
        padded = F.pad(image,(pw,pw,ph,ph))
        slab = padded[:,:,y:y+(kh-1)*dh+1,:]
        return F.conv2d(slab,conv.weight*conv.mask,conv.bias,dilation=(dh,dw))

    @staticmethod
    def column(conv,row,x):
        dilation = conv.dilation[1];padding = conv.padding[1];kernel = conv.kernel_size[1]
        patch = F.pad(row,(padding,padding))[:,:,x:x+(kernel-1)*dilation+1]
        return F.conv1d(patch,(conv.weight*conv.mask)[:,:,0,:],conv.bias,dilation=dilation).squeeze(-1)

    def begin_row(self,image,y):
        model = self.model
        pre = self.row(model.initial_vertical,image,y)
        self.vertical[0][:,:,y,:] = gate(pre).squeeze(2)
        self.contexts = [model.initial_vertical_to_horizontal(pre).squeeze(2)]
        for index,block in enumerate(model.blocks):
            pre = self.row(block.vertical,self.vertical[index],y)
            self.vertical[index+1][:,:,y,:] = gate(pre).squeeze(2)
            self.contexts.append(block.vertical_to_horizontal(pre).squeeze(2))
        self.horizontal = [torch.zeros(len(image),model.channels,28) for _ in range(11)]

    def pixel(self,image,y,x):
        model = self.model
        hidden = gate(self.column(model.initial_horizontal,image[:,:,y,:],x)+self.contexts[0][:,:,x])
        self.horizontal[0][:,:,x] = hidden
        for index,block in enumerate(model.blocks):
            pre = self.column(block.horizontal,self.horizontal[index],x)+self.contexts[index+1][:,:,x]
            residual = F.linear(gate(pre),block.horizontal_residual.weight[:,:,0,0],block.horizontal_residual.bias)
            hidden = hidden+residual
            self.horizontal[index+1][:,:,x] = hidden
        hidden = F.relu(F.linear(F.relu(hidden),model.head[1].weight[:,:,0,0],model.head[1].bias))
        return F.linear(hidden,model.head[3].weight[:,:,0,0],model.head[3].bias).squeeze(1)

def cached_teacher_logits(model,image):
    was_training = model.training;model.eval()
    try:
        with torch.inference_mode():
            cache = RasterCache(model,len(image));logits = torch.empty_like(image)
            for y in range(28):
                cache.begin_row(image,y)
                for x in range(28):logits[:,0,y,x] = cache.pixel(image,y,x)
    finally:model.train(was_training)
    return logits

def generate(model,initial_noise):
    uniforms = noise_to_uniforms(initial_noise)
    image = torch.zeros_like(initial_noise)
    was_training = model.training;model.eval()
    try:
        with torch.inference_mode():
            cache = RasterCache(model,len(image))
            for y in range(28):
                cache.begin_row(image,y)
                for x in range(28):
                    probabilities = cache.pixel(image,y,x).double().sigmoid()
                    image[:,0,y,x] = bernoulli_quantile(probabilities,uniforms[:,0,y,x])
    finally:model.train(was_training)
    return {"samples":image,"uniforms":uniforms}

def dependencies():
    _,protected = data_helper.dependencies()
    if p.file_sha256(Path(data_helper.__file__)) != "bf609b5c60c42b90a4a2cfd9db2b95720ab8f3bdb4b19c35c94cbbb68e0fb6fd":raise ValueError("Frozen helper changed.")
    watched = [*FOLDER.glob("*.py"),*sorted((FOLDER/"code").glob("fours_*/pilot.pt"))]
    protected.update({str(path):p.file_sha256(path) for path in watched})
    sources = {"candidate":p.file_sha256(Path(__file__)),**{name:p.file_sha256(FOLDER/(name+".py")) for name in (*data_helper.PINS,"four_global_mlp")}}
    fingerprint = {"sources_sha256":sources,"config_sha256":hashlib.sha256(d._json_bytes(CONFIG)).hexdigest(),
                   "source_fingerprint":hashlib.sha256(d._json_bytes({"sources":sources,"config":CONFIG})).hexdigest()}
    return fingerprint,protected

def prepare():
    ready = data_helper.prepare()
    source,protected = dependencies()
    inputs = {name:ready["inputs"][name] for name in ("training_ids","validation_ids","batch_indices","generation_noise")}
    inputs.update(training_binary=(ready["training"]>=.5).float(),validation_binary=(ready["validation"]>=.5).float())
    return {"source":source,"protected":protected,"inputs":inputs,"training_clean":ready["training"]}

def train_batch(model,optimizer,images):
    d._images(images)
    if not bool(((images==0)|(images==1)).all()):raise ValueError("BCE targets must be deterministic binary images.")
    model.train();optimizer.zero_grad(set_to_none=True)
    loss = F.binary_cross_entropy_with_logits(model(images),images)
    if not bool(torch.isfinite(loss)):raise ArithmeticError("Nonfinite pixel NLL.")
    loss.backward();optimizer.step()
    return loss.item()

def evaluate(model,images):
    was_training = model.training;model.eval();total = 0.
    try:
        with torch.inference_mode():
            for start in range(0,len(images),100):
                target = images[start:start+100]
                total += F.binary_cross_entropy_with_logits(model(target),target,reduction="sum").item()
    finally:model.train(was_training)
    nll = total/images.numel()
    return {"nll_nats_per_pixel":nll,"bits_per_pixel":nll/math.log(2),"bits_per_image":nll*784/math.log(2)}

def benchmark(channels=8):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    model = _new_model(channels);ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-4)
    images = (torch.rand((100,1,28,28),generator=torch.Generator().manual_seed(901))>=.5).float()
    times = []
    for index in range(4):
        start = time.perf_counter();loss = train_batch(model,optimizer,images);o.update_ema(ema,model)
        if index:times.append(time.perf_counter()-start)
    model.eval();eval_times = []
    with torch.inference_mode():
        zeros = torch.zeros(100,1,28,28)
        for index in range(4):
            start = time.perf_counter();model(zeros)
            if index:eval_times.append(time.perf_counter()-start)
    return {"channels":channels,"allocated_parameters_including_masked_coefficients":sum(value.numel() for value in model.parameters()),
            "warmup_updates":1,"timed_updates":3,"batch_seconds":times,"mean_batch_seconds":sum(times)/3,
            "projected_training_seconds":sum(times)/3*2400,"mean_full100_eval_seconds":sum(eval_times)/3,
            "naive_two_banks_784_full_forwards_seconds":sum(eval_times)/3*784*2,"last_synthetic_nll":loss,"real_training_updates":0}

def preflight():
    measured = [benchmark(CONFIG["channels"])]
    ready = prepare();start = time.perf_counter()
    initial = evaluate(_new_model(),ready["inputs"]["validation_binary"])
    validation_seconds = time.perf_counter()-start
    for item in measured:
        item["naive_total_seconds_estimate"] = item["projected_training_seconds"]+42*validation_seconds+item["naive_two_banks_784_full_forwards_seconds"]+30
    return {"benchmarks":measured,**ready["source"],"initial_validation":initial,"validation_pass_seconds":validation_seconds,
            "generation_implementation":"cached raster;naive784-full-forward extrapolation also reported;cached/full equality tested",
            "configured_candidate_channels":CONFIG["channels"],"selection":"C8 selected by main;C32 only via explicit benchmark(32)",
            "protected_hashes_verified":len(ready["protected"]),"status":"READY for main resource/model review;no real training"}

def run(output:Path=OUTPUT):
    if output.resolve()!=OUTPUT.resolve():raise ValueError("Only code/fours_pixelcnn_v1 is authorized.")
    if output.exists():raise FileExistsError(output)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    ready = prepare();inputs = ready["inputs"];raw = _new_model();ema = copy.deepcopy(raw).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(raw.parameters(),lr=.001,weight_decay=1e-4)
    declaration = {"config":CONFIG,**ready["source"],"allocated_parameters":sum(value.numel() for value in raw.parameters()),
                   "protected_assets_unchanged":ready["protected"],"official_test_images_loaded":False,"reserved_audit_banks_used":False,
                   **{name+"_sha256":d._tensor_sha256(value) for name,value in inputs.items()}}
    output.mkdir(parents=True,exist_ok=False)
    with (output/"declaration.json").open("x") as stream:json.dump(declaration,stream,indent=2,allow_nan=False)
    with (output/"declared_inputs.pt").open("xb") as stream:torch.save(inputs,stream)
    history,raw_states,ema_states,loss_ema = [],[],[],None;started = time.perf_counter()
    with (output/"training.log").open("x",buffering=1) as log:
        def record(step):
            measured = {kind:evaluate(model,inputs["validation_binary"]) for kind,model in (("raw",raw),("ema",ema))}
            history.append({"step":step,"learning_rate":.001 if not step else o.learning_rate(step),"training_nll_ema":loss_ema,**measured,"elapsed_seconds":time.perf_counter()-started})
            raw_state,ema_state = d.clone_state(raw),d.clone_state(ema)
            for state,bank in ((raw_state,raw_states),(ema_state,ema_states)):bank.append({"step":step,"state":state,"state_sha256":d._state_sha256(state)})
            with (output/f"checkpoint_{step:04d}.pt").open("xb") as stream:torch.save({"step":step,"raw_state":raw_state,"ema_state":ema_state,"optimizer":optimizer.state_dict(),"metrics":history[-1],"declaration":declaration},stream)
            with (output/"progress.json").open("w") as stream:json.dump({"step":step,"history":history},stream,indent=2,allow_nan=False)
            message = f"PIXELCNN {step}/2400 | raw NLL {measured['raw']['nll_nats_per_pixel']:.6f} | EMA NLL {measured['ema']['nll_nats_per_pixel']:.6f} | {time.perf_counter()-started:.1f}s"
            print(message,flush=True);log.write(message+"\n")
        record(0)
        for step,indices in enumerate(inputs["batch_indices"],1):
            optimizer.param_groups[0]["lr"] = o.learning_rate(step)
            loss = train_batch(raw,optimizer,inputs["training_binary"][indices]);o.update_ema(ema,raw)
            loss_ema = loss if loss_ema is None else .95*loss_ema+.05*loss
            if step%120==0:record(step)
    training_seconds = time.perf_counter()-started;results = {}
    for kind,model in (("raw",raw),("ema",ema)):
        samples = generate(model,inputs["generation_noise"])["samples"]
        p.save_grid(samples,output/(kind+"_all100.png"),f"GATED PIXELCNN C{CONFIG['channels']} {kind.upper()} final2400 / BINARY / all100")
        results[kind] = {"samples":samples,"nearest":p.nearest_training(samples,ready["training_clean"])}
    data_helper.verify_hashes(ready["protected"]);current,_=dependencies()
    if current!=ready["source"]:raise ValueError("Source/config changed during training.")
    report = {**declaration,"history":history,"updates":2400,"training_seconds":training_seconds,"generation_seed":730041,"generation_count":100,
              "raw_diversity":results["raw"]["nearest"],"ema_diversity":results["ema"]["nearest"],"quality_gate":"PENDING whole100 raw/EMA review;binary representation and Adam weight_decay change explicit;NLL is not accuracy."}
    with (output/"pilot.pt").open("xb") as stream:torch.save({"report":report,"raw_checkpoints":raw_states,"ema_checkpoints":ema_states,"raw_samples":results["raw"]["samples"],"ema_samples":results["ema"]["samples"],"generation_noise":inputs["generation_noise"],"training_ids":inputs["training_ids"],"validation_ids":inputs["validation_ids"]},stream)
    with (output/"metrics.json").open("x") as stream:json.dump(report,stream,indent=2,allow_nan=False)
    with (output/"freeze.json").open("x") as stream:json.dump({**ready["source"],"pilot_sha256":p.file_sha256(output/"pilot.pt"),"raw_state_sha256":raw_states[-1]["state_sha256"],"ema_state_sha256":ema_states[-1]["state_sha256"]},stream,indent=2)
    return report

def load_generator(state_kind="raw"):
    if state_kind not in ("raw","ema"):raise ValueError("Choose raw or ema.")
    source,_=dependencies();freeze=json.loads((OUTPUT/"freeze.json").read_text())
    if any(freeze[key]!=source[key] for key in source) or p.file_sha256(OUTPUT/"pilot.pt")!=freeze["pilot_sha256"]:raise ValueError("Frozen provenance/cache changed.")
    cache=torch.load(OUTPUT/"pilot.pt",map_location="cpu",weights_only=True);bank=cache[state_kind+"_checkpoints"]
    if cache["report"]["config"]!=CONFIG or [entry["step"] for entry in bank]!=list(range(0,2401,120)):raise ValueError("Invalid checkpoint sequence/config.")
    data_helper.verify_hashes(cache["report"]["protected_assets_unchanged"])
    if d._state_sha256(bank[-1]["state"])!=freeze[state_kind+"_state_sha256"]:raise ValueError("Final tensor state changed.")
    model=_new_model().eval().requires_grad_(False);model.load_state_dict(bank[-1]["state"],strict=True)
    return model

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--train",action="store_true")
    run() if parser.parse_args().train else print(json.dumps(preflight(),indent=2,allow_nan=False))

if __name__=="__main__":main()
