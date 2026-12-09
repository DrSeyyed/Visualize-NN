"""Matched-capacity convolutional VAE architecture comparison to frozen dense VAE.

Fresh weights, no pretrained codec. Exactly the same binary observations,
unit-weight analytic KL, one-sample reconstruction estimator, seeds, batches,
LR/Adam/EMA and decoder-MEAN generation as the dense baseline. Default preflight;
real2400-update training requires main review and an explicit --train launch.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
import torch
from torch import nn
import diffusion as d
import pilot_fours as p
import four_optimized as o
import four_global_mlp as helper
import four_vae as base

FOLDER = d.ROOT / d.EPISODE
OUTPUT = FOLDER / "code/fours_conv_vae_v1"
BASE_SOURCE_SHA256 = "f9f8e86db98b3f8fe6c711e2e0d49bb80e4e4878d1f642ba6177f5a9ecf18494"
BASE_CACHE_SHA256 = "b39bde96b8761722cad014b0fec71025ec63a879f8da9035207ff560c0356fa8"
CONFIG = {**base.CONFIG,"experiment":"fours_conv_vae_v1",
          "architecture":"Conv1to16k4s2p1-ReLU-Conv16to32k4s2p1-ReLU-Flatten1568-Linear64-ReLU->mu8,logvar8;8-64-ReLU-1568-ReLU-reshape32x7x7-ConvTranspose32to16k4s2p1-ReLU-ConvTranspose16to1k4s2p1rawlogits"}
binary_images = base.binary_images
loss_terms = base.loss_terms
train_batch = base.train_batch
evaluate = base.evaluate
generate = base.generate

class ConvVAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1,16,4,2,1),nn.ReLU(),
                                     nn.Conv2d(16,32,4,2,1),nn.ReLU(),nn.Flatten(),
                                     nn.Linear(1568,64),nn.ReLU())
        self.mu,self.logvar = nn.Linear(64,8),nn.Linear(64,8)
        self.decoder = nn.Sequential(nn.Linear(8,64),nn.ReLU(),nn.Linear(64,1568),nn.ReLU(),
                                     nn.Unflatten(1,(32,7,7)),nn.ConvTranspose2d(32,16,4,2,1),
                                     nn.ReLU(),nn.ConvTranspose2d(16,1,4,2,1))

    def forward_features(self,images:torch.Tensor,epsilon:torch.Tensor)->dict[str,torch.Tensor]:
        images = binary_images(images)
        if epsilon.shape != (len(images),8) or epsilon.dtype != torch.float32 or epsilon.device.type != "cpu" or not bool(torch.isfinite(epsilon).all()):
            raise ValueError("Expected finite CPU float32 Nx8 reparameterization noise.")
        hidden = self.encoder(images)
        mu,logvar = self.mu(hidden),self.logvar(hidden)
        z = mu+(.5*logvar).exp()*epsilon
        return {"mu":mu,"logvar":logvar,"z":z,"logits":self.decoder(z)}

    def generate(self,noise:torch.Tensor)->dict[str,torch.Tensor]:
        return generate(self,noise)

def _new_model()->ConvVAE:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return ConvVAE().cpu().float()

def _bind(parent_record:dict,protected:dict)->tuple[dict,dict]:
    if p.file_sha256(Path(base.__file__)) != BASE_SOURCE_SHA256:
        raise ValueError("Frozen dense VAE source changed.")
    if p.file_sha256(base.OUTPUT/"pilot.pt") != BASE_CACHE_SHA256:
        raise ValueError("Frozen dense VAE cache changed.")
    watched = [Path(__file__),FOLDER/"test_four_conv_vae.py",base.OUTPUT/"pilot.pt",
               base.OUTPUT/"freeze.json",base.OUTPUT/"declared_inputs.pt"]
    protected = {**protected,**{str(path):p.file_sha256(path) for path in watched}}
    sources = {"candidate":p.file_sha256(Path(__file__)),"four_vae":BASE_SOURCE_SHA256,
               **{name:value for name,value in parent_record["sources_sha256"].items() if name!="candidate"}}
    record = {"sources_sha256":sources,"config_sha256":hashlib.sha256(d._json_bytes(CONFIG)).hexdigest(),
              "source_fingerprint":hashlib.sha256(d._json_bytes({"sources":sources,"config":CONFIG,"base_cache":BASE_CACHE_SHA256})).hexdigest()}
    helper.verify_hashes(protected)
    return record,protected

def provenance()->tuple[dict,dict]:
    parent_record,protected = base.provenance()
    return _bind(parent_record,protected)

def prepare()->dict:
    ready = base.prepare()
    ready["source"],ready["protected"] = _bind(ready["source"],ready["protected"])
    original = torch.load(base.OUTPUT/"declared_inputs.pt",map_location="cpu",weights_only=True)
    if any(not torch.equal(value,original[name]) for name,value in ready["inputs"].items()):
        raise ValueError("Convolutional/dense VAE inputs must match exactly.")
    return ready

def benchmark() -> dict:
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = _new_model()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    targets = torch.rand((100, 1, 28, 28), generator=torch.Generator().manual_seed(901)).ge(.5).float()
    generator, timings = torch.Generator().manual_seed(902), []
    for index in range(4):
        start = time.perf_counter()
        train_batch(model, optimizer, targets, generator)
        o.update_ema(ema, model)
        if index:
            timings.append(time.perf_counter() - start)
    return {'parameters': sum(value.numel() for value in model.parameters()), 'warmup_updates': 1, 'timed_updates': 3,
            'mean_batch_seconds': sum(timings) / 3, 'projected_training_seconds': sum(timings) / 3 * 2400,
            'real_training_updates': 0}


def preflight() -> dict:
    measured, ready = benchmark(), prepare()
    start = time.perf_counter()
    initial = evaluate(_new_model(), ready['inputs']['validation_binary'], ready['inputs']['validation_epsilon'])
    seconds = time.perf_counter() - start
    return {**measured, **ready['source'], 'initial_validation': initial, 'protected_hashes_verified': len(ready['protected']),
            'forecast_total_seconds_estimate': measured['projected_training_seconds'] + 42 * seconds + 20,
            'saving_overhead_assumption_seconds': 20, 'status': 'Preflight only; no real training'}


def run(output: Path = OUTPUT) -> dict:
    if output.resolve() != OUTPUT.resolve():
        raise ValueError('Only the declared VAE pilot directory is permitted.')
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    ready = prepare()
    inputs = ready['inputs']
    raw = _new_model()
    ema = copy.deepcopy(raw).eval().requires_grad_(False)
    optimizer, generator = torch.optim.Adam(raw.parameters(), lr=.001), torch.Generator().manual_seed(43)
    declaration = {'config': CONFIG, **ready['source'], 'parameters': sum(value.numel() for value in raw.parameters()),
                   'protected_assets_unchanged': ready['protected'], 'official_test_loaded': False, 'reserved730043_used': False,
                   **{name + '_sha256': d._tensor_sha256(value) for name, value in inputs.items()}}
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'declaration.json').open('x') as stream:
        json.dump(declaration, stream, indent=2, allow_nan=False)
    with (output / 'declared_inputs.pt').open('xb') as stream:
        torch.save(inputs, stream)
    history, banks, loss_ema = [], {'raw': [], 'ema': []}, None
    started = time.perf_counter()
    with (output / 'training.log').open('x', buffering=1) as log:
        def record(step):
            measured = {kind: evaluate(model, inputs['validation_binary'], inputs['validation_epsilon'])
                        for kind, model in (('raw', raw), ('ema', ema))}
            history.append({'step': step, 'training_negative_elbo_ema': loss_ema, **measured,
                            'elapsed_seconds': time.perf_counter() - started})
            states = {}
            for kind, model in (('raw', raw), ('ema', ema)):
                state = d.clone_state(model)
                banks[kind].append({'step': step, 'state': state, 'state_sha256': d._state_sha256(state)})
                states[kind] = state
            with (output / f'checkpoint_{step:04d}.pt').open('xb') as stream:
                torch.save({'step': step, 'states': states, 'optimizer': optimizer.state_dict(),
                            'training_rng_state': generator.get_state(), 'metrics': history[-1], 'declaration': declaration}, stream)
            with (output / 'progress.json').open('w') as stream:
                json.dump({'step': step, 'history': history}, stream, indent=2, allow_nan=False)
            message = f"CONV_VAE {step}/2400 | RAW -ELBO {measured['raw']['negative_elbo_nats_per_image']:.4f} | EMA {measured['ema']['negative_elbo_nats_per_image']:.4f} | {time.perf_counter()-started:.1f}s"
            print(message, flush=True)
            log.write(message + '\n')
        record(0)
        for step, indices in enumerate(inputs['batch_indices'], 1):
            optimizer.param_groups[0]['lr'] = o.learning_rate(step)
            loss = train_batch(raw, optimizer, inputs['training_binary'][indices], generator)
            o.update_ema(ema, raw)
            loss_ema = loss if loss_ema is None else .95 * loss_ema + .05 * loss
            if step % 120 == 0:
                record(step)
    training_seconds = time.perf_counter() - started
    samples = {kind: generate(model, inputs['generation_noise'])['means'] for kind, model in (('raw', raw), ('ema', ema))}
    for kind, values in samples.items():
        p.save_grid(values, output / (kind + '_all100.png'), f'CONV_VAE {kind.upper()} final2400 / PRIOR z -> DECODER MEANS / NOT BINARY SAMPLES')
    helper.verify_hashes(ready['protected'])
    if provenance()[0] != ready['source']:
        raise ValueError('Frozen convolutional VAE provenance changed during training.')
    report = {**declaration, 'history': history, 'training_seconds': training_seconds, 'updates': 2400,
              'raw_diversity': p.nearest_training(samples['raw'], ready['training_gray']),
              'ema_diversity': p.nearest_training(samples['ema'], ready['training_gray']),
              'interpretation': 'Prior latent samples displayed as conditional decoder means, not full Bernoulli image samples.',
              'quality_gate': 'PENDING whole100 review; no claim of improvement or accuracy.'}
    with (output / 'pilot.pt').open('xb') as stream:
        torch.save({'report': report, 'raw_checkpoints': banks['raw'], 'ema_checkpoints': banks['ema'],
                    'raw_samples': samples['raw'], 'ema_samples': samples['ema'], 'generation_noise': inputs['generation_noise']}, stream)
    with (output / 'metrics.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    with (output / 'freeze.json').open('x') as stream:
        json.dump({**ready['source'], 'pilot_sha256': p.file_sha256(output / 'pilot.pt'),
                   **{kind + '_state_sha256': banks[kind][-1]['state_sha256'] for kind in banks}}, stream, indent=2)
    print('CONV_VAE FROZEN: ' + str(output), flush=True)
    return report


def load_generator(kind: str = 'raw') -> ConvVAE:
    if kind not in ('raw', 'ema'):
        raise ValueError('Choose raw or ema.')
    current, _ = provenance()
    freeze = json.loads((OUTPUT / 'freeze.json').read_text())
    if any(freeze[key] != current[key] for key in current) or p.file_sha256(OUTPUT / 'pilot.pt') != freeze['pilot_sha256']:
        raise ValueError('Frozen convolutional VAE cache or source changed.')
    cache = torch.load(OUTPUT / 'pilot.pt', map_location='cpu', weights_only=True)
    if cache['report']['config'] != CONFIG:
        raise ValueError('Frozen convolutional VAE config changed.')
    helper.verify_hashes(cache['report']['protected_assets_unchanged'])
    bank = cache[kind + '_checkpoints']
    if [entry['step'] for entry in bank] != list(range(0, 2401, 120)) or d._state_sha256(bank[-1]['state']) != freeze[kind + '_state_sha256']:
        raise ValueError('Frozen final convolutional VAE state changed.')
    model = _new_model().eval().requires_grad_(False)
    model.load_state_dict(bank[-1]['state'], strict=True)
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true')
    run() if parser.parse_args().train else print(json.dumps(preflight(), indent=2, allow_nan=False))
