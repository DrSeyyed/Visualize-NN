"""Small scratch VAE baseline. Generated previews are decoder means, not bits.

Binary targets (>=.5); one-sample Bernoulli reconstruction term plus analytic
unit-weight Gaussian KL. No VQ/pretrained codec, clean-conditioned generation,
image selection, official test images or import-time RNG/I/O. Default preflight.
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
from torch.nn import functional as F

import diffusion as d
import pilot_fours as p
import four_optimized as o
import four_global_mlp as helper

OUTPUT = d.ROOT / d.EPISODE / 'code/fours_vae_v1'
CONFIG = {'experiment': 'fours_vae_v1', 'architecture': '784-128-64->mu8,logvar8;8-64-128-784',
          'activation': 'ReLU', 'observation': 'Bernoulli over deterministic pixels>=0.5',
          'prior': 'N(0,I8)', 'loss': 'BCE sum784/image + analytic diagonal Gaussian KL sum8/image;beta1',
          'training_estimator': 'one fresh q reparameterization draw/image/update from private seed43',
          'validation_estimator': 'one fixed q draw/image from first8 original filtered seed44 noise coordinates',
          'generation': 'first8 known730041 Gaussian coordinates -> decoder probability MEANS,not sampled bits',
          'seed': 42, 'shuffle_seed': 42, 'training_noise_seed': 43, 'binary_threshold': .5,
          'training_count': 5277, 'validation_count': 565, 'updates': 2400, 'batch_size': 100,
          'checkpoint_every': 120, 'optimizer': 'Adam', 'weight_decay': 0., 'lr_schedule': 'o.learning_rate',
          'parameter_ema_decay': .995, 'generation_seed': 730041, 'generation_count': 100,
          'cpu_threads': 4, 'dtype': 'float32', 'device': 'cpu', 'deterministic_algorithms': True}
HELPER_SHA = 'bf609b5c60c42b90a4a2cfd9db2b95720ab8f3bdb4b19c35c94cbbb68e0fb6fd'


class SmallVAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.mu, self.logvar = nn.Linear(64, 8), nn.Linear(64, 8)
        self.decoder = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 784))

    def forward_features(self, images: torch.Tensor, epsilon: torch.Tensor) -> dict[str, torch.Tensor]:
        images = binary_images(images)
        if epsilon.shape != (len(images), 8) or epsilon.dtype != torch.float32 or epsilon.device.type != 'cpu' or not bool(torch.isfinite(epsilon).all()):
            raise ValueError('Expected finite CPU float32 Nx8 reparameterization noise.')
        hidden = self.encoder(images.flatten(1))
        mu, logvar = self.mu(hidden), self.logvar(hidden)
        z = mu + (.5 * logvar).exp() * epsilon
        return {'mu': mu, 'logvar': logvar, 'z': z, 'logits': self.decoder(z).reshape_as(images)}


def binary_images(images: torch.Tensor) -> torch.Tensor:
    images = d._images(images)
    if not bool(((images == 0) | (images == 1)).all()):
        raise ValueError('VAE observation targets must be binary; threshold outside model.')
    return images


def _new_model() -> SmallVAE:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return SmallVAE().cpu().float()


def loss_terms(features: dict[str, torch.Tensor], targets: torch.Tensor) -> dict[str, torch.Tensor]:
    targets = binary_images(targets)
    reconstruction = F.binary_cross_entropy_with_logits(features['logits'], targets, reduction='sum') / len(targets)
    kl = .5 * (features['mu'].square() + features['logvar'].exp() - 1 - features['logvar']).sum() / len(targets)
    return {'negative_elbo_nats_per_image': reconstruction + kl,
            'reconstruction_nats_per_image': reconstruction, 'kl_nats_per_image': kl}


def train_batch(model: SmallVAE, optimizer: torch.optim.Optimizer,
                targets: torch.Tensor, generator: torch.Generator) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    epsilon = torch.randn((len(targets), 8), generator=generator)
    losses = loss_terms(model.forward_features(targets, epsilon), targets)
    if not all(bool(torch.isfinite(value)) for value in losses.values()):
        raise ArithmeticError('Nonfinite VAE objective.')
    losses['negative_elbo_nats_per_image'].backward()
    optimizer.step()
    return losses['negative_elbo_nats_per_image'].item()


def evaluate(model: SmallVAE, targets: torch.Tensor, epsilon: torch.Tensor) -> dict:
    was_training = model.training
    model.eval()
    sums = {name: 0. for name in ('reconstruction_nats_per_image', 'kl_nats_per_image')}
    try:
        with torch.inference_mode():
            for start in range(0, len(targets), 100):
                batch = targets[start:start + 100]
                values = loss_terms(model.forward_features(batch, epsilon[start:start + 100]), batch)
                for name in sums:
                    sums[name] += values[name].item() * len(batch)
    finally:
        model.train(was_training)
    result = {name: value / len(targets) for name, value in sums.items()}
    result['negative_elbo_nats_per_image'] = sum(result.values())
    return result


def generate(model: SmallVAE, noise: torch.Tensor) -> dict[str, torch.Tensor]:
    noise = d._images(noise)
    z = noise.flatten(1)[:, :8].clone()
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            means = model.decoder(z).sigmoid().reshape(-1, 1, 28, 28)
    finally:
        model.train(was_training)
    return {'means': means, 'latent': z}


def provenance() -> tuple[dict, dict]:
    _, protected = helper.dependencies()
    if p.file_sha256(Path(helper.__file__)) != HELPER_SHA:
        raise ValueError('Frozen data helper changed.')
    folder = d.ROOT / d.EPISODE
    # PixelCNN is a separate active preflight, deliberately excluded here.
    watched = [Path(__file__), folder / 'test_four_vae.py', folder / 'four_code_prior.py',
               folder / 'code/fours_code_prior_v1/pilot.pt', folder / 'code/fours_code_prior_v1/freeze.json',
               folder / 'four_attention_unet.py', folder / 'code/fours_attention_unet_v1/pilot.pt']
    protected = {**protected, **{str(path): p.file_sha256(path) for path in watched}}
    sources = {'candidate': p.file_sha256(Path(__file__)), 'data_helper': HELPER_SHA,
               **{name: p.file_sha256(folder / (name + '.py')) for name in helper.PINS}}
    record = {'sources_sha256': sources, 'config_sha256': hashlib.sha256(d._json_bytes(CONFIG)).hexdigest(),
              'source_fingerprint': hashlib.sha256(d._json_bytes({'sources': sources, 'config': CONFIG})).hexdigest()}
    helper.verify_hashes(protected)
    return record, protected


def prepare() -> dict:
    ready = helper.prepare()
    source, protected = provenance()
    inputs = ready['inputs']
    declaration = {key: inputs[key] for key in ('training_ids', 'validation_ids', 'batch_indices', 'generation_noise')}
    declaration.update(training_binary=ready['training'].ge(.5).float(),
                       validation_binary=ready['validation'].ge(.5).float(),
                       validation_epsilon=inputs['validation_noise'].flatten(1)[:, :8].clone())
    return {'source': source, 'protected': protected, 'inputs': declaration, 'training_gray': ready['training']}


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
            message = f"VAE {step}/2400 | RAW -ELBO {measured['raw']['negative_elbo_nats_per_image']:.4f} | EMA {measured['ema']['negative_elbo_nats_per_image']:.4f} | {time.perf_counter()-started:.1f}s"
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
        p.save_grid(values, output / (kind + '_all100.png'), f'VAE {kind.upper()} final2400 / PRIOR z -> DECODER MEANS / NOT BINARY SAMPLES')
    helper.verify_hashes(ready['protected'])
    if provenance()[0] != ready['source']:
        raise ValueError('Frozen VAE provenance changed during training.')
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
    print('VAE FROZEN: ' + str(output), flush=True)
    return report


def load_generator(kind: str = 'raw') -> SmallVAE:
    if kind not in ('raw', 'ema'):
        raise ValueError('Choose raw or ema.')
    current, _ = provenance()
    freeze = json.loads((OUTPUT / 'freeze.json').read_text())
    if any(freeze[key] != current[key] for key in current) or p.file_sha256(OUTPUT / 'pilot.pt') != freeze['pilot_sha256']:
        raise ValueError('Frozen VAE cache or source changed.')
    cache = torch.load(OUTPUT / 'pilot.pt', map_location='cpu', weights_only=True)
    if cache['report']['config'] != CONFIG:
        raise ValueError('Frozen VAE config changed.')
    helper.verify_hashes(cache['report']['protected_assets_unchanged'])
    bank = cache[kind + '_checkpoints']
    if [entry['step'] for entry in bank] != list(range(0, 2401, 120)) or d._state_sha256(bank[-1]['state']) != freeze[kind + '_state_sha256']:
        raise ValueError('Frozen final VAE state changed.')
    model = _new_model().eval().requires_grad_(False)
    model.load_state_dict(bank[-1]['state'], strict=True)
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true')
    run() if parser.parse_args().train else print(json.dumps(preflight(), indent=2, allow_nan=False))
