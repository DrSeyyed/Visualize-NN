"""Second predeclared recipe: supervised32-step repair plus stable longer runs.

The original model and pilot stay byte-frozen. Only training unroll/objective
change. The split, occurrence schedule, initializer and scored tasks are reused.
Variable-length private43 consumption changes later training corruptions; this
is not claimed as a single-random-variable controlled A/B comparison.
"""
import torch

import nca

CONFIG = {**nca.CONFIG, 'training_steps': [32, 48, 64],
          'loss': '.5*(maskedMSE32+maskedMSEfinal)+.1*maskedMSE(final,detach(output32))',
          'rationale': 'first pilot repaired at32 but drifted at64; explicitly supervise both endpoints',
          'initialization_and_fixed_tasks': 'identical to first pilot; no new data or inspection order'}


def train_step(model, optimizer, clean, rng):
    observed, known = nca.corrupt(clean, rng)
    steps = CONFIG['training_steps'][int(torch.randint(3, (1,), generator=rng))]
    updates = nca.draw_updates(steps, len(clean), rng)
    device = next(model.parameters()).device
    observed, known, target = (v.to(device) for v in (observed, known, clean))
    model.train()
    optimizer.zero_grad(set_to_none=True)
    result = nca.rollout(model, observed, known, updates.to(device), record=tuple(sorted({32, steps})))
    mid, final = result['snapshots'][32], result['output']
    hole, count = 1 - known, (1 - known).sum()
    early = ((mid - target).square() * hole).sum() / count
    late = ((final - target).square() * hole).sum() / count
    consistency = ((final - mid.detach()).square() * hole).sum() / count
    loss = .5 * (early + late) + .1 * consistency
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('Nonfinite multistage objective; optimizer not advanced.')
    loss.backward()
    if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
        raise FloatingPointError('Missing/nonfinite gradient; optimizer not advanced.')
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return {'loss': float(loss.detach()), 'ca_steps': steps, 'mse32': float(early.detach()),
            'mse_final': float(late.detach()), 'consistency': float(consistency.detach())}
