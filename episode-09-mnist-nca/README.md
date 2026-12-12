# Episode 09: self-repairing handwritten digits

Status: **local 4K films complete and verified**, with the sound version selected
in the separate private-upload plan. The
title is *Watch a Neural Network Repair Handwritten Digits | Neural Cellular
Automata | 4K*.

## Current development status

The first fixed 2,400-update run is complete and independently audited. Its
32-step missing MSE is **0.0678064 / 0.0689888**, versus harmonic-fill
**0.141087 / 0.142569**, on the two declared tasks. However, its 64-step errors
rise to **0.180448 / 0.177262**. It therefore **fails** the predeclared persistence
gate and is not approved for the film. All original source and result bytes
remain frozen in `code/pilot_v1/`.

A separate [persistent training recipe](./persistent.py) and
[runner](./persistent_pilot.py) now train the same model for 32, 48 or 64 steps.
The objective is the average missing MSE at step 32 and the endpoint, plus
0.1 times endpoint-to-detached-step32 consistency MSE. The split, initializer,
occurrence schedule, two scored tasks and all 100 inspection examples are
identical to the first run. Variable unroll lengths consume different amounts
of the private training stream, so this is not a claim of a one-random-variable
controlled A/B comparison. Eight additional synthetic contract tests pass in
both runtimes, including exact objective weighting and a real 64-step backward.

The second run recorded another 2,400 updates under `code/persistent_v1/`.
The approved film replays those 2,400 actual states; the preceding
2,400-update development run remains disclosed. A full-film exporter requires
both the numerical gate and a matching whole-gallery visual review. No upload,
commit or push is authorized automatically by this development workflow.

### Approved persistent result

The persistent run completed all 2,400 updates in 724.3 seconds including final
checks and previews. At 32 steps, missing MSE is **0.0657278836 / 0.0667760971**
on the two fixed 512-image tasks: **53.4% / 53.2% lower** than harmonic fill.
At 64 steps it improves to **0.0630056312 / 0.0635591591**, resolving the first
pilot's measured drift within the checked horizon. Known-pixel error is exactly
zero by architectural clamping. No official test images were used.

The independent [persistent audit](./audit_persistent.py) verified all 2,401 named
states and their uniqueness, regenerated every fixed input/mask/schedule exactly,
recomputed all 21 checkpoint scores and both final 32/64-step tasks, independently
aggregated the actual missing pixels, and exactly replayed all 100 probe
trajectories. All original-run bytes remain unchanged. The ignored audit report
is `code/persistent_v1_independent_audit.json`.

The main reviewer inspected all 100 observation/harmonic/NCA/target comparisons
and all 20 trajectories, approving a small educational demonstration while
retaining ambiguous and imperfect repairs. The visual review is separately
recorded in `code/persistent_v1_visual_review.json`, bound to completed report
SHA `808544d22c968fd3b96f0446ebd69cc50aba5be3b99bc5b28d670fc2e889c1ab`.

The [five-code-cell notebook](./training.ipynb) passed a headless run against the
completed cache; saved notebook bytes and empty output fields were preserved.
It displays actual loss curves, every fixed example, repair trajectories and
the first probe's 16 cell-state maps. There are 39 base-model tests, 8 persistent
objective tests, 8 replay tests, 4 export-guard tests and 4 soundtrack tests.

### Movie and soundtrack

Completed local movies: [with original music](./video/mnist_nca_repair_100s_4k_ambient_unique.mp4)
and [silent](./video/mnist_nca_repair_100s_4k.mp4). Both have **2,400 frames,
100.000 seconds, 24fps, native3840x2160**. Full decoding passed without errors.
The AAC matches the original master bit for bit; the silent video's encoded
H.264 stream matches the sound version. First/middle/final frames were extracted
from the finished MP4 and visually checked. All16 earlier audio files remain
unchanged. The ignored verification report is `code/4k_production_verification.json`.

The [native replay](../rendering/adapters_nca.py) uses each RAW state once and
recomputes the 32-step repair on CPU with the prescribed probe/update masks.
Probes rotate in original order every 24 frames. Actual snapshots at 8/16/24
steps are displayed alongside observation, NCA32, clean reference and known mask.
Reference images and digit labels are never inference inputs.

All 8,960 learned connection weights appear as signed curves; all 144 learned
biases have a separate strip. Cyan/coral encode sign, bend shows magnitude, and
brightness combines magnitude with change since the previous batch, using fixed
scales across the run. The fixed 486 identity/Sobel coefficients are explicitly
not learned. Separate state maps are activations after 32 updates, not weights.
Live/Best measures fixed-monitor64 missing MSE; gold markers score 512 held-out
images every 120 batches. Training-objective EMA is a distinct multistage loss.

Original sample-free music: **Where Light Returns**. The separate
[Episode09 soundtrack generator](../audio/episode09_soundtrack.py) binds its own
bytes plus the immutable eight-episode core and complete nine-profile dictionary.
The master presents at 100.000 seconds, 48kHz stereo AAC-LC, about -19.91 LUFS.
Neither the previous generator nor any earlier master was changed.

From repository root, after the completed cache and approved review exist:

~~~powershell
& '.\.venv\Scripts\python.exe' -B -m rendering.render_nca_4k --preview
& '.\.venv\Scripts\python.exe' -B -m rendering.render_nca_4k --export
~~~

The exporter creates `video/mnist_nca_repair_100s_4k_ambient_unique.mp4` and a
stream-identical silent `video/mnist_nca_repair_100s_4k.mp4`. It refuses existing
outputs, copies the original AAC, encodes 3840x2160 H.264 at a 40Mbps target in
BT709 limited range, decodes the whole film for errors and checks source/cache/
review/audio fingerprints. It never uploads, pushes or publishes.

This is an educational conditional-inpainting adaptation of
[Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/), not a
new architecture or a reproduction of that paper's seed-growth experiment.
The model repairs damaged examples of **all ten MNIST digits**, rather than
learning one fixed target or generating digits unconditionally.

## The local update rule

[nca.py](./nca.py) is standalone: it imports no model, loader, cache or provenance
chain from earlier episodes. Each of 784 cells has 16 dynamic values: one visible
intensity and 15 hidden channels. Two additional static planes provide the
damaged observation and a binary known/missing mask.

Fixed identity, horizontal Sobel/8 and vertical Sobel/8 filters read each
channel's 3x3 neighborhood with zero padding. The resulting 54 values feed a
shared **54 -> 128 ReLU -> 16** pointwise network. Its bounded residual update is
`state + 0.1*tanh(rule(perception))*update_mask`. Independent Bernoulli(0.5)
update masks give asynchronous cell updates. The **same** learned rule operates
at every spatial position and CA step.

There are **9,104 learned parameters**: 8,960 weights and 144 biases. The 486
fixed perception-buffer values are not trainable and must not be counted as
learned weight curves. There is no alive-cell mask, class-label input, learned
codec, pretrained model, dropout layer or clean-target channel.

Visible pixels are clamped exactly to the observation after every update.
Only the missing-region estimate is free to change. This is deliberate
conditioning, not proof the model learned to preserve known pixels. Unlike an
autonomous seed-grown NCA, it continues to receive the observation and mask.
The intensity remains in[0,1]; an explicit hard-clip implementation keeps
derivative1 at exact0/1 and zero strictly outside. Tests caught a runtime-specific
zero-boundary gradient problem in a plain clamp before any real training.

## Data, damage and optimization

Checksum-verified original MNIST training archives provide a private42 shuffled
**54,000 training / 6,000 held-out** split. The official test archives are never
opened during this pilot. Labels select balanced inspection probes and annotate
the gallery; they never enter the model or optimizer.

Each image loses one **6..10-pixel square**, centered on a uniformly chosen
ink pixel (`clean>=0.2`); blank synthetic images use the center. Thus the holes
actually remove strokes instead of predominantly testing black background.
This uses clean pixels to define the corruption task, not as inference inputs.
Both baselines receive exactly the same observation and mask as the NCA.
Inference cannot guarantee the original stroke when damage removes ambiguous
information; pixel MSE can favor blurred conditional averages.

Adam uses betas(0.9,0.999), eps1e-8, no weight decay and global gradient clipping
at1. Learning rate is0.001 through batch1,200, then cosine-decays to0.00001 at
batch2,400. Each batch randomly uses16,24 or32 CA steps and fresh private43
damage/update masks. The loss is total missing-pixel squared error divided by
the actual missing-pixel count, not an unweighted mean of per-image losses.

Private seeds are fixed before training:

| Purpose | Seed |
| --- | --- |
| CPU model initialization / independent split / independent shuffle | 42 |
| Training corruption, unroll choice, stochastic updates | 43 |
| First held-out damage / cell-update masks | 44 / 45 |
| Second held-out damage / cell-update masks | 46 / 47 |
| Inspection damage / cell-update masks | 48 / 49 |

The two scoring tasks contain the **same first512 held-out images**, with
independent fixed damage/update patterns. The live monitor is the first64 rows
of the first task. Inspection uses a disjoint100 images: first two per digit
after the scoring rows, followed by the first80 remaining rows. Every one of
those100 appears in the final comparison, without filtering or ranking.

## Predeclared quality gate

- At32 CA steps, missing-region MSE must beat a64-iteration four-neighbor Jacobi
  harmonic-fill baseline by at least10% on **both**512-image tasks, and beat the
  unchanged damaged observation.
- Visible-pixel maximum error must remain exactly0 (an architectural invariant).
- At64 CA steps, missing MSE must be no more than1.25 times the32-step error
  plus0.0001. This is an extra rollout-stability diagnostic, not a claim of
  unlimited-time convergence.
- Inspect **all100** comparisons and the first20 fixed repair trajectories.
  Passing an MSE threshold is not semantic recognition accuracy or proof that
  every reconstructed digit is correct. The human visual verdict is separate.

Before training, the two damaged-input baselines measured0.3074326174834107 and
0.30869822683238185 missing MSE. Harmonic64 measured0.14108677695428307 and
0.14256930319120587. There are32,958 and33,707 scored missing pixels respectively.
Both task inputs are recorded before optimization.

## Recording, checks and local use

[pilot.py](./pilot.py) records **every** actual RAW state0..2,400 in a lossless
float32 memory map, including fixed buffers. This is2,400 full batches of100
images, with no interpolated weights, held intro or early stopping. Those
states can later support the standard24fps,100-second film without retraining.
An existing output root is refused, not overwritten or silently restarted.

The original CPU and declared CUDA-wheel CPU runs each passed all39 synthetic
[contract tests](./test_nca.py). They cover private initialization/RNG streams,
fixed filters, exact observed anchors, locality, target non-leakage, damage and
schedule integrity, masked-count weighting, rollout prefixes, finite gradients,
real Adam updates and the explicit clamp-boundary derivative. Editor diagnostics
were clear before training. CUDA synthetic benchmarking used about2.3GiB peak
allocated memory; steady32-step training updates took about0.19seconds.

~~~powershell
# From repository root: CPU fixtures, no datasets or GPU calls.
& '.\.venv\Scripts\python.exe' -B -m unittest discover -s episode-09-mnist-nca -p test_nca.py -v

# Explicit pilot in the existing declared GPU environment.
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
& '.\.venv-cuda\Scripts\python.exe' -B episode-09-mnist-nca/pilot.py --benchmark --gpu-released
& '.\.venv-cuda\Scripts\python.exe' -B episode-09-mnist-nca/pilot.py --train --authorized --gpu-released
~~~

The ignored `code/pilot_v1/` folder contains:

- `declaration.json`: configuration, frozen model/runner/test hashes and archive
  hashes, written before training.
- `inputs.pt`: exact occurrence schedule, split IDs, fixed scoring/inspection
  tasks, masks and probe order, using native CPU tensors.
- `weights.npy`: all2,401 float32 states (9,590 values per state:9,104 learned
  parameters plus486 fixed filter values), and `metrics.npz`: actual per-batch
  training loss, monitor loss and512-image checkpoints every120 batches.
- `checkpoint_0000.pt` through `checkpoint_2400.pt`:21 RAW/Adam/private43 records.
- `final.pt`: final RAW state and actual100-probe trajectories. Output/state
  at32 steps are aligned;64-step output/state are explicitly separate.
- `all100_heldout_comparison.png`: observation / harmonic / NCA32 / target.
- `first20_repair_trajectories.png`: two predeclared handwriting styles per digit
  at0,4,8,16,24,32,64 steps, plus the target.
- `report.json`: all2,401 named-state hashes, measured task results, artifact
  hashes, timing and the quantitative gate. Visual review initially says pending.

Generated artifacts remain local and ignored. Earlier episode sources, movies,
masters and caches are untouched. This pilot does not render, upload, publish,
commit, push, regenerate old media or install packages.
