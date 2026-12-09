# Episode 08: A Transformer learns handwritten 4s

**Watch a Transformer Learn Handwritten 4s | Masked Diffusion | 4K**

## Current film: masked categorical diffusion

On 9 December 2026 the user approved the masked categorical RAW sample grid
for Episode 08. This is a production choice, not a claim that it beat residual
baseline B on whole-bank generation quality. The original comparison, its
no-promotion gate, source pins and every earlier movie are retained unchanged.

The active model is [four_masked_diffusion.py](./four_masked_diffusion.py):
16 gray levels plus MASK, 2x2 patches (196 tokens), a 128-wide bidirectional
Transformer with four blocks and four attention heads, and **864,480 parameters**.
At time t each pixel is visible with probability t. Training minimizes summed
cross entropy at masked pixels divided by their actual count. Sampling starts
all masked, makes 64 posterior categorical predictions, reveals each pixel once,
and never replaces a revealed value. It uses no class conditioning, pretrained
model, learned codec, temperature adjustment or sample rejection.

This is a simplified educational absorbing-mask posterior/path adaptation;
it is not the full published D3PM variational objective or a reproduction of
the discrete-flow-matching reference solver. The primary references and complete
prototype evidence are in [the masked trial section](#masked-categorical-diffusion).

### Exact recording and film standard

[masked_film.py](./masked_film.py) repeats the **same** frozen 2,400-update recipe
and original occurrence schedule: batch size 100, private CPU42 initialization,
private43 training corruption, identical Adam/LR/EMA, and no new seed or data
search. Every one of the original 21 checkpoint boundaries must match **RAW,
EMA, Adam and private43 bits exactly** before recording is accepted. All 2,401
RAW states, including the unencoded initial reference, are retained losslessly
in a float32 memory-mapped array. No weights or measured losses are interpolated.

All 5,277 class-4 training images remain in the original split. All 565 held-out
fours remain excluded from training; the official MNIST test set is not loaded.
The live monitor uses the first 100 held-out rows with the existing private44
fixed corruption. Gold checkpoints evaluate all 565 held-out rows every 120
updates. These are posterior CE in nats per masked pixel, **not classification
accuracy, exact image likelihood, or semantic generation-quality scores**.

The completed recording matches **21/21** prototype RAW/EMA/Adam/private43
boundaries. Final full-validation CE is **0.3872491256204818**; final fixed100
monitor CE is **0.38786082040656716**. The independent
`code/masked_film_recorded_validation_audit.json` checks every one of the 2,401
state hashes and recomputes 24 monitor values plus all 21 full-validation values
exactly, using the original declared Torch2.11/CUDA float32 runtime. This audit
adds no training updates, new noise bank, official-test evaluation or selection.

The film advances through post-update states 1..2,400 exactly once: **3840x2160,
24 fps, 100 seconds, 240,000 image presentations**, without held intro/result
cards. Each frame runs the actual frozen CPU sampler at that frame's weights;
the original known100 noise bank rotates in order every 24 frames. The random
streams are derived from all bytes of each existing noise row, not freshly drawn
or curated. Five actual snapshots show reveal steps 0/16/32/48/64.

### Reading the visuals

- Curves depict all **8,192 output-head weights** (128 hidden components to
  64 patch-pixel/category logits). They are parameters, not attention maps or
  per-image activations. Sign determines cyan/coral; bend and brightness encode
  signed magnitude on a fixed scale.
- The separate complete atlas maps **all 864,480 parameters**, including
  embeddings, positions, Transformer matrices, normalization and biases.
  It does not imply every parameter is drawn as a curve.
- Live/Best is fixed-monitor CE (lower is better). Full-validation gold markers
  and smoothed stochastic training-batch CE have distinct labels.
- Different random starts and imperfect outputs remain visible. A good-looking
  sample grid is not a guarantee that every generated digit is legible.

Original soundtrack: **Shapes in the Mist**, the existing sample-free Episode08
master. The AAC stream is copied, never regenerated or re-encoded. The silent
master contains the exact same encoded video stream.

### Local use

The active companion [training_masked.ipynb](./training_masked.ipynb) reads and
checks the recorded evidence; it never trains or writes preview files by default.
The earlier [training.ipynb](./training.ipynb) remains an immutable historical
Gaussian-diffusion notebook, not the active masked-film notebook.

~~~powershell
# Only needed to create a NEW full recording; existing output is never replaced.
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
& '..\.venv-cuda\Scripts\python.exe' -B masked_film.py record --authorized --gpu-released
& '..\.venv-cuda\Scripts\python.exe' -B masked_film.py sample
& '..\.venv-cuda\Scripts\python.exe' -B masked_film.py verify
# Run these from the repository root (the renderer uses the original CPU env).
& '.\.venv\Scripts\python.exe' -B -m rendering.render_masked_4k --preview
& '.\.venv\Scripts\python.exe' -B -m rendering.render_masked_4k --export
~~~

The new output stem is `mnist_masked_diffusion_connections_100s_4k`, with
sound and silent MP4s under `video/`. The ignored full recording is
`code/masked_film_v1/`; `code/masked_4k_production_verification.json` records
frame, resolution, timing, cache, soundtrack, video and protected-old-media hashes.
Rendering alone is local: it never uploads, publishes, commits or pushes.

**Completed and verified:** both local movies contain 2,400 frames at 24fps,
100.000 seconds and native 3840x2160. The entire sound film decodes without
errors; the silent film has the identical encoded video stream. The original
Episode08 AAC stream and both earlier movies are byte-for-byte unchanged.
Encoded first/middle/final frames were extracted and visually inspected.
All 28 focused recording/adapter/export checks passed, including the real cache
without skips, and all five active notebook code cells passed against that cache
in a headless execution harness. Saved notebook outputs remain empty.

### Cleanup and publication preparation

On 9 December 2026, 408 unused development `.pt`, `.png` and `.log` files
(4,501,719,019 bytes, about 4.2 GiB) were moved to the Windows Recycle Bin.
Every file in the active recording's source, protected and artifact maps was
retained, and the 23 real-cache adapter/export checks passed again afterward.
Some historical development directories are therefore no longer complete runs;
they are not the active masked-film cache. Restore those removed files from the
Recycle Bin if an obsolete experiment's optional recorded audit is needed.

Both older Gaussian movies remain because they are explicitly hash-protected
ancestors of the active recording. No frozen sources or manifests were altered
to exempt missing files. Exact source bytes are preserved across Git checkouts
with the repository attributes. Generated movies, checkpoints, credentials and
private upload history remain ignored by Git.

The [YouTube plan](../youtube/upload_plan.json) now selects only the approved
masked 4K sound version for Episode08. Uploads require a separate explicit
command and are Private only; rendering never uploads or publishes automatically.

## Historical Gaussian-diffusion film and development

**Watch a Neural Network Turn Noise into Digits | MNIST Diffusion | 4K**

**Quality status, 8 December 2026:** the original all-digit film is retained as
a reference, but its generation-quality gate was reopened after visual review.
The separate [four-only pilot](#four-only-development-pilot) and
[repair comparisons](#fixed-budget-repair-comparisons) show partial improvements;
the [12,000-batch continuation](#authorized-longer-training-experiment) did not
provide a convincing visual repair. There is no quality-approved replacement
film. The [lossless-patch Transformer trial](#lossless-binary-patch-autoregressive-transformer)
and the newer [WGAN-GP prototype](#from-scratch-grayscale-wgan-gp-quality-prototype)
are complete: varied fours are generated, but neither establishes a convincing
whole-bank semantic win over the residual diffusion B baseline. A new paired
[flow-matching trial](#paired-independent-and-optimal-transport-flow-matching)
is complete: its full known-bank review also finds no clear improvement over B.
The [spline-density experiment](#neural-spline-density-flow) is also complete:
its fragmented samples are clearly worse than B, so neither state is promoted.
The [masked categorical trial](#masked-categorical-diffusion) is complete:
recognizable varied fours return, but neither state improves on B overall.
Existing movies and the recorded run
are unchanged. The remaining malformed outputs are explicitly retained.

A small unconditional time-conditioned U-Net learns the v parameterization of
noisy MNIST digits. It converts v to epsilon with fixed schedule coefficients.
Generation begins with a passed Gaussian tensor and uses
deterministic DDIM updates. No clean digit, digit label or reconstruction enters
the unconditional sampler.

This is an educational implementation of established
[diffusion modeling](https://hojonathanho.github.io/diffusion/),
[v-parameterization, section 5.1 and appendix D](https://arxiv.org/html/2202.00512),
[DDIM equation 12 and appendix D.3](https://arxiv.org/html/2010.02502v4), and the
[cosine schedule, section 3.2](https://arxiv.org/html/2102.09672v1#S3.SS2).
It does not claim a new method or reproduce the papers' experimental models.
No progressive distillation is used; only its established v parameterization.

The executable implementation is [diffusion.py](./diffusion.py). The source-only
[training notebook](./training.ipynb) contains seven code cells with actual
inline noise-task previews, all eight fixed unconditional samples, a sampling
trajectory, measured history and batch-1 sampling timings. It reads the validated
cache and never creates an optimizer. Notebook outputs are empty on disk; running
the cells creates no preview files or movies.

## Model and training objective

`TinyUNet` has **54,753 trainable parameters**, including all biases, GroupNorm
affine parameters, the time MLP and time projections. It uses float32 CPU tensors.

| Stage | Operation | Output per image |
| --- | --- | --- |
| Input | Normalized noisy image x_t | 1 × 28 × 28 |
| Time | 16 sinusoidal coordinates; Linear(16,32), SiLU, Linear(32,32) | 32 |
| Encoder | Conv2d(1,16,3,padding=1) | 16 × 28 × 28 |
| Down | Conv2d(16,32,4,stride=2,padding=1) | 32 × 14 × 14 |
| Mid base | Conv2d(32,32,3,padding=1) | 32 × 14 × 14 |
| Mid branch 1 | Conv2d(32,32,3,dilation=2,padding=2), residual addition | 32 × 14 × 14 |
| Mid branch 2 | Conv2d(32,32,3,dilation=4,padding=4), residual addition | 32 × 14 × 14 |
| Up | ConvTranspose2d(32,16,4,stride=2,padding=1) | 16 × 28 × 28 |
| Merge | Concatenate up + encoder; Conv2d(32,16,3,padding=1) | 16 × 28 × 28 |
| Raw v output | Conv2d(16,1,3,padding=1), unbounded linear output | 1 × 28 × 28 |
| Derived epsilon | sqrt(1-alpha_bar) × x_t + sqrt(alpha_bar) × v_pred | 1 × 28 × 28 |

Each hidden convolution is followed by GroupNorm with four groups, additive
learned time conditioning, then SiLU. The two bottleneck branches add their
activated outputs to the running bottleneck. They reuse `time_mid`, so that
projection is counted once. The raw convolution coefficients total 48,928;
time-MLP/projection coefficients total 5,120; all affine/bias values total 705.
Transposed-convolution weights follow PyTorch's input/output-channel orientation.

Pixels in [0,1] become `x0=2*pixels-1`. There are **200 diffusion transitions**.
With `f(u)=cos(((u/200+0.008)/1.008)*pi/2)^2`, cosine endpoint ratios define
`beta[t]=min(1-f(t+1)/f(t),0.999)`. The cumulative product of `1-beta` gives
`alpha_bar`; endpoint arithmetic uses float64 before storing float32 tensors.
Index 0 is the first noisy level, rather than clean data.

```text
epsilon ~ N(0,I), t ~ Uniform{0,...,199}
x_t = sqrt(alpha_bar[t])*x0 + sqrt(1-alpha_bar[t])*epsilon
v_target = sqrt(alpha_bar[t])*epsilon - sqrt(1-alpha_bar[t])*x0
training_loss = mean((v_pred - v_target)^2)
epsilon_pred = sqrt(1-alpha_bar[t])*x_t + sqrt(alpha_bar[t])*v_pred
reported_mse = mean((epsilon_pred - epsilon)^2)
```

Adam uses learning rate 0.001 with its default betas and epsilon. There are no
labels in the model or loss, classifier-free guidance, dropout, learned variance,
parameter EMA, data augmentation, early stopping or best-checkpoint replacement.
The learned raw head predicts v. The epsilon conversion is a fixed rotation,
not another learned layer. `forward()` returns derived epsilon; training uses
`forward_features()['v_pred']`. `training_loss` in the cache is only a displayed
scalar EMA of batch **v MSE**, with decay 0.95. It differs from reported epsilon
MSE in its timestep weighting.

## Data, seeds and complete replay

All four official MNIST gzip archives are checked against their published MD5
checksums, IDX headers and exact payload sizes. A seed-42 permutation divides the
original 60,000 training examples into **54,000 training / 6,000 validation**.
The official **10,000 test** examples are first loaded for evaluation after the
predetermined final update. Labels select inspection probes only.

An independent seed-42 shuffle stream supplies complete shuffled training passes,
truncated at exactly **2,400 full batches of 100**, or 240,000 image presentations
(about 4.44 passes). Seed 43 independently supplies uniform training timesteps
and Gaussian noise. Seeds 44 and 45 produce independent fixed validation and test
corruptions. Evaluation timesteps are stratified over 0…199 then shuffled.

The first 256 validation images form the fixed monitor. Its fixed timesteps
include both 0 and 199. Twenty disjoint validation probes are selected as the
first two examples per digit after those 256 images. Cached `probe_clean` values
are in [0,1]; `probe_noisy` is normalized noisy x_t and is unbounded. Neither
monitor nor probes enters an optimizer update.

The replay stores untrained step 0 plus every post-update state: **2,401 finite,
independent, distinct raw states**. Each record stores step, batch size, images
seen, batch v MSE, 0.95-decay training-v-loss EMA, post-update monitor epsilon
MSE, raw state and checksums. Full validation runs every 120 updates including 0
and 2,400, giving 21 history entries.

The [shared film standard](../film_standard.json) maps post-update steps 1…2,400
to 2,400 fresh frames at 24 fps for 100 seconds. Step 0 is an unencoded reference.
Native 3840 × 2160 rendering and the distinct original soundtrack are handled
separately. Training and sampling steps are different: a displayed generated
image uses 32 denoiser evaluations from one recorded training state.

## Predetermined sampling and honest development checks

Before training, the generation bank was declared as **eight standard Gaussian
images from dedicated seed 2026**, in original draw order. The exact tensor is
cached as `generation_noise` with shape `(8,1,28,28)` and checked against the
dedicated draw on every validated load. Generation previews show all eight;
there is no selection by seed, appearance or test results. The renderer may
display the first four in rotation while retaining the whole bank for audit.

Development used a 1,200-update six-convolution proposal pilot, a 1,200-update
eight-convolution receptive-field pilot, then a 2,400-update eight-convolution
pilot. The first full-budget development pilot did not retain weights, so its
deterministic schedule was repeated once with development checkpoint saving for
sampler diagnosis. These are development runs, separate from the final recorded
run. Further 2,400-update development runs tested a raw-input-residual epsilon
head, an eight-convolution 28/14/7 model with 133,921 parameters, and the selected
54,753-parameter v model. No development run used official test images. The 1,200-update monitor MSEs
were 0.0603379181 and 0.0569078387; the full-budget eight-convolution monitor MSE
was 0.0511923080. The original endpoint-199, 32-step samples were malformed even
when noise MSE improved, so they did not pass the generation gate. Retained-weight
comparisons at 32 versus 200 DDIM evaluations and a leading endpoint near 194
did not fix those epsilon models. The raw-residual and three-scale epsilon pilots
reached monitor epsilon MSE 0.0510253420 and 0.0476428246 respectively, while
retaining fragmented outputs. The v pilot reached 0.0501099119. These MSEs are
reported as measured; they are not image-quality rankings.

The v model uses the stable rotation
`x0_pred=sqrt(alpha_bar)*x_t-sqrt(1-alpha_bar)*v_pred`, which avoids division by
near-zero terminal alpha. It retains the original endpoint-199, 32-step sampling
protocol. The leading-endpoint comparison is a labelled development diagnostic,
not a hidden production change.

The complete v grid passed the quality gate for a **small educational demo**,
not uniformly well-formed or high-quality generation. Several fixed starts form
readable digits, while starts 1, 7 and 8 remain ambiguous or malformed. Every
start stays visible. The original first four are used for the film without
changing their order or substituting prettier examples.

Source bytes were frozen before the single final recorded run. The module
SHA-256 is `fbd572f103c52315c2df5b03520d194aeec1da24de90f68be5b20510810a0a1d`.
The complete source/config/film/archive fingerprint is:

```text
0fc0b11b35e218b3f932513b8eed5ed6015da7be7b27ed4be5a16c9608d23c25
```

All 16 pre-cache tests passed before that run. The single final run then
completed all 2,400 updates, and its final raw weights match the accepted
development weights bit for bit. Monitoring and checkpoint recording did not
change the optimization trajectory.

## Final measured result and verification

| Measurement | Final value |
| --- | ---: |
| Full-validation derived epsilon MSE, 6,000 images | 0.05006487881407446 |
| Fixed-monitor derived epsilon MSE, 256 images | 0.05010991193810288 |
| Official-test derived epsilon MSE, 10,000 images | 0.049306172958685425 |
| Training v-MSE EMA, decay 0.95 | 0.13395323257195701 |
| Raw independent states, including step 0 | 2,401 |
| Training-image presentations | 240,000 |
| Full-validation history records | 21 |
| Training and measurement time | 418.850036 seconds |
| Cache size | 559,794,978 bytes |

The environment was Python 3.12.14 with PyTorch 2.15.0+cpu, float32 computation,
four CPU threads and deterministic algorithms. The reported training time
includes data preparation, all optimizer updates, monitoring, full validation,
state cloning/hashing and final official-test evaluation. It excludes the final
cache audit/serialization, generation QA, notebook execution and film production.

**All 24 tests passed in 73.712 seconds.** They independently verify the scalar
cosine schedule, corruption and v rotations, epsilon evaluation, DDIM clipping
and the clean terminal transition, uniform training corruption, all parameter
gradients, RNG/state preservation, exact split/shuffle streams and cache refusal.
They recompute every one of the 21 full-validation scores, selected monitor
states and the complete official-test MSE. No additional optimization occurs in
the test suite.

All **seven saved notebook code cells** passed in a fresh isolated project
Jupyter kernel in **19.86 seconds**, with rich inline HTML previews. The notebook
stayed source-only on disk; its code reads the cache and creates no optimizer.
That check also left the model source, cache, MNIST archives and existing movies
unchanged.

The complete cache SHA-256 is:

```text
7737ee5a1d2a69725a067296117b9aeff9f97fbe4a245b1334a7f67bd4903e5f
```

The [actual final all-eight grid](./code/final_all8_generation.png),
[predetermined start-1 trajectory](./code/final_start1_trajectory.png),
[validation noise-task preview](./code/final_noise_task.png) and
[QA measurements](./code/final_qa_metrics.json) are local ignored checks. They
retain original draw order. The final grid is the accepted small-demo result:
several readable digit-like forms coexist with ambiguous/malformed starts 1, 7
and 8. This is not uniformly high-quality synthesis.

After one warm-up, nine 32-evaluation DDIM calls with batch size 1 took a median
**0.0711143 seconds**, with range **0.0682150–0.0748037 seconds**. Each measurement
uses one fixed Gaussian start, four PyTorch CPU threads and the final model.
These are sampler generation costs; native 4K drawing and encoding add work.
They do not alter the film's exact 24 fps presentation schedule.

## Four-only development pilot

The user requested a controlled test of learning different handwritten forms of
one digit. [pilot_fours.py](./pilot_fours.py) trains the same frozen
54,753-parameter v model from the same seed-42 initialization, using the original
Adam learning rate, cosine schedule, seed-43 corruption stream and **2,400 batches
of 100**. The only training-data change is filtering the original split to digit
4: **5,277 training / 565 validation** images. No official-test images are loaded.

The generation bank contains **100 Gaussian starts from seed 730041**, declared
before training. Every start is shown in order, with no replacements or selected
examples. The original all-digit model is sampled from the identical inputs:

- [All 100 generated fours](./code/fours_pilot_v1/fours_all100.png)
- [All-digit baseline on the same 100 starts](./code/fours_pilot_v1/baseline_all100.png)
- [Nearest real training fours, not generated output](./code/fours_pilot_v1/nearest_training_fours_all100.png)
- [Measured pilot record](./code/fours_pilot_v1/metrics.json)
- [Visual assessment and classifier diagnostics](./code/fours_pilot_v1/assessment.json)

| Same 565 held-out fours and fixed corruptions | v MSE | Derived epsilon MSE |
| --- | ---: | ---: |
| Original all-digit final model | 0.13159095 | 0.04912573 |
| Four-only pilot, update 2,400 | 0.11349260 | 0.04634154 |

The pilot took 179.14 seconds and produces visibly varied fours, with remaining
malformed examples. Its 100 quantized outputs are distinct and have 98 different
nearest training examples. Minimum nearest-training pixel MSE is 0.01069148:
none is a literal pixel copy, but this does **not** prove absence of memorization
or complete coverage of handwriting styles.

As a secondary recognizability diagnostic, the existing Episode 02 CNN labels
99/100 outputs as 4 and the Episode 03 ResNet labels 98/100 as 4. Both label
sample 33 as 9; sample 98 is a disagreement. These are **not generation-accuracy
or visual-quality scores**: both classifiers accept visibly defective samples
such as 1, 62 and 71. Their genuine held-out real-four controls score 555/565
and 557/565, respectively, with no overlap with either classifier's training
split. The all-digit baseline is not expected to generate only fours, so its
fraction classified as 4 must not be compared as the same task's accuracy.

There is an important exposure difference: the all-digit run saw 23,435 four
presentations (4.44 per training four on average); the pilot sees 240,000
(45.48 per four). The same total compute/update budget concentrates about 10.24
times more training on this class. This experiment does not isolate a particular
architecture bug or distinguish task simplification from increased per-class
practice. It supports the four-only direction, not a guarantee of perfect output.

All **10 focused pilot tests pass**, including actual split/noise provenance,
all 21 saved validation records, all 100 regenerated samples, independent state
storage and protected-baseline hashes. The ignored pilot stores only 21
development snapshots, not a replacement 2,401-state film cache. No film render,
commit, push or upload was performed for this experiment.

```powershell
& '.\.venv\Scripts\python.exe' -m unittest discover -s episode-08-mnist-diffusion -p test_pilot_fours.py -v
# A deliberate new pilot must use an unused output directory; existing results are refused.
& '.\.venv\Scripts\python.exe' '.\episode-08-mnist-diffusion\pilot_fours.py' --output '.\episode-08-mnist-diffusion\code\fours_pilot_v2'
```

## Fixed-budget repair comparisons

Subsequent work tested concrete explanations for the remaining malformed fours.
Every training run starts from scratch, uses the same original 5,277/565 split,
seed-43 corruption stream, all 100 seed-730041 development inputs, and exactly
**2,400 updates of 100 images**. No official-test images are used for selection.

| Development model, raw final update | Parameters | Held-out v MSE | Held-out epsilon MSE | Visual finding |
| --- | ---: | ---: | ---: | --- |
| First four-only pilot | 54,753 | 0.11349260 | 0.04634154 | Recognizable variety, but broken/merged strokes |
| Late LR decay and parameter EMA control | 54,753 | 0.11312049 | 0.04622149 | No convincing visual fix |
| Residual/FiLM/global-attention model | 157,585 | 0.10277192 | 0.03981694 | Material stroke improvements, defects remain |
| Width-only residual comparison | 566,433 | 0.09947439 | 0.03746071 | Lower loss, no convincing global improvement over the smaller residual model |

[four_optimized.py](./four_optimized.py) keeps the first 1,200 raw updates
bit-for-bit identical to the first pilot, then cosine-decays Adam's learning rate
from 0.001 to 0.00001. A separate parameter EMA of 0.995 is updated after each
optimizer step. Raw and EMA outputs are reviewed separately. Learning-rate
settling and averaging alone do not resolve the known malformed examples.

[four_residual.py](./four_residual.py) uses two-convolution residual blocks,
time-dependent scale/shift conditioning, 28/14/7 scales, global attention over
the 49 bottleneck positions, and resize/convolution upsampling. Its design uses
the established [improved-diffusion U-Net pattern](https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/unet.py),
not pretrained weights. The same optimizer schedule is used, so the preceding
control separates its effect from the architectural change. The **raw final
update** was selected over EMA before the independent audit; EMA introduced a
visible break in development sample 66. No checkpoint/seed/sample substitution
was made.

On the 100 development inputs, substantial disconnected strokes fell from 16
images in the first pilot to 2 in the residual raw model. This improvement did
not fully carry over to 200 previously unused Gaussian starts, seed **730042**:

| Fixed pixel threshold; multiple 8-connected components of at least five pixels | First pilot, paired 200 | Residual raw, same 200 |
| --- | ---: | ---: |
| 0.25 | 32 | 10 |
| 0.50 | 31 | 18 |
| 0.75 | 41 | 27 |

All 200 outputs are distinct and their nearest training matches span 193 images;
this is not a proof of novelty or complete mode coverage. More importantly,
missing/detached strokes remain in cases such as 17, 20, 43, 44, 83, 120 and 192;
68 is blob-like, while 3, 92, 144 and 198 remain ambiguous or incomplete. Component
counts miss some merged shapes. CNN/ResNet recognition counts are secondary:
they label 195/200 and 193/200 as four, yet also accept defective images. **The
generation-quality problem is improved, not fully solved.**

- Residual development grid: [all 100 raw outputs](./code/fours_residual_v1/raw_all100.png)
- Unseen audit: [outputs 1–100](./code/fours_residual_v1/unseen200/selected_page1.png), [101–200](./code/fours_residual_v1/unseen200/selected_page2.png)
- Paired first-pilot reference: [1–100](./code/fours_residual_v1/unseen200/baseline_page1.png), [101–200](./code/fours_residual_v1/unseen200/baseline_page2.png)

[four_wide.py](./four_wide.py) changes feature widths to 32/64/64, keeping the
residual blocks, forward path, time embedding, data and optimization fixed.
Both [raw](./code/fours_wide_v1/raw_all100.png) and
[EMA](./code/fours_wide_v1/ema_all100.png) were reviewed in full. Sample 1 remains
blob-like and extra fragments appear in 14. The wider model does not demonstrate
a meaningful global visual gain; its lower MSE is not treated as success.
The newly reserved seed-730043 audit bank therefore remains ungenerated.

[sampling_fours.py](./sampling_fours.py) separately checks standard fixed-small
ancestral DDPM sampling with the frozen residual raw weights. It uses all 200
transitions, the same 100 initial inputs and one fixed reverse-noise stream,
seed 93401. [Every output is retained](./code/fours_residual_v1/ancestral_100/ddpm_all100.png).
It leaves malformed examples and is not promoted as a fix. Posterior-coefficient,
clean-endpoint, reproducibility and RNG checks pass; this is not a discovered
indexing/variance bug.

Across these modules, **42 focused tests pass**, including all recorded raw/EMA
validation records, complete development/audit sample regeneration, state
independence, input identity, source fingerprints and protected original hashes.
Those are implementation/reproducibility checks, not generation-quality tests.
[The repair review](./code/fours_repair_review.json) records the unresolved status.
No movie was replaced, rendered, pushed or uploaded by this repair work.

### Use the best current development generator without retraining

[four_quality_audit.load_generator](./four_quality_audit.py) verifies the frozen
source/config binding and loads the residual raw final-update weights in
inference mode. This is an **improved but not production-approved** generator.
To obtain different handwriting, draw new noise; do not reinitialize the same
random generator inside every iteration. The old film's four-input cycle does
not demonstrate fresh-input diversity.

```python
import sys
import torch
sys.path.insert(0, "episode-08-mnist-diffusion")  # From the repository root.
import diffusion as d
from four_quality_audit import load_generator

torch.set_num_threads(4)
model = load_generator("residual", "raw")  # No optimizer, file writes or training.
noise_stream = torch.Generator().manual_seed(123)  # Initialize once.
first = torch.randn((16, 1, 28, 28), generator=noise_stream)
second = torch.randn((16, 1, 28, 28), generator=noise_stream)  # Different inputs.
first_images = d.ddim_sample(model, first, steps=32)["samples"]
second_images = d.ddim_sample(model, second, steps=32)["samples"]
```

## Authorized longer-training experiment

After reviewing the fixed-budget results, the user authorized one separate
continuation to **12,000 total batches of 100**. It resumes the smaller residual
model's raw weights, parameter EMA, Adam moments/step counters and training-noise
generator from its original update-2,400 checkpoint. The extended shuffled data
schedule must reproduce all 2,400 earlier batches exactly. Architecture, loss,
data split, corruption process and DDIM sampler stay unchanged.

The continuation renews the learning rate: a 120-update linear ramp from 0.00001
to 0.0002, a constant rate through total update 9,600, then cosine decay back to
0.00001 at update 12,000. Therefore this is **longer training plus a declared
learning-rate restart**, not a duration-only ablation. The parameter EMA retains
decay 0.995. The candidate is the predetermined final update, not a checkpoint
chosen after viewing audit outputs.

The [continuation runner](./four_long.py) defaults to a read-only preflight;
training requires `--train` and refuses an existing experiment directory.
[Focused tests](./test_four_long.py) verify the original batch prefix and exact
Adam/EMA/RNG restoration, including a synthetic resumed-versus-uninterrupted
comparison. Progress and exclusive checkpoints stay in the ignored
[separate experiment directory](./code/fours_long_v1/). The
[independent audit](./four_long_audit.py) writes its state-selection decision
before drawing the reserved noise bank.

The run finished at exactly **12,000 total / 9,600 additional updates**, taking
**1,664.51 seconds** for continuation training, intermediate generation and
measurement. Both complete final grids retain all 100 existing development
starts in original order:

- [Raw final-12,000 outputs](./code/fours_long_v1/raw_all100.png)
- [EMA final-12,000 outputs](./code/fours_long_v1/ema_all100.png)
- [Recorded metrics](./code/fours_long_v1/metrics.json) and [frozen provenance](./code/fours_long_v1/freeze.json)

| Same 565 held-out fours and corruptions | v MSE | Derived epsilon MSE |
| --- | ---: | ---: |
| Smaller residual B, raw update 2,400 | 0.10277192 | 0.03981694 |
| Continued raw update 12,000 | 0.09875439 | 0.03731725 |
| Continued EMA update 12,000 | 0.09874614 | 0.03731075 |

Epsilon error is approximately **6.3% lower**, but the complete-grid visual
review, independently repeated by a second reviewer, does **not** establish a
convincing overall quality repair. Neither raw nor EMA is promoted. Sample 1
remains blob-like; weak or detached strokes remain, including 48, 52, 66 and 88.
Raw and EMA are very similar. Existing repairs in 62/71 persist, and slant,
thickness and open/closed-top variation remain. Lower error has not removed the
malformed-shape failure pattern.

For the unchanged multiple-eight-connected-components diagnostic at thresholds
0.25/0.50/0.75, B raw flags **3/2/14** of 100 images; continued raw flags
**3/3/10**, and continued EMA **3/3/12**. These mixed changes are not a semantic
quality score. Both continued grids contain 100 distinct quantized outputs with
100 different nearest training examples. This rules out identical outputs in
this bank, not memorization, full style coverage or universal readability.

The candidate must pass development review before one raw/EMA rule is frozen
and the previously unused seed 730043 is drawn. No classifier filtering, seed
replacement or image cleanup is permitted. No official-test images were used.
The reserved bank remains ungenerated while this visual gate is not passed.

All **11 continuation tests and 3 audit preflight tests pass** in a combined
32.160-second run. Two actual-audit tests are intentionally skipped because no
new blind audit was run. Checks independently regenerate both 100-image outputs,
recompute all 17 saved raw/EMA checkpoint metrics and final full-validation
results, and verify restored state, extended batches and frozen input hashes.
Editor diagnostics are clear. All **95 protected experiment inputs** are
unchanged; an additional before/after check confirms all eight notebooks,
22 existing movies, renderer, audio generator and film-standard file match
their prior hashes. These checks validate execution, not visual quality.

This experiment is **not a quality-approved replacement**. It does not change
the existing notebook, model cache, renderer, audio, movies or uploads. No new
film-frame mapping has been selected: showing all 12,000 training batches in
100 seconds would necessarily change the original 24-fps one-batch-per-frame
rule. Longer training with this declared restart has been tested and did not
provide the requested visual repair. No training remains active, and no movie,
commit, push or upload was made from this continuation.

## Timestep diagnosis and objective-only trial

After the longer run failed to repair the shapes, read-only checks separated
the noise-level tasks rather than treating one aggregate MSE as image quality.
The [per-level measurement record](./code/fours_level_probe_v1.json) uses all
565 existing validation fours, the same noise per image across levels, and no
official-test data. At t=199, Long's derived epsilon error is about 1.25e-8,
while its normalized clean-image MSE is 0.20576, close to the 0.20450 error of
predicting the training-average four. At almost pure noise, that uncertainty
is expected; these numbers do not establish a population risk floor or a bug.

The [finite-prior diagnostic](./four_noise_diagnostics.py) implements an exact
Gaussian posterior mean over the 5,277 stored training fours. It is explicitly
**EMPIRICAL TRAINING-SET LOOKUP / NOT NEURAL / NOT NOVEL**, not a new generator
to promote. Its 100 sampler endpoints numerically copy 99 training IDs, as
expected. Both neural endpoint banks reproduce their actual frozen caches.
Five scalar-math/sampler tests pass, and all 109 watched inputs are unchanged.
The [saved traces](./code/fours_noise_diagnostics_v1/diagnostics.pt) show start
1's blob in both neural clean predictions by t=135, before low-noise cleanup.
This localizes its appearance, but does not prove why the neural estimate fails.
The empirical finite-set posterior is not a true-population denoising target;
at low noise it can reconstruct held-out handwriting much worse than the model.

A separate 512-training-image gradient check found a larger nearly-clean-task
gradient than the checked middle-noise tasks, with weak negative cosine
similarities between some distant levels. This motivates, but does not prove,
a timestep-balancing hypothesis. The [Min-SNR-5 trial](./four_minsnr.py) changes
only the per-example v-loss weight, following the
[primary paper's v conversion](https://arxiv.org/html/2303.09556v2#S4.SS2):

```text
SNR(t) = alpha_bar[t] / (1 - alpha_bar[t])
w(t) = min(SNR(t), 5) / (SNR(t) + 1)
     = min(alpha_bar[t], 5 * (1 - alpha_bar[t]))
loss = mean_over_images(w(t) * mean_over_pixels((v_pred - v_target)^2))
```

There is no batch normalization of these loss weights, gamma tuning, new
architecture, augmentation or sampler change. The trial reuses B's exact
initialization, 5,277/565 split, batches, seed-43 corruption, Adam/LR schedule,
parameter EMA and **2,400 updates of 100**. Every one of the same 100 known
seed-730041 starts must be retained, with no filtering or replacement.
Original unweighted validation MSE is still reported; weighted training and
validation MSE have separate labels. A fixed t199 clean-prediction audit checks
the endpoint because this weight gives it almost no direct supervision.

The trial finished its predetermined 2,400 updates in **452.94 seconds**.
Independent whole-bank reviews of both
[raw outputs](./code/fours_minsnr_v1/raw_all100.png) and
[EMA outputs](./code/fours_minsnr_v1/ema_all100.png) find **no convincing quality
repair**. Start 1 remains blob-like, 48 poorly connected, and 33 becomes 9-like;
97/98 also have new or more pronounced ambiguities. No candidate is promoted.

| Same fixed validation data/corruptions | B raw | Min-SNR raw | Min-SNR EMA |
| --- | ---: | ---: | ---: |
| Unweighted v MSE | 0.10277192 | 0.11034387 | 0.11049016 |
| Unweighted derived epsilon MSE | 0.03981694 | 0.04429467 | 0.04437919 |
| Min-SNR-weighted v MSE | 0.02184549 | 0.02145400 | 0.02147544 |
| Fixed t199 unweighted v MSE | 0.20762741 | 0.31259098 | 0.31288287 |

The slightly improved weighted score did not translate to better images.
Terminal error is about 51% worse. Both Min-SNR banks flag **5/6/14** images at
the unchanged connectivity thresholds, versus B's **3/2/14**. All **16 tests
pass with no skips** in 85.238 seconds, including exact regeneration of all
100 raw/EMA outputs, all 21 checkpoint metrics for unweighted/weighted/terminal
evaluation, corruption RNG replay, and 138 unchanged protected input hashes.

A [fixed two-network stage diagnostic](./four_stage_probe.py), with three
focused tests, then used B for t>=150 and Min-SNR below 150, without training.
Its [complete grid](./code/fours_stage_probe_v1/all100.png) still has the blob and
structural defects, with connectivity counts **5/6/11**. This does not support
the simple explanation that replacing the weakened startup alone repairs the
result. It is an explicitly labeled two-network diagnostic, not a new film
model. No threshold sweep, seed filtering or cleanup was performed.

An independent read-only deletion probe also found that the original models
rely strongly on their low-resolution path: deleting its output raises v-MSE
by 118% for B and 135% for Long on the first 128 saved validation corruptions.
Bypassing only attention raises it by 0.77%/1.26%. These are intervention
sensitivities, not percentages of causal importance, and do not establish an
unused global path. Parameters, restored predictions and RNG remain unchanged.

The reserved seed-730043 audit remains unused: neither model passes the complete
development-bank visual gate. Existing production assets stay intact; no
rendering, commit, push or upload was performed by this diagnostic trial.

## Whole-image dense architecture check

[four_global_mlp.py](./four_global_mlp.py) is a separate direct-v architecture
alternative, not evidence that the U-Net ignored global information. It uses
fully connected width 784, two FiLM residual blocks, LayerNorm and a zero-v
output head: **3,910,592 parameters**. Its time encoding, original unweighted
objective, data, corruption, learning-rate schedule, EMA, sampler and final
2,400-update budget match the convolutional comparison. Initial zero-v
validation scores match B exactly. All 100 known inputs remain shown in order.

The disposable synthetic benchmark predicted about 109 seconds including
estimated overhead. The real recorded training/measurement took **70.26 seconds**.
Raw/EMA validation v-MSE is **0.23911286 / 0.23952300**, and epsilon MSE is
**0.15090911 / 0.15124719**. The
[raw grid](./code/fours_global_mlp_v1/raw_all100.png) and
[EMA grid](./code/fours_global_mlp_v1/ema_all100.png) show four-like structures
but heavy background noise. This is **not a quality-approved replacement**.
All six tests pass in 15.119 seconds, including every saved raw/EMA validation
state and exact regeneration of both final 100-image banks; 96 protected inputs
are unchanged.

A read-only conditioning check measured the initial input matrix's singular
values at approximately 0.00010439 to 1.14510508, a condition number of 10,969.61.
On the first 128 saved validation corruptions at fixed t0, final raw v-MSE is
0.98201, consistent with poor near-clean noise prediction. These observations
do not establish poor conditioning as the cause. A separately declared
[identity-input initialization control](./four_global_identity.py) keeps the
exact parent class/forward and every other initial tensor and training control
unchanged. Six preflight checks verify the two changed input tensors and
condition number 1; final recorded replay brings this to seven passing tests,
with no skips, in 17.785 seconds. All 100 protected inputs are unchanged.

The control completed 2,400 updates in **73.80 seconds**. Raw/EMA v-MSE is
**0.23272873 / 0.23337654**, and epsilon MSE is **0.14361182 / 0.14411328**.
Its [raw](./code/fours_global_identity_v1/raw_all100.png) and
[EMA](./code/fours_global_identity_v1/ema_all100.png) banks still have heavy
background noise. The numerical change does not provide a convincing visual
repair, so neither state is promoted. Identity initialization changes coordinate
structure, scale and bias as well as conditioning; this control does not isolate
condition number alone or establish it as the cause.

Across the new finite-prior, Min-SNR, staged-inference, dense-model and identity
modules, **37 focused tests pass** (individual verified runs, not one combined
test invocation). No newly trained model passed the complete visual gate, and
seed 730043 remains ungenerated. The smaller residual B remains the best current
development model, still not a quality-approved replacement.

The earlier film's repetition is separately explained by its renderer cycling
only four fixed Gaussian starts, holding each for 24 advancing model states.
Repeated appearances of the same input are not evidence of whole-generator
mode collapse. These experiments retain all 100 distinct development inputs;
they do not fix the old film or silently change its input bank.

Those completed diagnostic trials have no active training. A readability preference was requested before
any training-data curation: favor explicitly curated, clearly readable fours,
or preserve all original MNIST four styles. Curation is an untested next
experiment, not a promised repair; no data have been filtered beyond the
previously authorized class-four selection.

## Deeper Attention U-Net comparison

The user then requested another model test instead of changing the data.
[four_attention_unet.py](./four_attention_unet.py) implements a deeper
convolutional Attention U-Net with **540,401 parameters**: widths 16/32/64,
12 FiLM residual blocks and three independent four-head attention modules at
encoder 14x14, middle 7x7 and decoder 14x14. Each encoder/decoder scale has two
residual blocks, with two more at the middle. It follows the residual,
multi-resolution-attention pattern of the
[primary design reference](https://github.com/openai/improved-diffusion), but
does not reproduce a published model or use pretrained weights.

This is a joint architecture change in depth, width allocation and attention
placement, not a causal claim that the earlier U-Net ignored global information.
The parameter count is similar to the earlier 566,433-parameter width-only
comparison. The original unweighted v objective, 200-level schedule, DDIM32,
5,277/565 four-only split, batches, corruption, Adam/LR schedule, EMA, CPU threads
and predetermined **2,400 updates of 100** are unchanged. Initial zero-v
validation and time-MLP tensors match B exactly. There is no data curation.

Four focused preflight tests passed before training; the recorded-cache replay
test also passed after completion. Independent source/runtime review confirms all attention
locations and shapes, independent parameter storage, v rotation, data equality
and training-loop controls. All 108 protected hashes verify. A disposable
one-warm-up/three-timed-full-batch benchmark measured approximately 0.482 seconds
per update, projecting about 20.7 minutes including validation and estimated
save overhead. Source is frozen at
`067325de01a12b4e831a4562d328441b164a86214802cab22c6abd284060f6de`.

The local [experiment directory](./code/fours_attention_unet_v1/) records
progress and exclusive optimizer/RNG checkpoints. The run completed all 2,400
updates in **1,145.12 seconds** of training/measurement. Final raw v-MSE is
**0.10034670**, EMA v-MSE **0.10038684**; derived epsilon MSE is
**0.03840122 / 0.03843391**. Raw epsilon error is approximately **3.56% lower**
than B, but this does not establish better-looking digits.

Independent reviews of all 100 [raw](./code/fours_attention_unet_v1/raw_all100.png)
and [EMA](./code/fours_attention_unet_v1/ema_all100.png) outputs find marginal,
mixed changes: 57 has a cleaner connection and 24 a more conventional arm,
while 66's left arm is shortened and 92's junction weakens. The known blob at 1
and split at 48 persist, but no one example alone decides the gate. Neither
bank provides a clear overall readability/stroke-integrity improvement over B,
and neither state is promoted. Both contain 100 distinct quantized images and
99 different nearest training examples, without proving novelty or coverage.

At fixed connectivity thresholds .25/.50/.75, counts are **1/3/10 raw** and
**1/4/10 EMA**, versus **3/2/14 B raw**. These mixed changes are not a semantic
quality score. All five model tests pass without skips in 67.513 seconds,
independently recomputing all 21 raw/EMA validation records and both 100-image
banks. All 108 protected inputs match. The frozen cache SHA-256 is
`e984a6f702eb9caae40c332537c5834efecbf9ea1ab9873d0c0eaff7990fe4c9`.

All 100 known seed-730041 starts were retained. The two
[audit preflight checks](./test_four_attention_audit.py) pass using mock data;
the two actual-audit replay checks remain intentionally skipped. Because no
state passed the development visual gate, **the reserved seed-730043 bank
remains untouched**. No cherry-picking, seed replacement or image cleanup occurs.

This is a development test, not a 2,401-state film replay. Existing notebooks,
models, audio and movies are not replaced; no render, commit, push or upload is
part of this model comparison.

## Different-family trial: autoregressive image-code generation

This completed development comparison changes the generator family rather than adding
another pixel-space diffusion layer. A small causal Transformer learns the 49
raster-ordered discrete codes of a 7x7 image grid. Its fixed decoder is the
existing [Episode 07 VQ-VAE](../episode-07-mnist-vqvae/vqvae.py): 32 codebook
entries, eight components per code, and 11,337 frozen parameters. This follows
the established idea of a learned autoregressive prior over discrete image
representations in [VQ-VAE](https://arxiv.org/abs/1711.00937); it is not a new
algorithm or a reproduction of that paper's model.

The codec was previously trained on all classes in the original 54,000-image
training split. Its exact training IDs contain all 5,277 prior-training fours
and exclude every one of the 565 held-out fours. Reusing that pretrained codec
is additional prior training, so **only the new prior is trained from scratch**,
not this complete image-generation pipeline. The codec source and cache remain
byte-for-byte frozen. Its held-out four reconstruction MSE is approximately
0.006102; reconstruction quality is a feasibility check, not generation quality.

The [prior implementation](./four_code_prior.py) has **207,392 trainable
parameters** and uses four independently initialized causal blocks, width 64, four
attention heads, feed-forward width 256, no dropout, 49 learned positions and
32 output categories. Teacher-forced inputs are `[BOS, code_0, ..., code_47]`;
targets are all 49 codes. A causal mask prevents future-token leakage. Training
uses the unchanged 5,277/565 split, complete shuffled passes, 2,400 batches of
100, Adam, the existing learning-rate schedule and parameter EMA. The objective
is code cross-entropy; its NLL/perplexity cannot be ranked numerically against
diffusion epsilon MSE.

Generation starts with BOS only. Each image receives 49 categorical choices,
obtained by applying the normal CDF to the first 49 values of its already
declared seed-730041 Gaussian image. Temperature is one, without top-k/top-p,
rejection, clean-image conditioning or nearest-training-image retrieval. Every
one of the 100 code grids and decoded images remains in original order.
The same random input index does not imply the same handwriting style across
different generator families.
No fresh audit bank, official-test images, rendered movie, push or upload is
part of preflight. Seven [focused preflight tests](./test_four_code_prior.py)
pass. Independent runtime checks confirm all 49 teacher-forced predictions
match prefix-only evaluation within 9.54e-7, with zero future-token leakage.
All 128 protected hashes verify. A disposable benchmark measured about 0.100
seconds per batch and projected approximately 277 seconds including validation
and estimated saving overhead. Source is frozen at
`d1b664edc6f7a387419fa0f05e4a44181527482047a1e819d04ee3a0b1427286`.
The [ignored experiment directory](./code/fours_code_prior_v1/) now contains the
completed 2,400-batch run. Training/recording took **232.84 seconds**, excluding
preparation and final sampling/serialization. The fixed final states have:

| Code prediction measurement | RAW | EMA |
| --- | ---: | ---: |
| Full training NLL, nats/code | 0.73020440 | 0.73894497 |
| Full validation NLL, nats/code | 1.10425993 | 1.08672951 |
| Full validation perplexity | 3.01699 | 2.96456 |

Validation EMA NLL reached 0.98555 at batch 1,320 and then worsened while the
training objective continued falling. The measured train/validation gap is
consistent with overfitting, not proof that any particular architectural part
caused the visual errors. Final batch 2,400 was fixed in advance: no earlier
checkpoint or prettier seed was substituted.

All **eight model tests pass without skips in 46.182 seconds**. They independently
recompute all 21 raw/EMA validation records, both complete 100-code/image banks,
and exact code-grid matching diagnostics. All 128 protected inputs remain
unchanged. Cache SHA-256 is
`a155234934def7d5e053ff560184a20d44fcda86b4c9146986c3555be4a1fcd7`.

Independent reviews of all [100 RAW images](./code/fours_code_prior_v1/raw_all100.png)
and [100 EMA images](./code/fours_code_prior_v1/ema_all100.png) against B find
varied slants, widths and open/closed forms, but **neither gives a convincing
overall legibility or stroke-quality improvement**. RAW has separated strokes
at 31/85, 9-like loops at 12/37/96 and a malformed 92; EMA fixes some cases but
introduces others, including 71's 9-like form. These examples illustrate the
whole-bank judgment, not a veto based on one image. No state is promoted.

Both banks contain 100 distinct code grids and 100 distinct quantized images,
with **zero exact training-code-grid matches**. Nearest training grids differ
in at least nine of 49 positions (median 15, maximum 23). This rules out literal
training-grid retrieval in these banks, not general memorization or full style
coverage. Connectivity flags at thresholds .25/.50/.75 are **4/14/33 RAW** and
**3/15/37 EMA**, versus **3/2/14 B**. They are diagnostics, not a digit-quality
score, and codec smoothing also affects thresholds.

Two [audit-ordering guards](./test_four_code_prior_audit.py) pass with mock data;
the two real-audit replay tests are intentionally skipped. Since the development
quality gate failed, the reserved seed-730043 bank remains untouched. No official
test images, production notebook edits, film replacement, commit, push or upload
occurred. This remains an honest negative model comparison rather than a claimed
solution to malformed handwriting.

## Continuing: direct-pixel autoregressive test

The unresolved quality work is continuing rather than treating completion of an
experiment as completion of the task. The next preflight evaluates a small
two-stream gated PixelCNN, following the
[original gated vertical/horizontal-stack design](https://arxiv.org/abs/1606.05328).
It predicts binary pixels directly; there is no VQ encoder, codebook, decoder,
diffusion schedule, template retrieval or externally pretrained model.

This trial explicitly changes the representation to `pixel >= 0.5` and adds
Adam weight decay 1e-4. It retains every image in the same 5,277/565 four-only
split and the same 2,400 shuffled batches of 100. Binary BCE/NLL and bits/pixel
will be reported, not classification accuracy. Gated masked convolutions must
exclude the target and all future pixels; vertical-to-horizontal connections
provide above-right context. Binarization occurs outside the differentiable
model so a zero Jacobian cannot pass causality testing trivially. CPU training
and 784-step sampling costs are measured before the final width is selected.

The [real reference diagnostic](./four_reference_quality.py) shows the
[first 100 original grayscale validation fours](./code/fours_real_reference_v1/gray_first100.png)
and the [same 100 binarized fours](./code/fours_real_reference_v1/binary_first100.png),
with actual source IDs and no selection. Two tests verify every image cell and
the original split. Across all 565 real validation images, the connectivity
rule flags 1/8/44 grayscale images at thresholds .25/.50/.75; the binarized
reference has 8/8/8. The natural 8/565 rate at .50 helps calibrate the comparison,
without treating connectedness as a semantic quality score or requiring perfect
handwriting. No fresh generation/audit bank was drawn by this diagnostic.

The selected [C8 implementation](./four_pixelcnn.py) has 20,401 allocated
parameters, including structurally masked-out coefficients. It has ten
independent gated blocks and dilations 1/2/4/1/2/4/1/2/4/8. Six focused tests
pass. Independent runtime probes verify zero current/future gradients, live
above-right context, and cached/full logits across all 784 fixture positions
within 8.94e-8. Boolean masks apply on every convolution, including after Adam
weight decay and EMA. Source is frozen at
`3f4a24da237089c06a69a1aea8c25a5b28cf63f0fbc80888a1d8abe14585e88b`.

C32 preflight projected approximately 55 minutes of CPU training. C8 was selected
before training based on measured resources: about 0.2283 seconds per batch,
3.10 seconds per cached 100-image generation bank, and approximately 10.1 minutes
total. The exact row/column cache accelerates inference without changing its
causal dependencies. All 136 protected inputs verified before launch. The fixed
2,400-batch C8 run completed in **574.28 seconds** of training/recording. Final
validation NLL is **0.08381179 RAW / 0.08389561 EMA nats/pixel**, or 94.79724 /
94.89205 bits/image. Training NLL is 0.08459173 / 0.08466567, so this experiment
does not show the train/validation gap seen in the code-prior experiment.

All **seven model tests pass without skips in 44.652 seconds**, including all
21 raw/EMA validation scores and both complete 100-image banks. Parallel full
teacher logits on the actual final samples reproduce **all 78,400 Bernoulli
decisions in each bank with zero mismatches**. This verifies the trained cache
sampler without drawing another bank. Both banks contain 100 different binary
images, no exact binarized-training-image matches, and at least 32 differing
pixels from the nearest training image.

Nevertheless, the [RAW](./code/fours_pixelcnn_v1/raw_all100.png) and
[EMA](./code/fours_pixelcnn_v1/ema_all100.png) grids contain many incomplete,
malformed or fragmented shapes. Both have 24/100 connectivity flags, compared
with 8/565 real binary fours and 2/100 thresholded B samples. The
[thresholded B reference](./code/fours_real_reference_v1/baseline_binary_known100.png)
keeps this comparison from rewarding binary sharpness alone. Neither C8 state
is promoted. Cache SHA-256 is
`9f0639998f0e83d199226482e8add769679a1d31fa43f9afc4085f3fb0bffacb`.
Two audit-ordering mock tests pass; the actual fresh200 audit is not invoked.
Existing sources, notebooks, audio and films are unchanged; the reserved audit
seed remains unused.

### Cheap continuous-latent VAE baseline

In parallel, [four_vae.py](./four_vae.py) tested a classic scratch VAE based on
[Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114), not a pretrained
codec. The encoder is 784-128-64 with separate eight-dimensional mean/log-variance
heads; the decoder is 8-64-128-784 with a Bernoulli-logit output. All 219,808
parameters train on the same binarized 5,277 fours and 2,400 batches of 100.
The per-image objective sums reconstruction BCE over 784 pixels and analytic
Gaussian KL over eight latents, with KL weight one. A private seed-43 stream
supplies posterior reparameterization noise. Validation uses one fixed posterior
noise draw per image, so scores are fixed one-sample negative-ELBO estimates,
not exact image NLL or accuracy.

Training/recording completed in **12.93 seconds**. RAW validation reconstruction
cost is 76.61121 nats/image and KL 13.62428, totaling **90.23549** negative-ELBO;
EMA totals **90.37929**. Five tests pass in 19.567 seconds, including independent
objective checks, no encoder call during generation and all 21 raw/EMA metric
records. All 103 protected inputs match. Source SHA-256 is
`f9f8e86db98b3f8fe6c711e2e0d49bb80e4e4878d1f642ba6177f5a9ecf18494`;
cache SHA-256 is
`b39bde96b8761722cad014b0fec71025ec63a879f8da9035207ff560c0356fa8`.

The [100 RAW](./code/fours_vae_v1/raw_all100.png) and
[100 EMA](./code/fours_vae_v1/ema_all100.png) previews use the first eight known
Gaussian coordinates as independent prior latent samples. They explicitly show
**decoder probability means**, not full binary image samples. Every input remains
in order. Although shapes vary, weak/blurry and ambiguous outputs remain, so this
baseline is not promoted and does not consume the fresh audit bank. Sharper
binary PixelCNN output cannot be considered an improvement merely by comparison
with these smooth conditional means.

### Matched-capacity convolutional VAE comparison

The next [architecture-only comparison](./four_conv_vae.py) keeps the dense VAE's
exact objective, binary observations, training/validation IDs, batch indices,
private posterior-noise stream, fixed validation noise, Gaussian prior inputs,
LR/Adam/EMA controls and decoder-mean output semantics. It changes the encoder
to two stride-two convolutions (1-16-32 channels), then 1568-64 and eight-dimensional
mean/log-variance heads. The decoder is 8-64-1568, reshaped to 32x7x7, then two
stride-two transposed convolutions (32-16-1), ending in unrestricted logits.

Its **220,913 parameters** differ by only 0.50% from the dense VAE's 219,808.
Loss, update, evaluation and generation functions directly reuse the pinned
parent functions; every declared input tensor matches the completed dense run.
Four focused preflight tests and independent source review pass. All 108
protected inputs match. A full-batch disposable benchmark measured about
0.01360 seconds/update and projected 32.6 seconds of training, approximately
54.2 seconds including evaluation and saving. Source is frozen at
`7513eb6b462c4ed40a8d48c3b653a299809f9d2e413b4d284c21110d9f5a7a9f`.
The fixed 2,400-batch run completed in **34.60 seconds** of training/recording.
RAW validation reconstruction cost is 65.80570 nats/image and KL 16.37333,
totaling **82.17903** negative-ELBO; EMA totals **82.24043**. This improves the
dense objective estimate but is not an exact image-likelihood or quality score.
The final private training RNG state and all seven declared input tensors match
the dense run exactly. All five tests pass without skips in **25.823 seconds**,
including replay of all 21 raw/EMA validation entries and both complete banks.
All 108 protected inputs match. Frozen cache SHA-256 is
`289491e26728507fe60f518e46dc5938008addd7513e4cdfb7750e8c43a12531`.

The [RAW](./code/fours_conv_vae_v1/raw_all100.png) and
[EMA](./code/fours_conv_vae_v1/ema_all100.png) grids show a partial improvement
over dense VAE in several strokes (13/33/35/45/65/83/99), with varied slant,
width and open/closed forms. Independent whole-bank review still finds faint
5/11, weak descenders at 17/26, collapsed shapes at 31/51/57, and 9/Y-like forms
at 63/79. These are structural errors, not only softness inherent in mean-image
displays. B remains more consistently readable overall. RAW and EMA are nearly
identical; neither is promoted. No sharpening, seed selection, extra Bernoulli
draws or fresh-audit generation occurred.

### Resource choice before further GPU work

Read-only hardware checks found an NVIDIA GeForce RTX 4060 with 8,188 MiB VRAM
and driver 610.88. The current environment reports PyTorch `2.15.0+cpu`, compiled
CUDA `None`, and `torch.cuda.is_available() == False`. This explains why the
measured runs used CPU, not why they generated malformed shapes. The
[official installation guide](https://pytorch.org/get-started/locally/) describes
CUDA-enabled builds separately from CPU builds. A separate GPU environment was
offered to the user and accepted through the subsequent request to continue.
The ignored `.venv-cuda` environment now has Python 3.12.14, official PyTorch
2.11.0+cu128, CUDA 12.8 and cuDNN 9.19. GPU matrix multiplication/autograd and
`pip check` pass. Exact GPU packages and the official wheel SHA-256 are recorded
in the frozen [local environment manifest](./code/cuda_environment.json).

**Installation incident:** the package-install tool selected the original CPU
interpreter despite the explicitly configured CUDA resource. It replaced CPU
torch with the GPU build and changed setuptools. The mistake was detected and
the subsequent installs used verified absolute interpreter paths. CPU torch
2.15.0+cpu was restored from its official wheel; original NumPy 2.5.5 and Pillow
13.0.0 remain unchanged. All seven prior CPU PixelCNN tests, including both
sample banks and all validation records, reproduce after repair (50.664 seconds).
CPU `pip check` passes. Setuptools is now 81.0.0; its pre-incident installed
version could not be established, so exact restoration of that build-tool
package is **not verified**. A cached wheel alone is not proof of its prior
installation. Existing project source/cache/notebook/audio/video bytes are
unchanged. The installer incident is not hidden as an untouched-environment claim.

### Paired CUDA capacity comparison

[four_pixelcnn_cuda.py](./four_pixelcnn_cuda.py) compares C8 and C32 in the same
new CUDA runtime, preserving the parent architecture, masks, binary data,
2,400x100 schedule, Adam/weight decay, LR and EMA. It loads the exact frozen
input tensors instead of regenerating shuffles or Gaussian starts across
PyTorch versions. The former CPU 2.15 result remains a separate reference, not
a bitwise GPU control. All factories protect CPU and all-device CUDA RNG states.

Training/evaluation use deterministic float32 CUDA, with AMP/TF32 off and
`CUBLAS_WORKSPACE_CONFIG=:4096:8` set before Python starts. All model/optimizer
snapshots are intended to be portable CPU tensors; generation uses the frozen
parent's CPU raster cache. Every one of the existing 100 starts remains visible.
Six core CPU/CUDA tests pass. Benchmarks measured 0.03789 seconds/batch and
253 MiB peak allocated VRAM for C8, versus 0.10409 seconds and 1,016 MiB for C32.
Estimated totals are 123 and 285 seconds, approximately 6.8 minutes paired.
The final persistence checks now pass: checkpoints recursively clone all
optimizer/model/RNG tensors to CPU, and both generated banks, PNGs and diagnostic
records are saved before any sampler-replay failure raises. The loader rejects
nonzero replay-mismatch reports. Eight focused tests pass in 7.667 seconds,
including actual CUDA optimizer snapshots and a fully mocked failure-retention
run. No model math changed. Source is frozen at
`b9e85efe5f11e5b14f227f8bc46ab6c6f5d5ae82e38b227360a6dea37360fbf4`.

The [paired run](./code/fours_pixelcnn_cuda_v1/) completed with the frozen
environment manifest bound into 141 protected hashes. GPU C8 completed all
2,400 updates in 96.12 seconds, with RAW NLL 0.08381150 and EMA 0.08389532
nats/pixel, closely matching the old CPU reference. C32 completed in 264.17
seconds, reaching RAW 0.07644662 and EMA 0.07652907 nats/pixel. All ten final
tests pass (51.708 seconds); all four complete 100-image banks have zero
cached/full-teacher categorical mismatches. C32 improves over C8 visually,
but incomplete and ambiguous forms remain; neither replaces residual B.

### Lossless binary-patch autoregressive Transformer

[four_patch_transformer_cuda.py](./four_patch_transformer_cuda.py) changes the
generation model, not the data split, batch schedule or sample selection.
Each binarized image becomes 196 nonoverlapping 2x2 patches. Each patch is one
of all 16 possible bit patterns, so this representation is exactly reversible:
there is no trained codec, quantization loss or pretrained decoder. The model
predicts the next patch from the already generated prefix, starting with BOS.

The 822,672-parameter model has four pre-LayerNorm attention blocks, width 128,
four heads, FFN width 512 and dropout 0.1. Training uses AdamW, gradient clipping,
100-step LR warmup to 0.0003, a hold through update 1,200 and cosine decay to
0.000003 at update 2,400. It uses the identical saved 2,400x100 batches of all
5,277 training fours and all 565 held-out validation fours. Deterministic
float32 CUDA training has no AMP/TF32. The private dropout RNG is isolated.
Sampling uses CPU float32 logits, float64 Gaussian-CDF uniforms from the passed
noise tensor, exact categorical inverse CDF at temperature 1, and no truncation.
An incremental KV cache is checked against all 196 full-teacher predictions.

The [fixed run](./code/fours_patch_transformer_cuda_v1/) completed training and
recording in **192.047 seconds**. RAW validation NLL is 0.282876853 nats/patch,
or 0.070719213 nats/pixel / 79.988587 bits/image; EMA is 0.283230577 nats/patch.
These are exact binary-density units, not classification accuracy or an
image-quality score. With dropout disabled, RAW training NLL is 0.279401:
the 1.24% validation gap is not evidence of strong overfitting. Both original
100-image banks have zero categorical replay mismatches out of 19,600.

Verification passes **23 checks**: 16 CPU preflight checks in the original CPU
environment (32.061 seconds), plus three GPU and four actual-recorded checks
in the CUDA environment (39.105 seconds). The initial combined invocation had
three test-harness failures: a CPU-only factory-query assertion ran on a CUDA
build, and two pre-run authorization fixtures encountered the correctly
existing output directory after completion. The separate
[post-run fixture](./test_four_patch_transformer_postrun.py) models the intended
pre-run conditions without editing the frozen generator or its original tests.
All actual recorded checks passed in both invocations. The
[recorded tests](./test_four_patch_transformer_recorded.py) recompute all 21
saved validation states, CPU optimizer snapshots, both 100-image banks and
every PNG cell. There are only 21 development checkpoints, not a 2,400-state
film cache. The old renderer and film are not repurposed for this model.

Whole-bank review of the known 100 starts found progress over C32 but no clear
win over B. An additional [200-start development comparison](./code/fours_patch_transformer_cuda_v1/reference730042_200/)
uses the **already inspected seed 730042**, not a fresh audit. It retains all
RAW, EMA, grayscale B and thresholded B outputs. Both patch states flag 5/200
fragmented shapes versus 18/200 for thresholded B (real binary validation:
8/565). Both have 200 distinct binary images, no exact binary training-image
matches, and zero full-teacher replay mismatches out of 39,200. Connectivity
and exact-image uniqueness do not establish semantic correctness or novelty.
Missing arms and C/7-like shapes remain. RAW has a small whole-bank visual
preference over EMA, consistent with its lower validation NLL.

That broader development evidence justifies **one frozen fresh audit**, not
production approval. [four_patch_audit.py](./four_patch_audit.py) pins final
RAW state `b093075fdb2f2bd6e54fdba91afc9df95619e15ac98a231fb7e95d0f0f40a739`
and writes its selection and reason before drawing the reserved seed 730043.
It retains all 200 samples, Gaussian tensors, uniforms, codes and logits;
compares frozen residual B in grayscale and binary; forbids output overwrite;
and permits no training, filtering or retuning. The completed results are
recorded below. No production replacement, push or upload has been performed.

#### Completed fresh 200-start audit

The single seed-730043 audit completed successfully. **This bank is now exposed
and must never be described as unused in later model selection.** Its closed
selection record predates the draw. Every output is retained in original order:

- [Patch RAW outputs 1-100](./code/fours_patch_transformer_cuda_v1/fresh730043_200/selected_page1.png)
- [Patch RAW outputs 101-200](./code/fours_patch_transformer_cuda_v1/fresh730043_200/selected_page2.png)
- [All patch and paired baseline evidence](./code/fours_patch_transformer_cuda_v1/fresh730043_200/)

All **11 audit tests pass in 31.369 seconds**, with no skips: seven synthetic
guard/failure-retention tests and four actual-recorded tests. The latter
regenerate both generators from the saved noise without optimizer calls,
redrawing, filesystem mutation or caller CPU/CUDA RNG changes; verify all six
PNG pages pixel-for-pixel; and recheck the frozen sources, caches and states.
The patch sampler has **0/39,200 full-teacher decision mismatches**, with maximum
cached/full logit difference 0.000006198883. Both patch and thresholded B have
200 distinct binary images and zero exact binary training-image matches.
This does not prove general novelty or absence of memorization.

The development connectivity advantage did **not** replicate strongly:
patch flags **10/200** fragmented images versus **11/200** for thresholded B.
Grayscale B flags 12/11/29 at thresholds 0.25/0.5/0.75; the real binary
validation reference flags 8/565. These are connectivity diagnostics, not
recognition accuracy. An unbroken but misshapen glyph is not thereby a good four.

Main and independent read-only whole-bank reviews agree: there are many
recognizable, genuinely varied fours, but **no clear semantic win over B**.
Patch examples 18/85 are overfilled; 33/62/65/129 have incomplete or ambiguous
structures. B has its own incomplete/ambiguous outputs. Neither all-real MNIST
fours nor either generated bank is perfectly uniform or perfectly legible.
The evidence does not support claiming style collapse, guaranteed four accuracy,
or a successful production-quality repair. **Do not promote this trial into the
film or retune on the exposed audit while calling it fresh.**

The frozen numerical audit report intentionally retains its original
`visual_review=PENDING` field from before inspection; this section and the
[local review ledger](./code/fours_repair_review.json) record the later completed
human-style visual assessment without rewriting the original audit evidence.
Audit source SHA-256 is
`fcf053accc3f05f9da617e7d2b30bfed750448be548d8644410368ab4a9e00c7`;
audit cache SHA-256 is
`a7bd8d23b694e0a1d91f889826c6b77d371cfea0dc1479e2d655578b8f07b207`.
All commands are complete. No new film, commit, push or upload was performed.

### From-scratch grayscale WGAN-GP quality prototype

The user approved a new convolutional WGAN-GP experiment after the patch model
failed to establish a clear semantic improvement. This is a different
generative objective, not another claim that lower noise MSE proves better
digits. The generator maps 128 Gaussian values directly to an image; a critic
learns to score real versus generated images. The critic objective is
`mean(D(fake))-mean(D(real))+10*mean((norm(grad_x D(x_hat),2)-1)^2)`;
the generator objective is `-mean(D(G(z)))`. The gradient penalty requires
differentiating through the input gradient, and the critic has no batch
normalization or sigmoid. See the
[original WGAN-GP paper](https://arxiv.org/abs/1704.00028).

The [pre-run declaration](./code/wgan_gp_plan.json) freezes the budget before
training: **2,400 generator updates and 12,000 critic updates**, with five
critic updates per generator update and 100 real images per critic batch.
That is **1,200,000 real-image presentations**, five times the real-data work
of the 2,400-batch prototypes. It is not a matched-budget architecture ablation
or a reproduction of the original paper's all-digit TensorFlow MNIST setup.
The budget difference was explicitly announced before training.

The same 5,277/565 train/validation four identities are retained. Original
grayscale pixels are normalized affinely to [-1,1], not binarized. No images
are curated, augmented or silently replaced. The existing frozen 12,000-batch
schedule from the previous long-run experiment is reused directly: all 227
complete shuffled passes and the remaining 2,121 indices were checked, and
the first 2,400 batches match the original saved schedule exactly. Existing
archives and cached tensors are read; no official test examples are loaded.

The original 100-start seed-730041 bank is development evidence. The already
exposed seed-730043 bank may be used for a complete 200-image development
comparison, but is no longer independent. If a final RAW/EMA state merits a
new audit, the entire final state hash and reason must be saved before the
single newly reserved seed-730044 draw. All outputs are retained in original
order, including failures, with no rejection, temperature tuning or seed search.
Critic scores, GAN losses, connectivity counts and pixel uniqueness are not
recognition accuracy or proof of semantic quality or novelty.

Only 21 development states are planned, not a full 2,400-state film cache.
This experiment does not alter the old notebook, diffusion source, renderer,
audio, movies, or approved film batch-to-frame mapping. No new film, package
installation, commit, push or upload is part of this trial.

Seven CPU preflight tests pass (7.125 seconds), covering the analytic GP
derivative, unit-gradient GP for batch sizes one and two, detached critic-phase
fakes, generator-phase input gradients through the frozen critic, missing or
nonfinite gradient rejection before Adam, RNG/mode restoration, independent
CPU snapshots and the exact stored data schedule. Eight comparison-protocol
mock tests pass, including partial-development rejection before a fresh draw.
The generator has 973,761 parameters and the critic 113,505.

A disposable GPU benchmark passed: a complete 5D+1G cycle including GP
double-backward averaged 0.079544 seconds, projecting 190.91 seconds of compute
plus checkpoint/evaluation time. Peak allocated memory was 143,516,160 bytes.
No real training images or official test examples entered the benchmark;
caller CPU/CUDA RNG was preserved. Source is frozen at
`ca82f801f2c46d9f0d142d4b627cf53d068faa059eb0d48dac4cfb420f34369b`.

#### Completed WGAN trial and whole-bank assessment

The declared run completed at exactly **2,400 generator / 12,000 critic updates**
in **195.170810 seconds** including checkpointing and validation. It saved 21
G/EMA/critic states and both optimizer/private-RNG snapshots. Final averaged
critic-phase GP is 0.005813584 and input-gradient norm 1.0340815. Final critic
mean differences are 0.8662276 RAW and 1.0778060 EMA, using the same current
critic. None of these values is recognition accuracy or a cross-model quality
ranking. All 42 RAW/EMA held-out critic diagnostics were separately recomputed
from the 21 saved G/D states and matched exactly.

**All 23 checks pass, no skips:** 18 CPU/model/protocol/serialization fixture
tests in 8.809 seconds, then five actual-recorded tests in the declared Torch
2.11 environment in 20.836 seconds. Checks include native CPU storage tags,
both Adam counters and buffers, every checkpoint, exact final 100-image
regeneration without an optimizer, all output pixels, mode/RNG preservation,
batch-versus-single-image agreement at the declared float32 tolerance, and
all 145 protected input/source/environment/prior-asset hashes. Editor
diagnostics are clear. No packages were installed during this experiment.

The full [known 200-start comparison](./code/fours_wgan_gp_v1/known730043_200/)
retains every native grayscale output in the original order:

- RAW: [1-100](./code/fours_wgan_gp_v1/known730043_200/raw_page1.png), [101-200](./code/fours_wgan_gp_v1/known730043_200/raw_page2.png).
- EMA: [1-100](./code/fours_wgan_gp_v1/known730043_200/ema_page1.png), [101-200](./code/fours_wgan_gp_v1/known730043_200/ema_page2.png).
- Frozen B: [1-100](./code/fours_wgan_gp_v1/known730043_200/baseline_page1.png), [101-200](./code/fours_wgan_gp_v1/known730043_200/baseline_page2.png).

The B tensor exactly reproduces its previous frozen bank. Both WGAN 200-image
banks were also regenerated exactly and all **600 displayed cells** across
the six pages verified pixel-for-pixel. Completion is recorded only after all
pages and provenance/RNG postchecks; a fresh audit must verify that completion
record, all 11 artifacts, both state hashes and its selected state's identity.
Partial metrics files do not authorize a fresh draw.

Each bank has 200 distinct eight-bit images and zero exact training matches
after thresholding both sides at 0.5. Unique nearest training examples number
195 RAW, 193 EMA and 196 B. These are limited copying/diversity diagnostics,
not proofs of novelty or complete style coverage. Fragmentation at thresholds
0.25/0.5/0.75 is **10/23/54 RAW**, **10/19/44 EMA**, versus **12/11/29 B**.
In particular, the 0.5 counts are not classification errors or accuracy.

Main and an independent read-only review inspected every RAW/EMA/B output.
There are many recognizable fours and varied widths, slants and open/closed
tops, without obvious style collapse. But missing arms, malformed crossings,
disconnected/faint strokes and C/U-like shapes remain, for example at WGAN
20/34/70/132/168. B has its own failures, including 33/140. **Neither RAW nor
EMA provides a clear whole-bank semantic improvement over B. Neither is
promoted into the film or selected for a fresh audit. Seed 730044 remains
undrawn.** There was no extra training, sample filtering or seed search.

The fixed numerical reports retain their original pending-visual-review
fields; this section and the [review ledger](./code/fours_repair_review.json)
record the completed later assessment without rewriting measured evidence.
Run source fingerprint:
`05a84d99f70b051ea6f459e1bd05d7595e0e49e06e2186d08e8baefb90e84c29`.
Run cache SHA-256:
`9950d3bd26625a7381043bd9c52ae8b9802ee0536caf42e79faeeeca9fbdc62f`.

Status: all training, comparisons and checks are finished. Existing notebooks,
models, audio and films are unchanged; no new film, commit, push or upload.

### Paired independent and optimal-transport flow matching

The user approved a new local experiment and Main selected OT-CFM, based on
the [original paper](https://arxiv.org/abs/2302.00482) and its
[official MNIST example](https://github.com/atong01/conditional-flow-matching/blob/main/examples/images/mnist_example.ipynb).
The [pre-run declaration](./code/otcfm_plan.json) is frozen at SHA-256
`9cbf38aa653c43941b3059b285eb05879e2c0e733b4dc2bdd989e2142afa521e`.
This is an educational four-only adaptation, not a reproduction of that
all-digit example or a guarantee that newer methods give better handwriting.

[four_otcfm.py](./four_otcfm.py) keeps the 157,585-parameter residual backbone
but uses continuous float32 time, sinusoidal angles `199*t`, and a direct
learned velocity. No inherited integer-time/image restrictions or diffusion
v-to-epsilon conversion enter this field. The path is
`x_t=(1-t)*Gaussian+t*real`, with regression target `real-Gaussian` and sigma 0.

There are two from-scratch runs, **2,400 batches of 100 each / 4,800 total
optimizer updates**. I-CFM pairs the stored real batch with Gaussian noise in
its original order. OT-CFM uses an exact balanced one-to-one assignment that
minimizes squared pixel distance. Both use identical initial weights, private
seed-43 Gaussian/time streams, the same original grayscale four split and
saved batch schedule, Adam LR/EMA settings and final-state rule. Only pairing
changes between these controls. Every occurrence is preserved, including
duplicate image identities at shuffled-pass boundaries. This is minibatch
transport, not a population-optimal-transport claim or default replacement
sampling from the reference library.

The [pure NumPy assignment solver](./four_ot_assignment.py) passed all 13
[tests](./test_four_ot_assignment.py), including brute-force optima, duplicate
occurrences and independent primal-dual certificates at sizes 100 and 565.
No SciPy, POT or other package was installed. The pinned model
[test file](./test_four_otcfm.py) SHA-256 is
`17afd74ac8e990c4e64f090ecd7c1d1f2a5280c5db4a2afa241818d1c804e45b`;
the exact-file rerun discovers **15 tests**, all passing in 13.419 seconds.
The model source is frozen at
`f3288754ce27bf4857898b9d5ee4599d7b0edb81f3cb366d53a34384f15864a6`.

Both models score the same two fixed held-out regression tasks. Private seed
44 fixes Gaussian noise and continuous times once before training; the OT
validation task uses **one full 565x565 assignment**, independent of evaluation
chunk size. Error is weighted by actual pixel/sample count, including the
short final chunk. Different-task MSEs are not compared as image quality.

Sampling is fixed **64-step Heun / 128 field evaluations per trajectory**,
including the final t=1 evaluation. There is no intermediate clipping; the
raw normalized terminal is retained, with final clipping only for display
and overshoot diagnostics. Four complete final 100-image banks are retained.
Any subsequent known-200 comparison includes all four fields and frozen B.
Fresh seed 730044 remains gated on completed artifact hashes plus an explicit
durable visual review of all 100/200 outputs and the exact chosen weights.

The disposable GPU benchmark projected 489.35 seconds plus checkpoint I/O for
the pair. It verified zero real-data updates and preserved caller CPU/CUDA RNG.
Only 21 development states per run are recorded, not a full film cache. The
original notebook, sources, renderer, audio, movies and film mapping remain
untouched. Both fixed runs completed: I-CFM training/checkpoint recording took
127.160 seconds and OT-CFM 175.139 seconds (generation excluded). The four
known-100 banks show varied fours but no clear whole-bank win over B. The
[complete known-200 comparison](./code/fours_otcfm_v1/known730043_200/) retains
all 200 starts from the already-exposed seed 730043 for every field and B.
Two whole-bank visual reviews inspected all ten pages (1,000 images): both
find a mixed/near tie, not a clear legibility/completeness win over B or an OT
advantage over I-CFM. RAW and EMA are very close; neither state is selected.
No retuning, push or upload has occurred.

Most outputs are recognizable and retain stroke/slant variation. Recurring
uncured examples include 33 (fragmentary/near-vertical), 94 (slash-like),
116 (2-like), 140 (broken left structure), and 165 (detached mark and diagonal).
OT also has a shortened descending stroke at 121 and stray marks at 133,
175 and 192. These illustrate a whole-bank judgment, not selected-only scoring;
B has weak cases too. The [durable quality gate](./code/fours_otcfm_v1/quality_gate.json)
records **no promotion, no candidate/state selection, and no fresh approval**.
Seed 730044 was not drawn. The original film remains unchanged.

Fixed regression diagnostics at final update 2400 are:

| Field | Independent-task velocity MSE | OT-task velocity MSE |
| --- | ---: | ---: |
| I-CFM RAW | 0.15864912 | 0.11780322 |
| I-CFM EMA | 0.15881027 | 0.11796892 |
| OT-CFM RAW | 0.16605842 | 0.10450734 |
| OT-CFM EMA | 0.16601160 | 0.10466033 |

OT improves its fixed OT task but worsens the independent task. Neither
column is accuracy or semantic image quality. At the fixed 0.5 threshold,
fragmentation flags are I-CFM RAW/EMA 17/19, OT-CFM RAW/EMA 22/21, and B 11
out of 200. Every bank has 200 distinct 8-bit images and zero thresholded
exact training matches; those facts do not prove semantic diversity, novelty
or generalization.

A post-run loading check found NumPy float64 values in diagnostic certificate
metadata. This is not a tensor or training failure. The original producer,
checkpoints, source pins and declaration remain frozen. A separate
[checkpoint compatibility helper](./four_otcfm_checkpoint_io.py) converts only
those metadata scalars in new derived files, after checking an independently
captured whole-original/source snapshot. It uses scoped trusted NumPy globals
with `weights_only=True`, not unrestricted unpickling. Derived replay uses the
ordinary restricted loader and a separately pinned completion manifest; every
tensor path, dtype, shape and byte digest must survive the round trip.
All **45 real PT files** migrated successfully without changing any original
artifact or tensor bits. The trusted derived-manifest SHA-256 is
`9f50215f7823f1fc32a6be69da22c9fb77bd5ff1b0fe8d16d7f78b56d1ebf0cd`.
The helper remains frozen at
`ebc93625e216a32f4895e088642da53b83f065608189ae5d6840c0fb117ed2dc`.
PyTorch's lazy RNG imports register additional default serialization classes;
the new comparison consumer temporarily removes user safe globals around each
verified load, adds none, and restores the exact saved entries on every exit.
This does not edit or relax the frozen helper. See the official
[restricted-loading guidance](https://docs.pytorch.org/docs/2.11/notes/serialization.html#torch-load-with-weights-only-true).

Verification comprises **41 passing tests, no skips**: 13 solver, 15 pinned
model/protocol, 3 compatibility, 8 comparison, and 2 actual recorded-run tests.
Actual recorded replay passed in 74.455 seconds, checking all 42 optimizer
checkpoints, paired streams, and exact regeneration of all four complete
100-image banks and their 400 PNG cells. The separate
[post-run audit](./four_otcfm_recorded_audit.py) recomputed all **168 held-out
state/task MSEs exactly** from the saved fixed tasks (no new assignment/noise)
and checked all **1,000 known-comparison PNG cells** in 14.126 seconds.
Its [report](./code/fours_otcfm_recorded_validation_audit.json) sits outside
the frozen original-output root. Caller CPU/CUDA RNG and protected hashes
were preserved. There are no remaining training, comparison or audit jobs.

### Neural spline density flow

The next local test changes the generator family to an invertible density
model based on [Neural Spline Flows](https://arxiv.org/abs/1906.04032), an
established method not previously tested in this project. This is an educational
adaptation, not a reproduction of the paper or a promised quality improvement.
[four_spline_flow.py](./four_spline_flow.py) has 286,264 parameters: squeeze
28x28 into 4x14x14, four ActNorm/permutation/channel-half spline blocks, squeeze
into 16x7x7, then four more blocks. Each conditioner has width 32. Each scalar
spline has eight rational-quadratic bins with positive floors, identity linear
tails outside [-3,3], and an analytic inverse. Algebra/log determinants use
float64; learned convolution weights and external images remain float32.

[four_spline_experiment.py](./four_spline_experiment.py) retains the unfiltered
5,277/565 four split and original 2,400 batches of 100. Original 8-bit grayscale
is uniformly dequantized, not binarized. Private CPU streams are separate:
45 for one explicit ActNorm initialization on the first stored training batch,
43 for training dequantization, 44 for fixed held-out evaluation, and 46 for a
fixed final training-set diagnostic. Adam/LR and EMA .995 follow the existing
schedule. There is no augmentation, pretraining, sample selection or official
test access. Sampling inverts all 784 supplied Gaussian coordinates; raw pixel
terminals are saved before display clipping. Mathematical invertibility is not
a guarantee of distinct readable styles after display quantization or clipping.

The objective is `mean(-log_prob/784+log(256))`, in nats/dimension. Expected
uniform-dequantization loss upper-bounds discrete NLL; one fixed noise draw is
only a Monte Carlo estimate of that objective, not a certified discrete NLL or
semantic accuracy. A synthetic-only GPU benchmark measured 0.202/0.210/0.205
seconds per update, projecting 492.96 seconds for 2,400 updates before recording
overhead. CPU inversion of 100 synthetic latents took 0.133 seconds. No real
images or official test data entered that benchmark; caller RNG was preserved.
Correctness tests and an independent source review precede real training.

Preflight is complete: all 29 model/math tests and seven focused
[runner tests](./test_four_spline_runner.py) pass in the exact Torch 2.11
runtime. The inverse rejects material negative/nonfinite discriminants and
repairs only scaled float64 roundoff. The final frozen benchmark projects
473.42 seconds of updates; initialization and checkpoint I/O add overhead.
The [plan](./code/spline_flow_plan.json) binds four producer/test hashes, all
seven fixed-input tensor hashes and the exact first scheduled initialization
batch. It is frozen at
`556feeac47d2890b1e7fc16557bd185e5b2491d668ca6870dd679dd6a7769bae`.
All 275 historical protected artifacts verified before launch. The single
recorded 2,400-update run completed in **508.522 seconds** of training and
checkpoint recording (514.412 seconds including final diagnostics/sampling).
The original 275 protected artifacts and caller CPU/CUDA RNG were preserved.

| Fixed final density estimate, bits/dimension | RAW | EMA |
| --- | ---: | ---: |
| Training set, private46 dequantization | 1.28306808 | 1.28583100 |
| Validation set, private44 dequantization | 1.28160493 | 1.28432731 |

These similar estimates do not establish semantic sample quality. Two
independent whole-bank visual reviews covered all known-100 RAW/EMA/B images
and all six [known-200 comparison pages](./code/fours_spline_flow_v1/known730043_200/):
**both spline states are clearly worse than B**. Disconnected fragments,
isolated bright specks, missing coherent digit structure and nearly blank
images recur throughout the banks. RAW and EMA are visually very similar;
EMA provides no meaningful recovery. This is a failed compact-model/budget
quality trial, not a claim that neural spline flows generally cannot learn MNIST.
The [durable gate](./code/fours_spline_flow_v1/quality_gate.json) selects neither
state, retains B and keeps fresh seed 730044 unused. No extra training or
post-output hyperparameter changes occurred.

At threshold .5, connectivity flags are **123 RAW / 123 EMA / 11 B** out of 200;
all three banks nevertheless have 200 unique quantized images. RAW/EMA have
only 59 different nearest training images versus 196 for B. These are
diagnostics, not digit-recognition accuracy, semantic coverage or novelty proofs.
The same input index is not a matched handwriting-style comparison across
generator families.

The complete **65-test suite passed without skips in 18.628 seconds**: 29
model/math tests, seven frozen runner tests, 16 broader producer fixtures,
three actual recorded-run tests and ten comparison fixtures. Recorded checks
verify all 21 optimizer snapshots, all 42 RAW/EMA states, the private43 stream,
the separate fixed dequantization tasks, and exact reconstruction of both
complete 100-image sample/terminal banks and their 200 PNG cells. Two broader
synthetic CPU-Adam fixtures initially hit PyTorch's CUDA-wheel internal
availability probe; a test-only mock on those CPU optimizer instances fixes
that harness portability issue while retaining all GPU-access guards. No
frozen model or runner bytes changed.

The [saved-task audit](./four_spline_recorded_audit.py) independently recomputes
all **42 validation records and both final training-set diagnostics exactly**,
checks all **600 known-comparison PNG cells**, and preserves all watched bytes
and CPU/CUDA RNG. It passed in 29.133 seconds; the [report](./code/fours_spline_recorded_validation_audit.json)
sits outside the run root. Thus 800 new PNG cells were checked against their
actual tensors, not just inspected as screenshots.

A [separate precision diagnostic](./code/fours_spline_precision_diagnostic.json)
uses identical frozen weights and existing noise, with an in-memory float64
network. Maximum inverse round-trip errors are 2.02e-12 RAW / 2.30e-12 EMA;
maximum displayed-pixel changes from the original float32 samples are only
1.32e-5 / 1.49e-5. Numerical rounding therefore does not explain the substantial
visual failure. Original float32 cached outputs remain authoritative and
unchanged. No notebook, renderer, audio, movie, GitHub or YouTube asset was
changed, and no jobs remain running for this trial.

### Masked categorical diffusion

This new local trial changes both the objective and representation. It uses an
absorbing MASK pixel, following the discrete-state/mask ideas in
[D3PM](https://arxiv.org/abs/2107.03006) and
[posterior-based discrete flow matching](https://arxiv.org/abs/2407.15595).
It is an educational adaptation, not those papers' architecture, full
variational objective or reference Euler solver.

[four_masked_diffusion.py](./four_masked_diffusion.py) is a from-scratch
864,480-parameter bidirectional Transformer: 16 grayscale categories plus a
separate input MASK, 32-component pixel embeddings, 196 lossless 2x2 patch
groups, width 128, four attention heads, four pre-LayerNorm blocks, a
512-wide feedforward layer per block, continuous-time conditioning and a
zero-initialized 16-category pixel head. There is no learned codec,
pretraining, causal mask, dropout, guidance or label conditioning.

The same 5,277 training and 565 held-out original fours and 2,400x100 occurrence
schedule are retained. Pixels become `round(15*original_gray)`, preserving all
examples in 16 grayscale levels rather than binarizing them. At continuous
time t each target pixel is independently visible with probability t;
otherwise it is MASK. Training minimizes total clean-pixel cross entropy at
masked positions divided by the actual masked count. This is posterior
denoising CE, not exact image likelihood or recognition accuracy. The private
CPU43 stream draws times then pixel uniforms; fixed held-out and final
training diagnostics use separate CPU44/46 streams. Adam/LR and EMA .995
follow the existing schedule, with no clipping or weight decay.

Generation begins fully masked and performs 64 parallel reveal steps. Uniform
preassigned reveal times give conditional reveal probability `h/(1-t)` for the
linear absorbing path. Each pixel receives one categorical draw from the
current posterior and is never replaced after commitment. The finite-grid
factorized posterior is an approximation to a full joint image sampler.
There is no confidence/top-k selection, temperature adjustment, clean-image
input, nearest-image retrieval, final cleanup or rejected sample.

For cross-family input bookkeeping, the byte representation of all 784 float32
coordinates of each stored Gaussian row is SHA-256 hashed into a private CPU generator
seed, producing independent pseudorandom reveal/category planes. This is a
declared deterministic expansion of the exposed inputs, not Gaussian
corruption and not a matched handwriting-style comparison. Both final RAW
and EMA use the same row-derived streams. Existing seeds 730041/730043 are
development only; fresh 730044 is not used. B will be compared both in native
grayscale and with the same 16-level output quantization.

All 17 focused tests passed before launch (including path endpoints, full
backward, integer/continuous-time contracts, per-row stream invariance, exact
categorical boundaries, reveal-once behavior, source guards and CPU replay).
The [frozen plan](./code/masked_diffusion_plan.json) binds four source/test
hashes and ten fixed input hashes at SHA-256
`ec903c5cb36e035d895e25a22a1d43d3196c41c850f49090053a542312fb6c84`.
All 327 historical artifacts verified unchanged. The synthetic-only released
GPU benchmark measured .06961/.06807/.06694 seconds/update, projecting 163.69
seconds of update work; CPU sampling 100 rows took 22.217 seconds. The one
fixed 2,400-update training run completed in 176.527 seconds, or 224.795 seconds
including final diagnostics and both 100-image banks. All source/plan/input
pins and the 327 historical artifacts verified unchanged; caller CPU/CUDA
RNG was restored. This is a different method and larger architecture, not a
compute-matched causal ablation of B.

| Final fixed posterior CE, nats/masked pixel | RAW | EMA |
| --- | ---: | ---: |
| Training task, private46 | 0.38883456 | 0.38987728 |
| Validation task, private44 | 0.38724913 | 0.38831587 |

The completed [four-bank known-200 comparison](./code/fours_masked_diffusion_v1/known730043_200/)
contains all RAW, EMA, native B and 16-level B outputs in their original order.
Main reviewed both initial 100-image candidate grids, all eight comparison
pages (800 images), and all 100 quantized held-out reference images. No second
independent visual reviewer is claimed for this trial.

The result is substantially better than the preceding spline trial: most
samples are recognizable fours, with varied widths, slants and open/closed
forms. However, broken bars, local holes, detached marks and ambiguous loop/Y
forms remain throughout both banks. Neither final state establishes a
whole-bank legibility/stroke-integrity gain over B. The quantized B control
remains coherent, so display quantization alone does not explain the gap;
effects of training representation and architecture have not been isolated.
The [durable gate](./code/fours_masked_diffusion_v1/quality_gate.json) selects
neither candidate, retains B, and leaves fresh seed 730044 unused.

Connectivity flags at .25/.50/.75 are 24/49/79 RAW, 21/41/76 EMA, 12/11/29
native B and 12/11/32 quantized B out of 200. Every bank has 200 distinct
8-bit images. These are diagnostics, not a count of readable fours or proof
of coverage/novelty; the visual judgment did not use CE or fragmentation as
semantic accuracy.

All **19 tests passed without skips in 58.792 seconds**, including the two
actual recorded-run checks. They verify the original data and q16 mapping,
private44/46 task provenance, all 21 optimizer/private43 snapshots, all 42
RAW/EMA states, exact regeneration of both final 100-image banks (including
token/reveal/seed tensors), and every one of their 200 PNG cells.

The [post-run audit](./four_masked_audit.py) recomputes all **42 saved validation
records and both final training diagnostics exactly**, loads rather than
redraws the fixed tasks, and verifies all 800 comparison cells plus 100 real
reference cells. Its [report](./code/fours_masked_validation_audit.json) passed
in 20.649 seconds with protected hashes and caller RNG unchanged. In total,
**1,100 PNG cells** matched their actual tensors. No training, sampler settings,
or examples were changed after seeing outputs. No notebook, renderer, audio,
movie, commit, push or upload was changed/performed. This trial is complete
and has no remaining jobs.

## Metric and image interpretation

Reported monitor, validation and test MSE is **derived epsilon-prediction error**;
the separate training curve reports v MSE. Neither is classification accuracy,
likelihood, pixel-reconstruction error or an image-quality score. Low noise MSE
does not guarantee recognizable digits. The fixed all-eight generation grid and
trajectory are separate visual evidence; malformed, ambiguous or incomplete
outputs must remain visible.

The notebook's validation task starts with actual corrupted held-out images. Its
predicted x0 is a noise-task inspection reconstruction. It is distinct from
unconditional synthesis, which receives only Gaussian initial noise. Gaussian
targets and x_t can exceed [-1,1]. Signed previews use a fixed [-1,1] display
mapping and clip only for display; the training loss does not clip epsilon.
The v target and v output are also unbounded. The DDIM algorithm separately
clips predicted x0 to [-1,1] and recomputes the
consistent epsilon direction. It uses eta=0 and draws no new noise.

## Read the visual replay

The renderer draws **48,928 curves**, one per unique shared convolution or
transposed-convolution coefficient. Each curve represents one learned value,
not every spatial application of that kernel value. Cyan/coral encode sign;
bend encodes magnitude; brightness combines magnitude with change since the
previous training batch. The **5,120 time-MLP/projection weights** appear as
signed matrix cells, and **705 affine/bias values** appear separately. The latter
contain 352 GroupNorm affine values and 353 biases. All 54,753 parameters are
accounted for, with the reused bottleneck time projection counted only once.

The learned OUT curves end at **v_pred**. The rotation
`epsilon=sqrt(1-alpha_bar)*x_t+sqrt(alpha_bar)*v_pred` has fixed schedule
coefficients and is shown as a fixed operation. Residual identity paths and
concatenation are also fixed operations rather than invented learned weights.
Node fills are signed spatial means of activations for the displayed **noisy
validation probe and its timestep**. Those probe activations are distinct from
the unconditional Gaussian sample shown alongside the network; they are not
digit-class probabilities or a claim that the probe generates that sample.

**Live MSE** is derived epsilon MSE over the fixed 256-image monitor with fixed
corruptions. **Best MSE** is its running minimum, not a validation-selected final
state. Gold points mark full-validation epsilon MSE every 120 updates. The
training v-MSE EMA is separately labelled and has a different objective/weighting.
The first four declared Gaussian starts rotate every 24 advancing model states;
each frame still loads a new completed training-batch state. A sampling trajectory
within one state is inference, not another training update.

## Native 4K production workflow

The original Episode 08 soundtrack is **Shapes in the Mist**, composed for this
episode and documented in the [audio notes](../audio/README.md). Its verified
[local AAC master](../audio/generated/episode_08_ambient_v3_100s.m4a) and
[provenance manifest](../audio/generated/episode_08_ambient_v3_100s.json) are
separate from the training cache. The shared exporter copies the AAC stream.

Native-film production is **complete and verified**. Both local versions contain
2,400 native 3840 × 2160 frames, 24 fps and exactly 100 seconds, with every
post-batch checkpoint used once. Video is H.264 High, yuv420p, BT.709 limited
range. The sound film contains the exact original AAC stream; the silent master
contains the identical compressed video stream without audio.

- [4K film with Shapes in the Mist](./video/mnist_diffusion_connections_100s_4k_ambient_unique.mp4)
- [Silent 4K master](./video/mnist_diffusion_connections_100s_4k.mp4)
- [Local production verification](./code/4k_production_verification.json)

The encoded first and final frames were visually inspected. Model source, cache,
renderer and soundtrack master hashes are unchanged. All seven earlier notebooks
and twenty pre-existing movies match their pre-task SHA-256 fingerprints.

Training, all 24 model/cache tests, the seven-cell notebook check and the complete
fixed generation grid are also verified. To preview or reproduce production in
a checkout without existing output movies, export only Episode 08:

```powershell
& '.\.venv\Scripts\python.exe' -m rendering.render_4k --episodes 8 --preview
& '.\.venv\Scripts\python.exe' -m rendering.render_4k --episodes 8 --silent-master
```

The [shared exporter](../rendering/README.md) owns native 3840 × 2160 production,
2,400 frames / 24 fps / 100 seconds, color/audio checks and the silent-master copy.
The model and notebook do not run these commands or render a film. Existing
movies and audio masters are not overwritten. This episode remains local: no
commit, push or YouTube upload was performed.

## Local use and cache contract

From the repository root, use the existing environment without package installs:

```powershell
& '.\.venv\Scripts\python.exe' '.\episode-08-mnist-diffusion\diffusion.py' --train
& '.\.venv\Scripts\python.exe' -m unittest discover -s episode-08-mnist-diffusion -v
```

The ignored [local cache](./code/verified_run.pt) loads explicitly with
`weights_only=True`. It binds source bytes, complete config, film standard,
official archive checksums, actual split/holdout pixels, shuffle schedule,
fixed corruption hashes, exact generation bank and schedule tensors. It also
checks every state key/shape/dtype, finiteness, independent storage, unique state
hash, record hash, validation ledger and EMA arithmetic. An existing invalid cache
is never overwritten or silently retrained; creation uses exclusive mode.

Public helpers are `_new_model`, `source_fingerprint`, `load_run`, `load_mnist`,
`prepare_training_data`, `training_batches`, `train_batch`, `clone_state`,
`evaluate`, `train_or_load`, `q_sample`, `predict_x0`, `predict_x0_from_v`, and `ddim_sample`.
`DiffusionSchedule` exposes `betas`, `alphas` and cumulative `alpha_bar` tensors.

`TinyUNet.forward_features(x_t,t)` requires finite float32 CPU `(N,1,28,28)` and
long CPU `(N,)` timesteps in 0…199. It returns `input`, `time_embedding`,
`encoder`, `down`, `mid_base`, `mid_branch1`, `mid_residual1`, `mid_branch2`,
`mid`, `up`, `merged`, `v_pred`, `noise_pred`. All bottleneck features are `(N,32,14,14)`;
`mid_residual1=mid_base+mid_branch1` and `mid=mid_residual1+mid_branch2`.
`v_pred` is the learned unbounded raw output; `noise_pred` is the fixed
time-dependent mix of x_t and v. `predict_x0_from_v` is the stable production
helper; `predict_x0` retains the epsilon-inversion identity for mathematical
inspection, which can amplify numerical errors at near-zero alpha.

`ddim_sample(model,initial_noise,steps=32)` returns a dictionary of `samples` in
[0,1], internal normalized `trajectory` `(steps+1,N,1,28,28)` and aligned long
`timesteps`. It preserves caller mode, parameters, RNG state and passed noise.
Clean terminal time is -1 with previous alpha_bar exactly 1.

Top-level cache fields include `version`, `config`, `film_standard`,
`source_fingerprint`, `archive_md5`, `schedule`, `generation_noise`, `data_split`,
`probe_clean`, `probe_y`, `probe_t`, `probe_noise`, `probe_noisy`, `monitor_clean`,
`monitor_t`, `monitor_noise`, `checkpoints`, `history`, `test_metrics`,
`test_record_sha256`, `training_seconds` and `runtime`.

Each checkpoint has `step`, `batch_size`, `images_seen`, `batch_loss`,
`training_loss`, `monitor_mse`, `full_val_mse`, `state`, `state_sha256` and
`record_sha256`. Step-0 batch loss/EMA are `None`; `full_val_mse` is `None`
except at multiples of 120. `test_metrics` contains only `mse`.

All generated media, development checks and cache files stay local. This module
and notebook do not render films, synthesize music, commit, push or upload.

Repository owner: DrSeyyed

Repository: Visualize-NN

Folder: episode-08-mnist-diffusion

Notebook: episode-08-mnist-diffusion/training.ipynb
