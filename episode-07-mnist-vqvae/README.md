# Episode 07: MNIST VQ-VAE

**Watch a Neural Network Learn a Visual Alphabet | MNIST VQ-VAE | 4K**

A small vector-quantized variational autoencoder learns to reconstruct clean
MNIST digits through a 7 × 7 grid of discrete indices. Each position selects
one of 32 shared learned eight-dimensional vectors. This is an educational
implementation of the established [VQ-VAE method, equation 3](https://arxiv.org/html/1711.00937v2),
not novel research or the original paper's full experimental architecture.

The executable implementation is [vqvae.py](./vqvae.py). The nine-cell
[training notebook](./training.ipynb) explains the model, reuses the measured run,
prints its history and displays inline held-out input/code-grid/reconstruction
previews. It is saved with empty outputs; running it creates no preview files.

## Model and objective

| Stage | Operation | Output per image |
| --- | --- | --- |
| Input | Clean float32 pixels in [0, 1] | 1 × 28 × 28 |
| Encoder 1 | Conv2d(1,16,4,2,1), ReLU | 16 × 14 × 14 |
| Encoder 2 | Conv2d(16,32,4,2,1), ReLU | 32 × 7 × 7 |
| Projection | Conv2d(32,8,1) | 8 × 7 × 7 |
| Quantization | Nearest row of Embedding(32,8) | 49 indices and 8 × 7 × 7 vectors |
| Decoder 1 | ConvTranspose2d(8,16,4,2,1), ReLU | 16 × 14 × 14 |
| Reconstruction | ConvTranspose2d(16,1,4,2,1), sigmoid | 1 × 28 × 28 |

There are **11,337 trainable parameters**, including 256 codebook components.
The codebook starts uniformly in [-1/32, 1/32]. All computation uses float32
on CPU. The model accepts either `(N, 784)` or `(N, 1, 28, 28)` inputs and
always returns `(N, 1, 28, 28)` reconstructions.

For encoder values `z_e` and selected embedding values `z_q`, the decoder receives
`z_e + (z_q - z_e).detach()`. Its forward value represents the selected vector,
while reconstruction gradients pass to the encoder through the identity
straight-through estimator. There is no derivative through `argmin`.

The total objective is:

```text
pixel MSE(reconstruction, clean input)
+ MSE(z_q, z_e.detach())
+ 0.25 * MSE(z_e, z_q.detach())
```

Each MSE averages over every element of its tensors. Reconstruction trains the
encoder and decoder. Codebook loss trains selected embedding rows, and commitment
loss trains the encoder. The exposed `quantized` feature is the actual nearest
lookup, rather than the STE tensor. Adam uses learning rate 0.001.

Training is **clean → clean**, with no denoising or augmentation. Labels select
inspection probes only. There are no resets, dead-code replacement, moving-average
codebook updates, prior, unconditional generation, early stopping, or retries to
select a prettier run.

## Measured result

The single seed-42 run completed all **2,400 full batches of 100**. Training and
measurement took **67.517 seconds** on the existing PyTorch 2.15.0 CPU environment
with four CPU threads. This timing includes data preparation, validation,
monitoring, checkpoint cloning and final test evaluation; it excludes final cache
validation and serialization.

| Measurement | Final value |
| --- | ---: |
| Full validation pixel MSE, 6,000 images | 0.00610254952048 |
| Monitor pixel MSE, 256 images | 0.00609850396915 |
| Monitor perplexity | 11.2725557644 |
| Monitor codes used | 32 / 32 |
| Official test pixel MSE, 10,000 images | 0.00593290632598 |
| Official test PSNR, unit pixel peak | 22.2673250864 dB |
| Official test perplexity | 11.2826928877 |
| Official test codes used | 32 / 32 |
| Final training total-objective EMA | 0.01939963511495 |

All 32 codes receive test selections, but usage is concentrated. Code 3 is chosen
183,929 times and code 25 is chosen 99,722 times out of 490,000 selections:
**57.89% combined**. Code 10 receives only 653 selections. Counts and perplexity
are reported as measured, without replacing or resetting infrequent codes.

MSE measures pixel reconstruction, **not classification accuracy**. PSNR is
`-10 log10(aggregate MSE)` for peak 1, not average per-image PSNR. Thin strokes can
blur and ambiguous shapes can change even when pixel error improves. Usage and
perplexity are not quality scores. These are results from one predetermined run,
not guarantees or a comparison with other architectures.

## Data and replay schedule

All four original MNIST gzip archives are verified against their published MD5
checksums and IDX headers. Pixels are scaled to [0, 1]. A seed-42 permutation
splits the original 60,000 training images into 54,000 training and 6,000
validation images. The official 10,000-image test set is first evaluated only
after the final predetermined update.

An independent seed-42 shuffle stream supplies complete shuffled passes, truncated
after 240,000 training-image presentations (about 4.44 passes). The first 256
validation images form the fixed monitor. Twenty other validation images, two
per digit, are inspection probes disjoint from that monitor. Neither holdout
enters the optimizer.

The cache records the untrained step 0 and every post-update state, for **2,401
independent, distinct states**. Every update measures monitor MSE and usage across
all 49 × 256 selections. Full validation runs every 120 updates including 0 and
2,400, producing 21 history records. `training_loss` is a 0.95-decay EMA of the
**pre-update total objective**; `batch_loss` is that batch's total objective.
Monitor/validation MSE measures post-update reconstruction only.

The [shared film standard](../film_standard.json) maps steps 1–2,400 to 2,400 fresh
frames at 24 fps for 100 seconds. Step 0 is an unencoded reference. Native
3840 × 2160 rendering and the episode's original soundtrack, **Prismatic Letters**,
are handled separately. The score was composed for this episode; its production
details are documented in the [audio notes](../audio/README.md). This module and
notebook do not render, mux, synthesize audio or publish anything.

## Interpret the visual alphabet

The film shows **11,008 curves**, one for each unique shared convolution or
transposed-convolution kernel coefficient. A curve does not stand for every
spatial application of that coefficient. Cyan/coral mark positive/negative
weights; bend encodes magnitude, and brightness combines magnitude with change
since the previous batch. Channel nodes show spatial means of the displayed
probe's activations. The **256 codebook components** appear separately as a
32 × 8 signed-value heatmap, and **73 biases** have their own cells.

**Live MSE** measures the fixed 256-image monitor; **Best MSE** is its running
minimum, not a validation-selected replacement for the final model. Gold markers
show full-validation MSE every 120 batches. The total-objective EMA includes
codebook and commitment losses, so it differs from reconstruction MSE. Each
held-out probe stays visible for 24 frames while 24 fresh batch states advance.

Indices identify codebook rows, not digit classes. Their numeric ordering and
display colors have no semantic distance. Shared codes are not guaranteed to
represent recognizable human strokes. Embeddings are learned latent vectors,
not literal image patches; convolutional receptive fields overlap.

The notebook preview uses fixed code-ID colors matching the replay adapter, with
the IDs printed in each grid cell. Its ten columns use the first of the two
preselected validation probes per digit, never examples chosen by reconstruction
quality. Display labels are inspection labels, not model predictions.

A fixed-width 49-index representation has a raw budget of **245 bits per image**
(`49 × log2(32)`). This excludes the learned dictionary, encoder/decoder,
container overhead and any real bitstream coding. It is **not an actual compression
ratio**, a measured compressed file size, or a claim of lossless reconstruction.

## Run and verify locally

From the repository root, use the existing environment; no packages need installing:

```powershell
& '.\.venv\Scripts\python.exe' '.\episode-07-mnist-vqvae\vqvae.py' --train
& '.\.venv\Scripts\python.exe' -m unittest discover -s episode-07-mnist-vqvae -v
```

The ignored [local cache](./code/verified_run.pt) is 119,843,015 bytes. Cache
loading explicitly uses `weights_only=True`. It rejects changed source,
configuration, film schedule, actual holdout pixels, split IDs, batch schedule,
state keys/shapes/dtypes, nonfinite states, shared state storage, repeated states,
state/record checksum mismatches, inconsistent objectives/EMAs, or invalid code
counts/perplexity/PSNR. An existing stale or corrupt cache is never overwritten
or silently retrained. Save uses exclusive creation.

The source fingerprint was recorded before training and stayed unchanged:

```text
bdcb81a0f3e8fea9b7a82ea7fd85e33b94173c23c095cc817c76a0abcc600630
```

The complete cache SHA-256 is:

```text
aadad6912426c7de2e838005d29c506112f2dc70e87e1942856713849504ec89
```

All **27 tests passed** in 18.908 seconds after training. The
[tests](./test_vqvae.py) prove nearest lookup and tie behavior, absent argmin
gradients, STE identity gradients, all three loss routes, clean targets,
independent random streams, disjoint holdouts, the exact batch schedule,
independent checkpoint tensors and corruption refusal. They independently
recompute every full-validation MSE, sampled monitor MSE/usage, and the complete
official-test metrics. The initial four notebook code cells also executed in the
real VS Code kernel using this cache; the final preview cell is verified separately.

## Native 4K film

The [shared replay exporter](../rendering/README.md) uses the verified saved run,
not a second training session. Generate or verify only this episode's original
**Prismatic Letters** audio master, preview the layout, then export:

```powershell
& '.\.venv\Scripts\python.exe' -c "from audio.ambient_soundtrack import create_master_audio, default_master_path; create_master_audio(default_master_path(7), episode=7)"
& '.\.venv\Scripts\python.exe' -m rendering.render_4k --episodes 7 --preview
& '.\.venv\Scripts\python.exe' -m rendering.render_4k --episodes 7 --silent-master
```

The production outputs are the [4K film with music](./video/mnist_vqvae_connections_100s_4k_ambient_unique.mp4)
and the [silent 4K master](./video/mnist_vqvae_connections_100s_4k.mp4). Both are
generated local files, excluded from Git. Export refuses to overwrite existing
movies; do not rerun it just to open a finished film. The silent master copies
the exact compressed video packets from the sound version without re-encoding.

Each frame advances one recorded batch, even during the introductory explanation.
The same inspection digit remains visible for 24 different model states. All
11,008 shared kernel coefficients have signed curves; 256 codebook components and
73 biases are shown separately. Node fills indicate actual channel means, not
digit probabilities. Code usage bars use a fixed scale and distinguish rare
selections (`<1%`) from true zero. The code-grid palette stays tied to dictionary
indices throughout the movie.

Export checks 2,400 frames, 24 fps, 100 seconds and native 3840 x 2160 output,
limited-range BT.709 color, the unchanged training-cache hash, and an identical
copy of the original AAC soundtrack. A local
[verification report](./code/4k_production_verification.json) records the result.
The soundtrack has 100.000 seconds of presentation time; its final AAC decoder
padding is not an extra movie frame.

Generated media and checkpoints remain local and excluded from Git. Rendering,
audio generation and notebook execution do not commit, push or upload anything;
the separate [private uploader](../youtube/README.md) requires an explicit command.

## Cache and feature contracts

Public helpers include `_new_model()`, `source_fingerprint(root)`,
`load_run(cache)`, `load_mnist(root, split)`, `prepare_training_data(root)`,
`training_batches()`, `train_batch(model, optimizer, clean)`, `clone_state(model)`,
`evaluate(model, clean)` and `train_or_load(root)`.

`VQVAE.forward_features()` returns `input`, `encoder1`, `encoder2`, `encoded`,
`quantized`, `indices`, `decoder1`, and `reconstruction`. `indices` is long
`(N, 7, 7)`; all other features are float32. `quantize(encoded)` returns
`(quantized, indices)`. `loss_terms(features)` returns `reconstruction_mse`,
`codebook_loss`, `commitment_loss`, and `total`.

State names are `conv1.weight/bias`, `conv2.weight/bias`, `project.weight/bias`,
`codebook.weight`, `deconv1.weight/bias`, and `deconv2.weight/bias`. Transposed
convolution weights use PyTorch's input-channel/output-channel orientation.

Top-level cache fields are `version`, `config`, `film_standard`,
`source_fingerprint`, `data_split`, `probe_clean`, `probe_y`, `monitor_clean`,
`checkpoints`, `history`, `test_metrics`, `training_seconds`, and `runtime`.
Probe and monitor pixels have shapes `(20,1,28,28)` and `(256,1,28,28)`.

Each checkpoint contains `step`, `batch_size`, `images_seen`, `training_loss`,
`batch_loss`, `batch_reconstruction_mse`, `batch_codebook_loss`,
`batch_commitment_loss`, `monitor_mse`, `monitor_perplexity`,
`monitor_codes_used`, `monitor_code_counts`, `full_val_mse`, `state`,
`state_sha256`, and `record_sha256`. Step-0 batch losses/EMA are `None`.
`full_val_mse` is `None` except at multiples of 120.

`history` contains 21 records of `step`, `validation_mse`, and `training_loss`.
`test_metrics` contains `mse`, `psnr_db`, `perplexity`, `codes_used`, and
`code_counts`. Code counts are CPU long tensors with shape `(32,)`;
codes-used fields are integers. Perplexity is `exp(-sum(p * log(p)))` over
all selections in the relevant dataset, not a mean of minibatch perplexities.

Repository owner: DrSeyyed

Repository: Visualize-NN

Folder: episode-07-mnist-vqvae

Notebook: episode-07-mnist-vqvae/training.ipynb
