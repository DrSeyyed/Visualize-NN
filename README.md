# Visualize NN

Visualize NN is a video series about how neural networks learn. Each episode follows a real training run and shows how the model changes as it learns a task.

The series will explore different tasks, datasets, and model architectures. Depending on the experiment, the visualisations may show changes in weights, activations, predictions, or training metrics. Each episode has a companion notebook so you can run the experiment yourself.

## Episodes

All films follow the same [film standard](film_standard.json): **100 training images per batch, 2,400 batches, one fresh post-batch state per frame, 24 fps, and 100 seconds**. Each film therefore represents 240,000 training-image presentations. The training split is reshuffled and reused; validation and test images never enter training.

All episodes record every update and export frames 1 through 2,400 directly, without repeated states, sparse checkpoint sampling, early stopping, held intros or held result cards. Explanations are overlays while the batch counter advances. Step 0 is retained only as an untrained reference, and full test results remain in each notebook.

| Episode | Task | Model | Code |
| --- | --- | --- | --- |
| [01 · A simple neural network](episode-01-mnist-from-scratch/README.md) | Handwritten digit recognition | Fully connected neural network in NumPy | [Training notebook](episode-01-mnist-from-scratch/training.ipynb) |
| [02 · A small CNN on MNIST](episode-02-mnist-cnn/README.md) | Handwritten digit recognition | Two-layer convolutional network in PyTorch | [Training notebook](episode-02-mnist-cnn/training.ipynb) |
| [03 · A tiny ResNet on MNIST](episode-03-mnist-resnet/README.md) | Handwritten digit recognition | Small residual network with an identity shortcut | [Training notebook](episode-03-mnist-resnet/training.ipynb) |
| [04 · A small KAN on MNIST](episode-04-mnist-kan/README.md) | Handwritten digit recognition | Cubic-spline Kolmogorov–Arnold Network | [Training notebook](episode-04-mnist-kan/training.ipynb) |
| [05 · A chaotic-map network on MNIST](episode-05-mnist-chaotic/README.md) | Handwritten digit recognition | Learned encoder/readout with a fixed coupled-logistic-map ring | [Training notebook](episode-05-mnist-chaotic/training.ipynb) |
| [06 · A denoising autoencoder on MNIST](episode-06-mnist-autoencoder/README.md) | Repairing noisy handwritten digits | Dense encoder, 16-value bottleneck and dense decoder | [Training notebook](episode-06-mnist-autoencoder/training.ipynb) |
| [07 · A visual alphabet for MNIST](episode-07-mnist-vqvae/README.md) | Reconstructing digits through discrete codes | Small convolutional VQ-VAE with a 32-entry dictionary | [Training notebook](episode-07-mnist-vqvae/training.ipynb) |
| [08 · A Transformer learns handwritten 4s](episode-08-mnist-diffusion/README.md) | Generating varied handwritten 4s | Masked categorical diffusion Transformer | [Training notebook](episode-08-mnist-diffusion/training_masked.ipynb) |
| [09 · Self-repairing handwritten digits](episode-09-mnist-nca/README.md) | Repairing missing strokes in all ten digit classes | Small conditional neural cellular automaton | [Training notebook](episode-09-mnist-nca/training.ipynb) |

## Sound versions

Each episode has a local `_ambient_unique.mp4` version with a different original, sample-free composition in the same ambient style. Silent masters remain available. The soundtrack helper copies audio/video streams without re-rendering the films. See the [soundtrack profiles, helper and checks](audio/README.md) for track names, generation instructions and the click repair applied after the first audio trial.

## Native 4K films

The [4K production workflow](rendering/README.md) replays the same saved runs directly at 3840 x 2160, with clearer native curves and labels. It preserves all 2,400 batch states, 24 fps, 100 seconds, and each episode's unique audio stream. It does not retrain or upscale finished 1080p movies. Production filenames end in `_4k_ambient_unique.mp4`, and titles end in `4K` without test wording.

Episode 06 adds noisy input, clean target, reconstruction and bottleneck activity.
Its live/best metric is reconstruction MSE (lower is better), not classification
accuracy. Generated movies and training checkpoints remain ignored by Git; source
and the companion notebook are included in this repository.

Episode 07 uses a 7 x 7 grid of indices into a learned 32-entry codebook. Its
stable code colors identify dictionary entries, not digit classes. Reconstruction
MSE and codebook utilization are separate measurements: using more codes does not
by itself mean better reconstructions. This is a small educational VQ-VAE, not a
new research architecture or an image-file compressor.

Episode 08 now uses a four-block masked categorical Transformer trained only on
MNIST fours, with 16 gray levels and 64 parallel reveal steps. Its held-out metric
is posterior cross entropy per masked pixel, not accuracy or a semantic quality
score. Every film frame uses its own real post-batch RAW weights; the exact
recipe matches the approved prototype at all 21 original checkpoint boundaries.
Some generated fours remain imperfect. The earlier Gaussian-diffusion film and
all development evidence are preserved, separately from the new masked film.

## Private YouTube uploads

Episode 09 is included in the private-upload plan. It uses its own
[native exporter](rendering/render_nca_4k.py) and the unique original score
[Where Light Returns](audio/episode09_README.md). The persistent model improves
missing-region MSE by about 53% over harmonic fill on two fixed held-out tasks,
with a separate successful 64-step stability check. These are inpainting metrics,
not classification accuracy; imperfect repairs remain visible.

The [local uploader](youtube/README.md) selects the nine native 4K sound versions and previews them without network access by default. Actual uploads require your Google Desktop OAuth authorization, a confirmed channel ID and an explicit upload command; visibility is restricted to Private. Credentials and upload history stay outside the repository by default. Rendering and setup never upload or delete videos automatically.

Episode 07 is included in the private-upload plan. Generated media, training
checkpoints, credentials and upload history are not committed to this repository.

Episode 08 selects the user-approved masked-diffusion sound film. Its earlier
Gaussian film is retained locally for hash-verified historical provenance.
