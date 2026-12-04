# Episode 06: A denoising autoencoder on MNIST

This episode learns to repair corrupted pixels, rather than predict a digit class.
The movie compares noisy input, clean target and model reconstruction while the
actual encoder/decoder weights evolve after every batch.

[Training notebook](training.ipynb) | [Implementation](autoencoder.py) | [Description](description.txt)

## Model and objective

The encoder is 784 -> 32 -> 16; the decoder is 16 -> 32 -> 784. Hidden layers
use ReLU, and the output uses sigmoid. There are 52,064 trainable parameters:
51,200 weights and 864 biases. The bottleneck is a learned representation, not
a set of digit probabilities.

Fresh Gaussian noise with standard deviation 0.35 is added to training inputs,
then clipped to [0, 1]. Clipping changes the noise distribution near black and
white pixels. The target remains the clean image. End-to-end backpropagation
minimizes pixel mean squared error (MSE) using Adam at learning rate 0.001.
Digit labels do not enter the training objective.

This small example uses the [denoising criterion](https://www.jmlr.org/papers/v11/vincent10a.html),
not the original paper's greedy layer-wise stacked pretraining procedure. It
can blur or change ambiguous strokes; it is not guaranteed to recover the
original identity of every noisy digit.

## Recorded result

The verified seed-42 run completed all 2,400 updates. Final full-validation MSE
was **0.03533832**. On the 10,000 held-out official test images, reconstructed
MSE was **0.03465973**, versus **0.06240239** for the noisy inputs: a **44.46%
reduction in squared pixel error**. PSNR computed from aggregate test MSE with
unit data range was **14.60175 dB**. These are measured results from one fixed
run, not promised scores or digit-classification accuracy.

The small dense model can blur shapes or alter strokes even while reducing
pixel error. The clean target stays visible so these limitations are apparent.

## Data and film timing

The seeded split uses 54,000 training and 6,000 validation images. There are
exactly 2,400 full batches of 100, or 240,000 training-image presentations from
repeated shuffled passes. Official-test images are held out until final
evaluation. There is no early stopping or validation-selected final state.

Validation and test use separately seeded, fixed noise. The 256-image monitor
is checked after every update; all 6,000 validation examples are checked every
120 updates. Twenty held-out inspection examples rotate in the film. Each stays
visible for one second while 24 different batch states advance, making the
reconstruction easier to inspect. Training still uses the whole 100-image batch,
not the displayed example.

The shared [film standard](../film_standard.json) remains 24 fps and 100 seconds,
one new post-batch checkpoint per frame. Step 0 is an unencoded reference.
Native 3840 x 2160 curves/text are rendered directly, not upscaled from a movie.

## Run locally

Use the repository's existing Python environment. Train or reuse a verified run:

~~~powershell
& '.\.venv\Scripts\python.exe' '.\episode-06-mnist-autoencoder\autoencoder.py' --train
~~~

The root MNIST archive cache is reused. Model checkpoints and other generated
training data stay in the ignored code folder. A mismatched saved run is rejected
rather than silently overwritten or retrained. The public notebook explains the
model, corruption, objective, evaluation and replay.

Preview first, middle and final 4K frames:

~~~powershell
& '.\.venv\Scripts\python.exe' -m rendering.render_4k --episodes 6 --preview
~~~

After generating the Episode 06 audio master, export the sound film and a silent
master with the exact same compressed video stream:

~~~powershell
& '.\.venv\Scripts\python.exe' -m rendering.render_4k --episodes 6 --silent-master
~~~

Movies stay in the ignored video folder. Export refuses to overwrite existing
movies. The new original ambient score is **Clearing Skies**; synthesis details
and provenance checks live in the [audio helper](../audio/README.md).

## Reading the visualization

All 51,200 learned weights are drawn. Cyan/coral indicate positive/negative
weights; bend means magnitude. Brightness combines a magnitude-based visibility
level with an extra boost for change since the last batch.
The clean target is a reference, never a second network input. Bottleneck/node
activities are responses to the current noisy probe. Calibration scales are fixed.

**Live MSE** uses the fixed 256-image validation monitor; **Best MSE** is its
running minimum. Lower is better. Gold markers denote separate full-validation
checks. Training loss, reconstruction MSE and noisy-input baseline are distinct
measurements, not accuracy percentages. The last frame adds held-out official-test
metrics. Introductory explanations do not pause training states.

## Verification

Tests check the model dimensions, held-out/noise rules, independent saved states,
batch metadata, native raster paths, frame/probe mapping and image panels. Export
verifies 2,400 frames, 100 seconds, 24 fps, 3840 x 2160, BT.709, unchanged cache
hashes and an identical copy of the Episode 06 AAC master. The silent copy's
compressed video packets are compared with the sound movie.

Nothing in this workflow uploads, publishes, deletes, commits or pushes anything.
