# Episode 02: A small CNN on MNIST

A simple convolutional network learns to recognise handwritten digits. Unlike Episode 01's dense NumPy model, this episode uses PyTorch and shared 3 x 3 filters.

[Training notebook](training.ipynb) | [Episode description](description.txt)

## Model

| Stage | Output shape (without batch) |
| --- | --- |
| Input | 1 x 28 x 28 |
| Conv 3 x 3, padding 1 + ReLU | 8 x 28 x 28 |
| MaxPool 2 x 2 | 8 x 14 x 14 |
| Conv 3 x 3, padding 1 + ReLU | 16 x 14 x 14 |
| MaxPool 2 x 2 | 16 x 7 x 7 |
| Flatten + linear classifier | 10 logits |

**9,098 parameters.** No dropout, batch normalisation or data augmentation: the focus is convolution, spatial feature maps, and pooling.

## Run the training notebook

Use Python 3.11+ and run from the repository root:

~~~sh
python -m pip install "numpy>=1.26,<3" "torch>=2.6,<3" jupyterlab
python -m jupyterlab
~~~

Open [training.ipynb](training.ipynb) and run all cells. The notebook also works with its working directory set to the episode or local code folder. It reuses the repository-root MNIST cache and downloads missing IDX archives. Set DATA_DIR to use another cache.

Training runs on the CPU with Adam, a batch size of 100, learning rate 0.001 and exactly 2,400 updates. The shared [film standard](../film_standard.json) specifies 24 fps and 100 seconds, so every encoded frame corresponds to one new post-batch state. A seeded split reserves 6,000 of the official 60,000 training images for validation. The remaining 54,000 are reshuffled and reused for 240,000 presentations (about 4.44 passes); validation and test images never enter training. Evaluate the final model on all 10,000 official test images only after training.

The notebook prints full-validation scores every 120 updates and at the end, final test accuracy, cross-entropy and a confusion matrix. Every batch is full, every update is saved, and there is no early stopping. Scores are measured by the run, not hard-coded.

Verified locally on 2026-11-29 with Python 3.12.14 and PyTorch 2.15.0 on the CPU: **97.67% full-validation accuracy**, **98.21% test accuracy** and **0.0582 test cross-entropy** after exactly 2,400 batches of 100 images. This is one measured run, not a guaranteed result on other versions or platforms.

## Local visualisation and video

As in Episode 01, the code/ and video/ folders stay local and are ignored by Git. On this workstation:

1. Open code/libs.ipynb to install or verify the rendering dependencies.
2. Open code/visualize_cnn.ipynb and run the training and preview cells.
3. The default **Connections** view uses Episode 1-style neuron-to-neuron curves. Move Pool row/col to inspect a spatial receptive field. Wiring can highlight all connections in the slice, a selected convolution neuron, or a digit output. Filter selects the convolution channel.
4. **Weight maps**, **Change from start** and **Activations** retain the earlier views. The numeric inspector selects any layer, output filter/digit and input channel, and displays exact kernel values and the output bias at the current checkpoint.
5. Set EXPORT_VIDEO to True to write the silent master video/mnist_cnn_connections_100s.mp4 at 1920 x 1080 and 24 fps. Separate sound versions are created with the [shared soundtrack helper](../audio/README.md); the latest uses the suffix `_ambient_unique.mp4`. Generated preview PNGs stay outside the repository. EXPORT_VIEW can still select weights, changes or activations for an on-demand export.

## How CNN connections differ from Episode 01

A Conv 1 neuron reads a local 3 x 3 input patch (up to nine connections); a Conv 2 neuron reads 3 x 3 positions in each of eight pooled input channels (up to 72 connections). A convolution reuses the same filter coefficients at different image positions. Repeated drawn links are uses of shared parameters, not new independent weights. Padding constants are omitted at image boundaries.

The default diagram follows one location of the final 7 x 7 pooled feature maps backwards through its real receptive field. For the central location it contains 9,376 learned-weight uses of 1,384 unique weights, plus unweighted pooling links. It shows 16 of the classifier's 784 inputs and their connections to all ten digits. This is a labelled spatial slice, not the entire network; output probabilities always use the full network. Grey pooling links are not trainable weights; each winning route is brighter grey.

As in Episode 01, cyan curves bend up for positive weights, coral curves bend down for negative weights, and larger magnitudes bend farther. Brighter curves indicate faster changes between saved states, normalised by the number of optimiser updates between them. All scales remain fixed for each layer over the run. Bright violet nodes indicate stronger activations. A neuron focus exposes its local incoming weights while dimming context.

The optional weight-map view shows the eight learned first-layer kernels, the entire 16-by-8 bank of second-layer 3 x 3 kernel slices, and the classifier's sixteen 7 x 7 weight maps for a selected digit (784 incoming weights). Rows of the second-layer bank are output filters; columns are input channels. Cyan means a positive weight, coral means a negative weight, and brightness shows magnitude. The inspector also exposes the 34 output biases; each bias is shared across its output's input channels, not repeated per kernel slice.

**Change from start** subtracts the untrained weights from the current checkpoint: cyan now means increased and coral means decreased. Absolute-weight and weight-change views each have their own fixed per-layer scales over the full run. **Activations** retains the original eight first-layer feature maps and sixteen second-layer feature maps, using violet brightness for non-negative post-ReLU responses. Weight maps and activations are explicitly distinguished.

All views retain the ten output probabilities and training loss. As in Episode 01, the accuracy chart and large readout show the **highest accuracy so far** on the fixed 256-image validation monitor. The separate **Live** readout shows the current checkpoint's monitor accuracy and can decrease while the high-water mark stays fixed. Amber dots are full-validation measurements on 6,000 images; the final official-test score is a third, separately labelled metric. Weight and change maps do not depend on the selected input image; only probabilities and activations do. With the Class selector on Actual input digit, the chosen classifier output follows the example's label. Set it to a fixed digit to keep that output's weights on screen while changing inputs.

The 100-second export maps frames 1 through 2,400 directly to training batches 1 through 2,400. An extra untrained checkpoint 0 is a reference only and is never encoded. There is no resampling, interpolation, repeated state, held intro, held outro or results-card frame. Exports reject incomplete or sparse checkpoints. The opening explanation overlays the first 72 advancing frames, and the curve/brightness legend remains visible throughout. The last frame adds official-test accuracy; the full test-results card and confusion matrix remain in the notebook.

Both episodes now share the same batch size, update count, image-presentation budget and video timing. They remain architecture demonstrations rather than a controlled architecture-only benchmark: their frameworks, parameterisations and learning rates differ.
