# Episode 03: A tiny ResNet on MNIST

A small residual-network demonstration with one identity shortcut. This is not ResNet-18.

[Training notebook](training.ipynb) | [Episode description](description.txt)

## Architecture

- Input: 1 x 28 x 28.
- Stem: 3 x 3 convolution, 1 -> 8 channels, padding 1, then ReLU and 2 x 2 max pooling.
- Residual branch: 3 x 3 Conv(8, 8) -> ReLU -> 3 x 3 Conv(8, 8).
- Add the unchanged 8 x 14 x 14 block input to the branch output, then ReLU.
- MaxPool(2) -> Flatten(392) -> Linear(392, 10).

There are **5,178 trainable parameters**. The identity shortcut has none. No batch normalisation, dropout, projection shortcut or data augmentation is used. The second block convolution is linear before addition, so its values can be negative.

## Training and film standard

Use Python 3.11+ and run from the repository root:

~~~sh
python -m pip install "numpy>=1.26,<3" "torch>=2.6,<3" jupyterlab
python -m jupyterlab
~~~

Open [training.ipynb](training.ipynb) and run all cells. It reuses the repository-root MNIST IDX cache and downloads missing archives. Adam runs on the CPU with learning rate 0.001.

As in the other episodes, the shared [film standard](../film_standard.json) specifies **100 images per batch, 2,400 batches, one fresh post-batch frame per batch, 24 fps and 100 seconds**. This is 240,000 image presentations, about 4.44 shuffled passes through the 54,000-image training split. All batches are full. There is no early stopping or checkpoint resampling.

Reserve 6,000 of the official 60,000 training images for validation. Monitor the same 256 held-out images after every batch; full validation runs every 120 batches and at the end. Use the official 10,000 test images only after training. No validation/test image enters training.

Verified on the CPU with the shared schedule: **97.70% full-validation accuracy**, **98.08% official-test accuracy** (9,808/10,000) and **0.0590 test cross-entropy**. This is one measured run, not a guaranteed score on other environments.

## Local replay

The code/ and video/ folders stay local and are Git-ignored:

1. Run code/libs.ipynb only if dependencies need installing.
2. Open code/visualize_resnet.ipynb and run its preview cells.
3. Inspect the full spatial slice, a selected neuron, or the identity shortcut. Pool row/col move the receptive field.
4. Set EXPORT_VIDEO to True to render video/mnist_resnet_connections_100s.mp4.

The default view draws actual spatial neuron-to-neuron connections. Cyan curves up for positive weights; coral curves down for negative weights; bend shows magnitude and brighter curves show faster changes since the previous batch. Amber bypass curves are fixed identity links, not learned weights. Grey links are unweighted pooling and branch-to-add routing. Each addition combines the matching channel and spatial position, then applies ReLU.

This is a labelled spatial slice, not the entire network. It follows one location in the final 7 x 7 pooled maps and shows eight of the classifier's 392 inputs. Predictions use the full network. Zero-padding constants are not drawn as input pixels. Repeated convolution links reuse the same filter coefficients.

Violet nodes show non-negative activation strength. The linear second-convolution nodes use cyan/coral for positive/negative activation sign. Scales stay fixed over the run for each layer.

The replay retains live and highest-so-far accuracy on the 256-image validation monitor, separate full-validation dots, loss and a persistent legend. Explanations overlay advancing batch frames. No extra intro/outro frames or duplicated states are inserted. The final frame adds official-test accuracy; full results and the confusion matrix remain in the notebook.

This is a residual-learning illustration, not an architecture-only benchmark: model size and parameterisation differ from earlier episodes.
