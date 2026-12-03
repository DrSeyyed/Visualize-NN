# Episode 04: A small spline KAN on MNIST

A compact Kolmogorov-Arnold Network with learned univariate edge functions. This is an educational PyTorch implementation, not the full pykan library.

[Training notebook](training.ipynb) | [Episode description](description.txt)

## Model

Fixed 2 x 2 average pooling reduces each 28 x 28 digit to 14 x 14. Rescale to [-1, 1], then use **KAN(196, 16) -> KAN(16, 10)**.

Each connection learns phi(x) = psi(tanh(x)), where psi(u) = a * SiLU(u) + sum_k c_k * B_k(u). Eight cubic B-spline basis functions come from a fixed, padded uniform grid with five intervals over [-1, 1]. The fixed tanh preconditioner bounds every spline argument. Target nodes sum incoming functions and add a learned bias; there are no hidden-node ReLUs or learned convolutions.

There are **29,690 trainable parameters** over 3,296 nonlinear connections. The spline scale is absorbed into its coefficients. Pooling, knots and tanh have no learned parameters. Grid adaptation, pruning and symbolic fitting are intentionally omitted.

The design follows the edge-function idea in the [KAN paper](https://arxiv.org/abs/2404.19756) and [authors' introduction](https://kindxiaoming.github.io/pykan/intro.html). The bounded input composition and fixed pooling are explicit simplifications, not claims of an exact pykan reproduction or a controlled architecture-only benchmark.

## Run

Use Python 3.11+:

~~~sh
python -m pip install "numpy>=1.26,<3" "torch>=2.6,<3" jupyterlab
python -m jupyterlab
~~~

Open [training.ipynb](training.ipynb) and run all cells. The repository-root MNIST IDX cache is reused; missing archives are downloaded with checksum verification. Adam runs on the CPU at learning rate 0.001.

Use the shared [film standard](../film_standard.json): **100 images per batch, 2,400 batches, one post-batch state per frame, 24 fps and 100 seconds**. This represents 240,000 image presentations from repeated shuffled passes through 54,000 training images. Batches are always full, and there is no early stopping.

Reserve 6,000 official training images for validation. Measure the same 256-image validation monitor after every batch and full validation every 120 batches. The 10,000 official test images are evaluated only after training. Validation/test images never enter training.

Verified local run (2026-11-30, seed 42): **92.78% full-validation accuracy**, **93.78% official-test accuracy** (9,378 / 10,000), and **0.2074 test cross-entropy** after the fixed 2,400 updates. These are measured results for this small fixed-grid model, not a claim that it outperforms the earlier architectures.

## Local replay

The code/ and video/ folders stay local and are Git-ignored:

1. Run code/libs.ipynb only if dependencies need installing; it uses the same environment as Episodes 02 and 03.
2. Open code/visualize_kan.ipynb and run the preview cells.
3. Inspect all connections, a hidden sum node or an output digit. Select a pooled pixel, hidden node and output digit to inspect individual learned functions.
4. Set EXPORT_VIDEO to True to write video/mnist_kan_connections_100s.mp4.

A KAN connection is not one scalar weight. Its output can be positive for one input and negative for another. Cyan/coral connection curves therefore mean positive/negative **evaluated edge contribution**, and bend shows its absolute magnitude. Brightness measures mean absolute change of the learned function on a fixed u grid between batches, independently of the displayed digit.

The inset plots show the learned psi(u) itself, with u = tanh(x) on the horizontal axis and a marker for the current input. Vertical scales are fixed per selected edge over the whole run. Node brightness represents sum magnitude and node outlines indicate sign. Individual functions are a parameterisation of the fitted model, not a guarantee of causal feature importance.

The video shows all 3,296 nonlinear connections, plus an explicitly unweighted preprocessing step. It retains live/highest validation-monitor accuracy, separate full-validation dots, loss, a persistent legend and the frame/batch counter. Guides overlay advancing frames; there are no held intro/outro frames. The final frame adds official-test accuracy, and the notebook contains full results and the confusion matrix.

The silent master and separate ambient sound versions stay local in video/. Use the [shared soundtrack helper](../audio/README.md) for the latest `_ambient_unique.mp4` version. Step 0 is an unencoded reference; all 2,400 post-update states are encoded exactly once.
