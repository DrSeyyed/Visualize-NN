# Episode 05: A small chaotic-map network on MNIST

A learned image encoder, a deterministic coupled-logistic-map ring, and a learned digit classifier. This is an educational hybrid, not a reproduction of an existing named chaotic-network architecture.

[Training notebook](training.ipynb) | [Episode description](description.txt)

## Model

Fixed 2 x 2 average pooling converts 28 x 28 pixels to 196 values, rescaled to [-1, 1]. A learned 196 -> 32 encoder initializes h(0) = 0.1 + 0.8 sigmoid(W_in p + b_in). The state then advances through **three coupled-map steps**, followed by a learned 32 -> 10 readout of 2h(3)-1. No input-to-output bypass is used.

The same ring map is reused at each internal step:

~~~text
f(h) = 3.9 h (1-h)
h_i(n+1) = .95 f(h_i(n)) + .025 f(h_(i-1)(n)) + .025 f(h_(i+1)(n))
~~~

Node indices wrap around the 32-node ring. Map coefficients, pooling, ring topology and the three-step horizon are fixed. The encoder and readout learn through the map with autograd, Adam at learning rate 0.001, and gradient-norm clipping at 5. There are **6,634 trainable parameters**: 6,592 weights and 42 biases. Every image resets its own recurrent state; samples never share state. No noise is injected.

For h in [0, 1], each local map stays in [0, .975]. The nonnegative ring coefficients sum to one, keeping subsequent states bounded. Boundedness is not, by itself, evidence of chaos.

## What makes it chaotic?

The notebook continues the actual coupled map from 20 held-out validation-probe initial states, using float64, 256 burn-in steps and 2,048 measurement steps. A renormalized tangent-vector calculation includes coupling; it does not substitute the single-neuron derivative for the network Jacobian. The same starts and coupling are tested with a stable r = 2.9 control.

The verified run on 2026-12-01 gave a mean largest-Lyapunov estimate of **+0.4530 nats per internal step** (minimum +0.4494), versus **-0.1058** for the stable control. All 20 chaotic estimates were positive and all stable-control estimates negative. Autograd gradient checks and an independent tangent/Jacobian-vector comparison also passed.

These are finite-time numerical estimates, not a proof for every initial condition or in exact arithmetic. Finite-precision trajectories eventually become periodic. Two nearby-state plots illustrate sensitivity without injected randomness. A positive long-run exponent does not mean that the classifier's three-step output must be unstable, or that more map iterations improve classification.

The ideas have precedents in [coupled logistic-map rings](https://www.sciencedirect.com/science/article/pii/S0167278908002765), [logistic-map neurons](https://www.sciencedirect.com/science/article/abs/pii/S0960077923002485), and [logistic-map-based MNIST classification](https://www.mdpi.com/2079-9292/9/9/1432). This implementation is not LogNNet or ChaosNet, and does not claim that chaos outperforms other architectures.

## Run

Use Python 3.11+:

~~~sh
python -m pip install "numpy>=1.26,<3" "torch>=2.6,<3" jupyterlab
python -m jupyterlab
~~~

Open [training.ipynb](training.ipynb) and run all cells. The root MNIST cache is reused; missing IDX archives are downloaded with checksum verification. The default device is CPU.

The shared [film standard](../film_standard.json) is **100 images per batch, 2,400 updates, one post-batch state per frame, 24 fps, 100 seconds**. This is 240,000 image presentations from repeated shuffled passes over 54,000 training images. Batches remain full across pass boundaries. There is no early stop or validation-based checkpoint selection.

The other 6,000 official training images are reserved for validation. The same 256-image validation monitor is checked after every batch, with full validation every 120 updates. Twenty disjoint validation probes drive the visualization and numerical diagnostics. Official-test images are evaluated only after training and are never used to set model parameters.

Verified fixed-schedule result (seed 42): **92.63% full-validation accuracy**, **93.53% official-test accuracy** (9,353 / 10,000), and **0.2416 test cross-entropy**. This is a measured result, not a promised performance level.

## Local replay and movie

The code/ and video/ folders are Git-ignored and stay local:

1. Run code/libs.ipynb only if rendering dependencies are missing.
2. Open code/visualize_chaotic.ipynb and run the preview cells. A matching saved run avoids retraining.
3. Inspect all learned connections, a hidden unit, an output digit, or a selected input/output edge. The inspector shows saved scalar weights, contributions and target-node biases.
4. Set EXPORT_VIDEO to True to write video/mnist_chaotic_connections_100s.mp4.

The film shows all 6,272 encoder and 320 readout weights. Cyan/coral connection curves encode positive/negative **weights**; bend shows absolute weight, and brightness shows absolute weight change since the previous batch. Scales are fixed over the run. The grey ring groups the fixed recurrent operation; its coefficients do not brighten as if they were trained. Node brightness shows state in [0, 1].

Two right-hand plots show nearby float64 trajectories for the displayed digit, and their RMS separation across all nodes. The first state is copied from the classifier's float32 encoder, then one twin's H01 is perturbed by +1e-9. **Only n = 1, 2, 3 are prediction steps**; later continuation is diagnostic only. Float64 diagnostic trajectories are not substituted for the classifier's float32 predictions. The displayed Lyapunov value summarizes the final model's probe starts and is not a per-batch estimate.

Live/highest accuracy uses the fixed 256-image monitor; gold dots mark full validation on 6,000 images. Training loss, curve/brightness explanations and the batch counter stay visible. Guides overlay advancing states, with no held intro/outro. Step 0 is unencoded; all 2,400 post-update states appear exactly once. The final frame adds official-test accuracy; notebooks retain the confusion matrix and full results.

The silent master and separate ambient sound versions stay local in video/. Use the [shared soundtrack helper](../audio/README.md) for the latest `_ambient_unique.mp4` version. Preview PNGs and verification frames are written outside the repository.
