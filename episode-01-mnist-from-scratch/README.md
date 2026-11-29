# Episode 01 · MNIST from scratch

This 100-second episode follows a small neural network learning to recognise handwritten digits. The replay is built from real training checkpoints. Adam updates the model after each training image.

[Training notebook](training.ipynb) · [Episode description](description.txt)

## What the replay shows

- Cyan connections have positive weights and coral connections have negative weights. The bend shows the weight’s magnitude, and brightness indicates how quickly it changes.
- The model predicts a held-out validation digit as training progresses.
- The final screen shows validation accuracy, training loss, and a confusion matrix for the 10,000 official MNIST test images.

## Run the training code

Use Python 3.11 or newer. Run these commands from the repository root.

```sh
python -m pip install "numpy>=1.26,<3" jupyterlab
python -m jupyterlab
```

Open `episode-01-mnist-from-scratch/training.ipynb` and run all cells. The first run downloads MNIST. If you already have the IDX files, set `DATA_DIR` in the notebook to their location. Training runs on the CPU and reports test accuracy and cross-entropy.

## Model and data

The classifier takes 784 pixel values, passes them through ReLU layers with 32 and 16 units, and produces 10 digit probabilities. The code implements backpropagation and Adam in NumPy. It uses 54,000 images for training and 6,000 for validation and early stopping.
