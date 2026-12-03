# Episode 01 · A simple neural network

This 100-second episode follows a small neural network learning to recognise handwritten digits. Adam updates the model after each full batch of 100 images. Exactly 2,400 batches produce exactly 2,400 fresh post-update video frames at 24 fps.

[Training notebook](training.ipynb) · [Episode description](description.txt)

## What the replay shows

- Cyan connections have positive weights and coral connections have negative weights. The bend shows the weight’s magnitude, and brightness indicates how quickly it changes.
- The model predicts a held-out validation digit as training progresses.
- Live and highest-so-far validation-monitor accuracy and training loss update after every batch. The final frame adds official-test accuracy; the full confusion matrix for all 10,000 test images remains in the notebook.

## Run the training code

Use Python 3.11 or newer. Run these commands from the repository root.

```sh
python -m pip install "numpy>=1.26,<3" jupyterlab
python -m jupyterlab
```

Open `episode-01-mnist-from-scratch/training.ipynb` and run all cells. The first run downloads MNIST. If you already have the IDX files, set `DATA_DIR` in the notebook to their location. Training runs on the CPU and reports test accuracy and cross-entropy.

## Model and data

The classifier takes 784 pixel values, passes them through ReLU layers with 32 and 16 units, and produces 10 digit probabilities. The code implements backpropagation and Adam in NumPy. It uses 54,000 images for training and 6,000 for validation. The learning rate remains 0.0002.

The shared [film standard](../film_standard.json) specifies 100 images per batch and exactly 2,400 updates: 240,000 image presentations, about 4.44 shuffled training passes. Every batch is full, including pass boundaries. There is no early stopping. Full validation runs every 120 updates and at the end; the 256-image validation monitor is scored after every batch. Validation and test images never enter training.

The local replay notebook records an untrained reference plus all 2,400 post-batch states. Only states 1 through 2,400 are encoded. There is no checkpoint resampling, state repetition, held intro, held outro or results-card frame. Opening explanations are overlaid on advancing frames and the curve legend remains visible. Set EXPORT_VIDEO to True in the final cell to export.

Verified with the shared batch schedule on the CPU: **92.12% full-validation accuracy** and **92.96% official-test accuracy**. These results replace the earlier one-image-update schedule, so its scores are not directly interchangeable.
