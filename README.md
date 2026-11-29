# Visualize NN

Watch a neural network change as it learns. The first episode follows a small NumPy classifier learning to recognise handwritten MNIST digits, one image per optimiser update.

## Episode 1 · MNIST

In the 100-second replay, cyan curves represent positive weights and coral curves represent negative weights. The bend shows weight magnitude, and brightness shows how quickly a weight changes. The episode ends with validation accuracy, training loss, and a confusion matrix for the official MNIST test set.

[Training notebook](mnist/training.ipynb) · [Episode description](mnist/description.txt)

## Run the notebook

Use Python 3.11 or newer.

```sh
python -m pip install "numpy>=1.26,<3" jupyterlab
python -m jupyterlab
```

Open `mnist/training.ipynb` and run all cells. The first run downloads MNIST. If you already have the dataset, point `DATA_DIR` at the folder containing the IDX files. The notebook trains on the CPU and reports accuracy and cross-entropy on the 10,000 official test images.

## Model

The classifier maps 784 pixels through two ReLU layers with 32 and 16 units to 10 digit probabilities. The notebook implements backpropagation and Adam directly in NumPy. It uses 54,000 images for training and 6,000 for validation and early stopping.
