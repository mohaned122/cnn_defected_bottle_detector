# Python File Guide

This is a directory-by-directory guide to the project's Python files. You do
not need to read every file to run the project. For the order in which the
files work together, see [`BOOK.md`](BOOK.md).

## The main program

### `main.py`

The command-line starting point. It reads a YAML settings file, creates the
model and data loaders, then runs the requested action:

- `train`: train the model, save it, and choose thresholds using normal
  validation images.
- `evaluate`: load the saved model and test it on the separate test images.
- `summary`: print model size and the shape of the data after each layer.

This file connects the other parts; it does not contain the individual
convolution or metric calculations.

## `src/data/` — getting pictures ready

### `src/data/dataset.py`

Finds the MVTec images and pairs defective test images with their ground-truth
masks. It provides three splits:

- `train`: normal images used to teach the model.
- `val`: normal images held aside to check training and set thresholds.
- `test`: normal and defective images used only for the final test.

Each item includes an image, mask, label, defect name, and file path. The
current project uses `MVTecDataset`.

### `src/data/transforms.py`

Turns Pillow images into PyTorch tensors. Images are resized, changed to RGB,
and converted to values between 0 and 1. Masks use nearest-neighbor resizing so
their edges stay discrete, then become zero-or-one values.

### `src/data/dataloader.py`

Wraps a dataset in a PyTorch `DataLoader`. It groups pictures into batches for
the model. Training batches are shuffled; validation and test batches are not.

### `src/data/__init__.py`

Marks `data` as a Python package so other files can import from it.

## `src/models/` — the neural network

### `src/models/blocks.py`

Contains small building blocks. `conv_block` combines a convolution, batch
normalization, and ReLU activation. `conv_output_dim` calculates the output
width or height of a convolution, which is useful when checking shapes.

### `src/models/encoder.py`

The encoder reads an image and makes smaller feature maps with more channels.
These feature maps are the model's compact description of the image. The
encoder can reduce image size with max-pooling or strided convolutions.

### `src/models/decoder.py`

The decoder rebuilds an image from the encoder's feature maps. It enlarges the
feature maps and applies learned convolutions. It uses the original image size,
so even odd-sized images are reconstructed at the correct dimensions.

### `src/models/autoencoder.py`

Joins the encoder and decoder into `ConvAutoencoder`. Calling the model with an
image returns a reconstructed image. `encode` returns the intermediate
features. `model_summary` and `debug_tensor_shapes` help inspect the model.

### `src/models/__init__.py`

Marks `models` as a Python package. Model classes are imported from their
individual files.

## `src/training/` — teaching the network

### `src/training/losses.py`

Compares the rebuilt image with the original. MSE gives larger mistakes more
influence; L1 measures the absolute difference; combined loss averages both.
The default is MSE.

### `src/training/optimizer.py`

Creates the Adam optimizer. The optimizer adjusts the model's learned numbers
so the reconstruction loss can become smaller.

### `src/training/trainer.py`

Contains the training loop. It sends batches through the model, calculates
loss, updates the model during training, and measures loss on validation
images without updating it. It also handles progress display, early stopping,
saving the best/latest checkpoints, training history, and timing.

## `src/evaluation/` — checking the model's answers

### `src/evaluation/anomaly_map.py`

Compares an image with its reconstruction. A large pixel difference becomes a
large value on the anomaly map. It also turns a map into one score per image
and can smooth a map a little.

### `src/evaluation/threshold.py`

Chooses cutoffs using only normal validation images. A pixel or image score
above its cutoff is called unusual. The test answers are not used to choose
these cutoffs.

### `src/evaluation/metrics.py`

Measures how good the predictions are. Image metrics check whether an entire
picture is normal or defective. Pixel metrics check whether the highlighted
area matches the ground-truth mask.

### `src/evaluation/visualizations.py`

Saves visual examples: original image, reconstruction, real mask, heatmap,
overlay, and predicted mask. It also saves training-loss graphs, feature-map
images, and pictures of the model's first filters.

### `src/evaluation/runner.py`

Runs the model over the test data and collects scores, masks, and labels. It
asks `metrics.py` to calculate the results, then saves JSON/CSV files and
example pictures.

### `src/evaluation/__init__.py`

Marks `evaluation` as a Python package.

## `src/utils/` — shared helpers

### `src/utils/device.py`

Chooses CUDA when a compatible GPU is available; otherwise chooses the CPU.

### `src/utils/reproducibility.py`

Sets random seeds for Python, NumPy, and PyTorch. This makes repeated runs more
consistent.

### `src/utils/checkpoints.py`

Saves and loads model files. A checkpoint holds the model's learned values and
settings; it can also hold optimizer information so training can continue.

### `src/utils/logger.py`

Writes training messages to the terminal and a log file.

### `src/utils/__init__.py`

Marks `utils` as a Python package.

### `src/__init__.py`

Marks the main `src` folder as a Python package. This lets Python import
modules such as `src.models.autoencoder`.

## Other Python files

### `app/streamlit_app.py`

Starts the browser interface. A user selects a trained model and uploads an
image. The app loads the saved model, creates a reconstruction and heatmap,
then shows a prediction. It does not train a model when it starts.

### `scripts/run_experiments.py`

Runs a planned set of comparisons such as different kernel sizes, image sizes,
and losses. It saves the settings and measured results for each experiment.
It is optional; the beginner run does not need it.

### `tests/test_core.py`

Checks important parts of the project using small made-up images. These tests
check code behavior; they do not prove that the model is accurate on real
factory images.

## How to start learning the code

Read these in order:

1. `src/data/transforms.py` — how a picture becomes numbers.
2. `src/data/dataset.py` — how pictures and answers are found.
3. `src/models/autoencoder.py` — how the model is put together.
4. `src/training/losses.py` — how copying mistakes are measured.
5. `src/training/trainer.py` — how the model learns from examples.
6. `src/evaluation/anomaly_map.py` — how differences become a heatmap.
7. `src/evaluation/metrics.py` — how the final answers are scored.
8. `main.py` — how the whole program is started.
