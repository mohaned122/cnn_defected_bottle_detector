# Project Book: Method, Sequence, and Connections

This book explains the project from beginning to end in plain language. It
answers three questions:

1. What method does the project use?
2. In what order does it run?
3. How do the files pass work to one another?

For a description of every Python file, see [`KNOWLEDGE.md`](KNOWLEDGE.md).
For short commands to run and test the project, see
[`docs/BEGINNER_GUIDE.md`](docs/BEGINNER_GUIDE.md).

## 1. The main idea

The program learns what **normal bottles** look like. It tries to make a copy
of each bottle picture. After learning, we show it another picture:

- If it can copy the picture well, the picture may be normal.
- If some area is difficult to copy, that area may look different in the
  difference heatmap.

This is a clue, not a guarantee. A model can miss a defect or highlight a
harmless difference.

The model is called a **convolutional autoencoder**:

```text
input bottle picture
       ↓
encoder: keep a smaller description of the picture
       ↓
decoder: use that description to rebuild the picture
       ↓
compare original with rebuilt picture
       ↓
anomaly heatmap and normal/defect guess
```

The convolution layers and model are written directly in PyTorch. The project
does not download a pretrained model.

## 2. The image journey

### Step A: Read and prepare images

The dataset is organized by product type. The current category is `bottle`.
`src/data/dataset.py` finds the image files and `src/data/transforms.py`
prepares each image:

1. Open the image with Pillow.
2. Resize it to the configured width and height.
3. Make sure it has red, green, and blue channels.
4. Convert its color values to numbers between 0 and 1.

For example, one RGB picture can be thought of as a box of numbers with shape
`3 × height × width`. The three means red, green, and blue.

For defective test pictures, the dataset also loads a **mask**. A mask is a
black-and-white answer picture: white pixels mark the defect. It is for
checking the program's answer, not for teaching the model.

### Step B: Keep the data groups separate

The project makes three groups:

| Group | Which bottle pictures? | What they are used for |
|---|---|---|
| Training | Good bottles only | Teach the network to rebuild normal bottles |
| Validation | A held-aside part of the good training set | Check training and choose cutoffs |
| Test | Separate good and defective pictures | Final measurement only |

This separation matters. If test answers are used to tune the model, the test
no longer gives a fair check of how it handles new pictures.

`src/data/dataloader.py` groups images into batches. A batch is just a handful
of images processed together.

### Step C: Build and run the network

`src/models/autoencoder.py` connects two smaller parts:

- `src/models/encoder.py` looks for useful visual patterns and makes the
  representation smaller.
- `src/models/decoder.py` expands those patterns back into a picture.
- `src/models/blocks.py` supplies the repeated convolution block.

An easy way to imagine the encoder is making a compact note about the picture.
The decoder reads that note and draws a copy. During training, the output has
the same height and width as the input so the two can be compared pixel by
pixel.

### Step D: Teach the model

For each training batch:

1. Give good bottle pictures to the model.
2. Get the rebuilt pictures.
3. Compare each rebuilt picture with its original using
   `src/training/losses.py`.
4. Ask Adam (`src/training/optimizer.py`) to adjust the model.
5. Repeat for the next batch.

The loss is a single number for reconstruction error. A smaller number means
the model's copies are closer to their inputs. `src/training/trainer.py` runs
these steps and checks validation images after each training round (called an
**epoch**). It saves the best model and can stop early if validation stops
improving.

The training image loader contains normal images only. Defective test pictures
are not used to update the network.

### Step E: Pick a cutoff using normal examples

A heatmap contains many scores. To decide which scores count as unusual, the
program needs a cutoff (also called a **threshold**).

`src/evaluation/threshold.py` runs the saved model on the held-aside normal
validation pictures. It picks a high score from those normal examples. This
defines the cutoff before the test set is evaluated.

The pixel cutoff is used to turn the heatmap into a black-and-white predicted
mask. The image cutoff is used for the overall normal/defective prediction.

### Step F: Make a heatmap and image score

`src/evaluation/anomaly_map.py` compares the original and rebuilt image:

```text
pixel difference = size of the color difference at that location
```

A bigger difference becomes a brighter heatmap value. To make one score for
the whole picture, the program combines some of its highest-difference pixels.
This keeps a small suspicious area from being averaged away by a large
background.

### Step G: Test and save the results

`src/evaluation/runner.py` brings together the test pictures, model,
thresholds, and ground-truth masks. It calls `src/evaluation/metrics.py` to
calculate:

- **Image metrics:** Did the model rank or classify whole pictures correctly?
- **Pixel metrics:** Did its highlighted pixels overlap the actual defect?

It also asks `src/evaluation/visualizations.py` to save a report picture. The
report places the original, reconstruction, ground-truth mask, heatmap,
heatmap overlay, and predicted mask side by side.

## 3. How the main files connect

```text
configs/beginner.yaml
        │ settings
        ▼
     main.py ──────────────────────────────┐
        │                                  │
        ├── data/dataloader.py             │
        │      └── data/dataset.py         │
        │             └── data/transforms.py
        │                                  │
        ├── models/autoencoder.py           │
        │      ├── models/encoder.py        │
        │      ├── models/decoder.py        │
        │      └── models/blocks.py         │
        │                                  │
        ├── training/trainer.py             │
        │      ├── training/losses.py       │
        │      ├── training/optimizer.py    │
        │      └── utils/checkpoints.py     │
        │                                  │
        └── evaluation/threshold.py         │
               └── evaluation/anomaly_map.py

main.py evaluate
        ├── evaluation/runner.py
        ├── evaluation/anomaly_map.py
        ├── evaluation/metrics.py
        └── evaluation/visualizations.py

app/streamlit_app.py ── loads the saved model and uses the same model,
                        image conversion, and anomaly-map code

scripts/run_experiments.py ── repeats train/evaluate with changed settings
tests/test_core.py ────────── checks small pieces using synthetic images
```

The files in `src/utils/` support several parts:

- `device.py` selects CPU or CUDA.
- `reproducibility.py` sets random seeds.
- `checkpoints.py` saves and loads trained models.
- `logger.py` writes training messages.

The `__init__.py` files mark folders as Python packages. They are not stages of
the machine-learning process.

## 4. The order you run things

### First: check that code works

```powershell
uv run python -m unittest discover -s tests -v
```

The tests use small synthetic pictures. They check that the pieces behave
correctly, but they are not a test of real-world defect accuracy.

### Second: train and calibrate

```powershell
uv run python main.py --config configs/beginner.yaml train
```

Training saves files under:

```text
checkpoints/beginner/bottle/
```

The important files are `best.pt` (the learned model) and `thresholds.json`
(the cutoffs selected from normal validation pictures).

### Third: evaluate on separate test images

```powershell
uv run python main.py --config configs/beginner.yaml evaluate
```

The scores and example reports go under:

```text
results/beginner/bottle/
```

Open an image from `reports/` first. It is usually the clearest way to explain
what the model did. Use `metrics.json` or `metrics.csv` for the measured
numbers.

### Optional: start the upload interface

After training, run:

```powershell
uv run streamlit run app/streamlit_app.py
```

Open the local address printed in the terminal. The interface loads the
checkpoint; it does not train another model.

## 5. What the saved results mean

- `best.pt`: weights learned by the neural network.
- `thresholds.json`: numbers used to decide whether scores look unusual.
- `history.csv`: training and validation error for each epoch.
- `training.json`: run duration and other training information.
- `metrics.json` / `metrics.csv`: final test scores.
- `loss_curve.png`: picture of training and validation error over time.
- `reports/`: side-by-side pictures for explaining predictions.
- `feature_maps.png` and `learned_filters.png`: optional pictures showing
  internal network patterns.

### Two scores to explain in a beginner presentation

- **Image ROC-AUC:** measures how well high scores tend to belong to defective
  pictures rather than normal ones. It is a ranking score, not a percentage of
  images classified correctly.
- **Pixel IoU:** measures overlap between the model's predicted defect area
  and the dataset's real defect mask. `1` means perfect overlap; `0` means no
  overlap.

These scores can tell different stories. A model may rank defective pictures
fairly well but draw the wrong pixels. Always look at the report pictures too.

## 6. The optional experiments

`scripts/run_experiments.py` repeats the same training-and-testing sequence
with changed settings:

- different convolution sizes,
- different numbers of channels,
- pooling versus strided convolution,
- MSE versus L1 loss,
- different picture sizes,
- heatmap smoothing on or off.

The settings and outputs are saved for comparison. This can take much longer
than the beginner run, so it is optional for a first presentation. Never say
an experiment was completed unless you ran it and checked its saved results.

## 7. A short story to tell the teacher

> “First, I prepare the bottle pictures and keep good training examples
> separate from the test pictures. Then a convolutional autoencoder learns to
> rebuild good bottles. I compare each test image with the model's
> reconstruction, which creates an anomaly heatmap. I compare that heatmap
> with the dataset's defect mask to measure how well it worked. It can still
> make mistakes, so the results and example images are important.”

That is the full sequence: **prepare data → learn normal appearance → choose
cutoffs from normal validation examples → test on separate images → inspect
scores and pictures**.
