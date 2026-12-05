# Bottle Defect Detector

This is a beginner-friendly project that tries to spot unusual areas in bottle
photos. It learns from good bottles, rebuilds a new photo, and highlights
places where its rebuilt picture differs.

**New here? Start with [`docs/BEGINNER_GUIDE.md`](docs/BEGINNER_GUIDE.md).**
It includes exact commands for running and testing the project, where to find
the results, and a short presentation script for a teacher.

For a plain-language explanation of the Python files, see
[`KNOWLEDGE.md`](KNOWLEDGE.md). For the method sequence and how files connect,
see [`BOOK.md`](BOOK.md).

## Quick start

Open PowerShell in this project folder and run:

```powershell
uv sync
uv run python -m unittest discover -s tests -v
uv run python main.py --config configs/beginner.yaml train
uv run python main.py --config configs/beginner.yaml evaluate
```

Training learns from normal bottle photos only. Evaluation checks the separate
test photos and saves example images and scores in
`results/beginner/bottle/`. A useful first thing to open is a picture in
`results/beginner/bottle/reports/`.

The included five-epoch example completed successfully. Its image ROC-AUC was
about **0.64**, while pixel IoU was about **0.03**—so it can rank some images
but does not draw defect areas accurately yet. Your values may differ; see
`results/beginner/bottle/metrics.json`.

To try an uploaded image in a browser:

```powershell
uv sync --extra ui
uv run streamlit run app/streamlit_app.py
```

The app loads a trained checkpoint; it does not train when it starts.

## What is in this project?

- `configs/beginner.yaml` — small settings for a first run.
- `configs/config.yaml` — larger default training settings.
- `src/` — image loading, the neural network, training, and evaluation code.
- `tests/` — quick checks that use small synthetic images.
- `data/mvtec_ad/bottle/` — the bottle image dataset.
- `checkpoints/` — saved trained models and thresholds.
- `results/` — scores, graphs, and visual examples.
- `docs/BEGINNER_GUIDE.md` — run/test instructions and teacher presentation.
- `docs/TECHNICAL_REPORT.md` — optional detailed CNN explanations.

The CNN is written directly in PyTorch; it does not use a pretrained model.
The predicted heatmap is an estimate, not a guarantee: the system can miss
defects or highlight harmless differences. Report the scores produced by your
own run; results are not promised in advance.
