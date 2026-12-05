# Beginner Guide: Run It, Test It, Present It

This guide is written for a first project demonstration. You do not need to
understand every file or equation before you run the program.

## What the program does—in simple words

1. It looks at pictures of **good bottles** and learns to copy their appearance.
2. It tries to rebuild each new picture.
3. If a part of the picture is hard to rebuild, that area gets highlighted.
4. It compares its guesses with the test answers and saves scores and pictures.

The highlighted area is only the model's guess. A bright mark is not proof of a
defect, and the model can miss real defects.

## Run it for the first time

Open PowerShell in the project folder (the folder containing `main.py`).
This project includes the bottle dataset and a prepared Python environment.
Run:

```powershell
uv sync
```

This prepares the project's packages. It does not replace your system Python.
Then run the small beginner model:

```powershell
uv run python main.py --config configs/beginner.yaml train
```

Training time depends on your computer. The model learns only from normal
bottle photos. When training is finished, run the test:

```powershell
uv run python main.py --config configs/beginner.yaml evaluate
```

This second command checks the saved model against the separate test images.
It also creates visual examples and score files.

## How to check whether it worked

1. Run the tests (these check the code with tiny made-up images; they do not
   train a model):

   ```powershell
   uv run python -m unittest discover -s tests -v
   ```

   You should see `OK` at the bottom.

2. After training and evaluation, check that these files exist:

   ```text
   checkpoints/beginner/bottle/best.pt
   checkpoints/beginner/bottle/thresholds.json
   results/beginner/bottle/metrics.json
   results/beginner/bottle/metrics.csv
   results/beginner/bottle/reports/
   ```

3. Open an image inside `results/beginner/bottle/reports/`. Each report shows
   the original photo, the model's copy, the real mask, the heatmap, and the
   model's predicted mask. These pictures are usually easier to understand
   than a table of numbers.

4. Open `results/beginner/bottle/metrics.json` in an editor. The main values to
   mention are `image_level.roc_auc` (how well the model ranks whole images)
   and `pixel_level.iou` (how well the predicted defect area matches the mask).
   Do not expect perfect values. Record the values from your own run—results
   depend on training and computer setup.

In the metrics code, `labels` means the correct answers, `scores` means how
unusual the model thinks an image or pixel is, and `predictions` means its
normal/defective answer after applying a cutoff. The evaluation program
calculates these numbers so you do not have to calculate them by hand.

### Example results already produced in this project folder

I ran the beginner configuration for 5 epochs on the included bottle dataset.
It took about 30 seconds on the available CUDA GPU. The measured image ROC-AUC
was **0.644**, and the pixel IoU was **0.033**. The image score gives some
ability to rank normal versus defective images, but the low IoU shows that the
highlighted defect areas are not very accurate yet. These are real results
from this short run, not promised results for another computer. Your run may
give different values; use the numbers in your own `metrics.json` when you
present.

If you want to upload a picture in a browser, first install the optional app
package and start the interface:

```powershell
uv sync --extra ui
uv run streamlit run app/streamlit_app.py
```

The terminal will print a local web address. Open it in your browser and
select **beginner/bottle** as the model.

## A simple explanation for your teacher

You can use this short script and change the wording so it sounds like you:

> “My project looks for defects in bottle images. I used a convolutional
> autoencoder, which is a neural network that learns to copy normal bottles.
> During training it only sees good bottles. When I give it a test image, it
> rebuilds the image and compares the rebuilt version with the original.
> Differences are shown as a heatmap. I tested it using the separate MVTec
> bottle test set and compared the predictions with the provided defect masks.
> The system can make mistakes, so the heatmap is a warning, not a perfect
> answer.”

For the run already included with this project, you can add: “After five
training rounds, my image ROC-AUC was about 0.64 and my pixel IoU was about
0.03. This means it has some ability to rank images, but its exact defect
locations need improvement.” If you rerun training, replace these with the
numbers from your own results file.

### Suggested 3-minute presentation

1. **The problem (20 seconds):** “Factories need to find damaged products
   quickly. I made a small program that highlights suspicious parts of bottle
   images.”
2. **The data (20 seconds):** Show one normal bottle and one defective bottle.
   Explain that the dataset supplies defect masks, which show where the defect
   is.
3. **How it works (40 seconds):** Show this simple drawing:

   ```text
   Good bottle pictures → learn to rebuild → new picture → compare → heatmap
   ```

4. **Show the result (60 seconds):** Open one report image. Point to the
   original, reconstruction, ground-truth mask, heatmap, and predicted mask.
   Explain that brighter heatmap areas mean larger differences.
5. **Show the test (30 seconds):** Show the results JSON or CSV and read out
   the actual image ROC-AUC and pixel IoU from your run. In simple terms,
   ROC-AUC measures image ranking; IoU measures overlap between the predicted
   defect and the marked defect.
6. **Be honest about limits (20 seconds):** “This is a beginner baseline. It
   sometimes misses defects or highlights harmless differences. It needs more
   training and testing before anyone should rely on it in a factory.”

### Questions you might be asked

**Why train on good bottles only?**  
The goal is to learn what normal looks like. A defect may then look different
when the model tries to rebuild it.

**Does it always find defects?**  
No. Some defects can be rebuilt well, and normal image differences can also
make a bright heatmap. That is why I show measured test results and mistakes.

**What is a heatmap?**  
It is a picture where brighter places mean the original and rebuilt pixels
differed more.

**How do you know whether the answer is right?**  
For testing, I compare the program's predictions with the dataset's
ground-truth masks. The model does not use those test answers to learn.

**What would you improve next?**  
Train longer, test more product categories and image sizes, and study examples
where it misses a defect or highlights a normal area.

## If something goes wrong

- **`uv` is not recognized:** install `uv`, or activate the existing
  `.venv\Scripts\Activate.ps1` environment and run `python main.py ...`.
- **Missing bottle folder:** check that `data\mvtec_ad\bottle\train\good`
  exists and contains PNG images.
- **No model/checkpoint found during evaluation:** run the `train` command
  first, and wait until it finishes.
- **Streamlit cannot find a model:** run training first with the beginner
  config, then start Streamlit again.
- **Training is too slow:** the beginner config is already smaller than the
  full configuration. You may set `epochs` to `2` in
  `configs/beginner.yaml` for a quick demonstration, and clearly say you used
  fewer training passes.

For detailed CNN mathematics and architecture notes, see
[`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md). You do not need to memorize that
report for the short presentation.
