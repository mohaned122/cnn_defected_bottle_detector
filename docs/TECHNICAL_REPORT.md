# Technical Report: From-Scratch CNN Autoencoder for MVTec AD

## Status and experimental integrity

This repository implements a reproducible baseline, not a reported benchmark.
The full configured training run and A–F experimental matrix have not been run.
A deliberately undertrained one-epoch pipeline smoke test was run to exercise
real-data loading, calibration, checkpointing, test evaluation, and report
generation. Its results are recorded below as a software smoke test only, not
as evidence of model performance. Synthetic tests validate software behavior
only and are not industrial evaluation results.

## Task, data protocol, and split

The task is one-class anomaly detection: learn a reconstruction function
\(f_\theta\) from normal product images and score a new image by its residual.
MVTec AD provides normal training images, mixed normal/defective test images,
defect categories, and pixel ground-truth masks.

Pillow decodes RGB images. Images use bilinear resizing and become
`float32 [C,H,W]` values in `[0,1]`; masks use nearest-neighbor resizing and
binary values. No ImageNet mean/std normalization is applied because the
decoder's sigmoid predicts `[0,1]`. A seeded subset of normal `train/good`
images is held out for validation. No test image participates in fitting,
early stopping, or calibration. After the best validation-loss checkpoint is
restored, normal validation residuals set pixel and image-score quantiles.
Test labels and masks are read only for final metrics and visual reports.

## Architecture and tensor shapes

The implementation (`src/models/`) is explicit PyTorch code. It does not use a
pretrained model, pretrained weights, or a feature extractor.

Default encoder blocks apply a padded 3×3 convolution, BatchNorm2d, and ReLU.
The first stage maps \(3\to32\) at full resolution; the next maps \(32\to64\)
after downsampling; the third maps \(64\to128\). Max-pooling is 2×2, stride 2,
with no padding. For a 256×256 input the features are:

| Stage | Operation | Shape, excluding batch | Kernel / stride / padding |
|---|---|---:|---|
| Input | RGB tensor | 3×256×256 | — |
| Encoder 1 | Conv 3→32, BN, ReLU | 32×256×256 | 3 / 1 / 1 |
| Downsample 1 | MaxPool | 32×128×128 | 2 / 2 / 0 |
| Encoder 2 | Conv 32→64, BN, ReLU | 64×128×128 | 3 / 1 / 1 |
| Downsample 2 | MaxPool | 64×64×64 | 2 / 2 / 0 |
| Encoder 3 | Conv 64→128, BN, ReLU | 128×64×64 | 3 / 1 / 1 |
| Decoder 1 | Resize, Conv 128→64, BN, ReLU | 64×128×128 | resize + 3 / 1 / 1 |
| Decoder 2 | Resize, Conv 64→32, BN, ReLU | 32×256×256 | resize + 3 / 1 / 1 |
| Output | Resize, Conv 32→3, Sigmoid | 3×256×256 | 3 / 1 / 1 |

Channels, kernel size, and downsampling (`maxpool` or stride-2 convolutions)
are configurable. Padding \(p=\lfloor k/2\rfloor\) keeps dimensions for odd
kernels and stride 1. For odd input sizes, pooling can round down; the decoder
uses the recorded encoder feature sizes rather than assuming exact powers of
two, then resizes to the original input `(H,W)`. Thus output spatial dimensions
exactly match arbitrary input dimensions. `model_summary` and temporary hooks
in `debug_tensor_shapes` expose parameter counts and per-layer output shapes.

Receptive field grows as layers are composed. For a layer with kernel \(k_l\),
stride \(s_l\), previous receptive field \(r_{l-1}\), and input jump \(j_{l-1}\):
\[
r_l = r_{l-1} + (k_l-1)j_{l-1}, \qquad j_l = j_{l-1}s_l.
\]
Starting from \(r_0=j_0=1\), one 3×3 convolution gives a 3×3 input region.
After a stride-2 pool, the next 3×3 convolution expands the receptive field by
four input pixels total (two on each side) because the jump is now two. Larger
kernels and more downsampling increase context but can erase fine defect detail.

## CNN operations: mathematics, examples, and purpose

### Convolution, channels, filters, and feature maps

For input \(x\), output channel \(o\), kernel weights \(w\), and bias \(b\),
the 2D cross-correlation used by PyTorch is
\[
y_{o,i,j}=b_o+\sum_c\sum_{u,v}w_{o,c,u,v}x_{c,i+u,j+v}.
\]
Libraries commonly call this convolution although the kernel is not flipped.
For a one-channel 3×3 patch
\(\begin{bmatrix}1&2&0\\0&1&3\\2&1&0\end{bmatrix}\)
and all-ones kernel, the output at that location is \(1+2+0+0+1+3+2+1+0=10\).
One output channel has one learned filter spanning **all** input channels. A
Conv2d with 3 input channels and 32 output channels learns 32 such filters and
produces 32 feature maps. Local weight sharing detects patterns regardless of
where they appear, with far fewer parameters than a fully connected layer.

### Stride, padding, and output dimensions

For input height \(H\), kernel \(k\), padding \(p\), dilation \(d\), and stride
\(s\), PyTorch's output height is
\[
H_{out}=\left\lfloor\frac{H+2p-d(k-1)-1}{s}+1\right\rfloor
\]
and width uses the same formula. A 5×5 input with `kernel=3, stride=1,
padding=0` gives 3×3; with `padding=1` it stays 5×5. Stride 2 with same
padding reduces a 5-pixel side to 3 (`ceil(5/2)`). Stride controls spatial
sampling; padding preserves border information and makes stage shapes easier
to compose.

### ReLU and nonlinear activation

\(\operatorname{ReLU}(z)=\max(0,z)\). For `[-2, 0, 3]`, output is `[0,0,3]`.
Without a nonlinear activation, a stack of affine convolutions is still one
affine transformation and cannot model complex image structure. ReLU is
computationally simple and gives sparse positive activations. It is used in
hidden blocks; the final sigmoid constrains reconstructed pixels to `[0,1]`.

### Max pooling

A 2×2 max-pool replaces each non-overlapping window by its maximum. The window
`[[1,4],[3,2]]` becomes `4`. Pooling halves each spatial dimension and retains
strong local responses, adding translation tolerance and reducing compute.
It is non-learned and may discard small defects. The experimental alternative
uses stride-2 convolution, whose downsampling filters are learned.

### Batch normalization

For channel values \(x\), batch statistics \(\mu_B,\sigma_B^2\), epsilon
\(\epsilon\), learned scale \(\gamma\), and shift \(\beta\):
\[
\hat{x}=(x-\mu_B)/\sqrt{\sigma_B^2+\epsilon},\quad y=\gamma\hat{x}+\beta.
\]
For a batch with mean 2 and variance 4, the value 4 normalizes to approximately
1 (ignoring epsilon). BatchNorm stabilizes activation scale and learns
channel-wise recentering/rescaling; inference uses running statistics.

### Decoder and transposed convolution

The decoder here uses nearest-neighbor resizing to a known encoder feature size
followed by a learned convolution. Resizing a 2×2 map to 4×4 duplicates each
sample spatially; the convolution learns how to refine that upsampled map. This
avoids output-padding ambiguity and checkerboard artifacts from overlapping
transposed-convolution kernels. A transposed convolution is the gradient of a
convolution with respect to its input, not a true inverse: for one spatial
dimension its output size is
\((n-1)s-2p+d(k-1)+o+1\), where \(o\) is output padding. It can learn
upsampling, but output size and overlap patterns require care.

## Forward pass, loss, backpropagation, and Adam

The encoder and decoder implement \( \hat{x}=f_\theta(x) \). Training minimizes
mean squared reconstruction error:
\[
L_{MSE}(\theta)=\frac{1}{NCHW}\sum_{n,c,i,j}
(\hat{x}_{n,c,i,j}-x_{n,c,i,j})^2.
\]
For target `[0,1]` and prediction `[0.5,0.5]`, the two squared errors are
0.25 and 0.25, so the mean loss is 0.25. L1 averages absolute differences and
is less sensitive to large residual outliers; `combined` averages MSE and L1.

Forward propagation computes each layer in order. Automatic differentiation
applies the chain rule backward: if \(L=(\hat{x}-x)^2\), then
\(\partial L/\partial\hat{x}=2(\hat{x}-x)\); PyTorch propagates these gradients
to every convolution weight. Gradient descent updates
\(\theta\leftarrow\theta-\eta\nabla_\theta L\). Adam maintains exponential
first and second moment estimates \(m_t,v_t\), bias-corrects them, and scales
each parameter's update by \(\hat m_t/(\sqrt{\hat v_t}+\epsilon)\). This can
make optimization less sensitive to per-parameter gradient scale. The project
uses PyTorch Adam, seeded initialization, and validation-loss early stopping.

## Reconstruction anomaly score and calibration

For input \(x\) and reconstruction \(\hat{x}\), the default pixel residual is
\[
A_{i,j}=\frac{1}{C}\sum_c|x_{c,i,j}-\hat{x}_{c,i,j}|.
\]
Squared residuals are also available. The image score averages the largest
configured fraction (default 1%) of map pixels; this is less diluted than a
whole-image mean when defects are small, while max pooling is more sensitive
to isolated noise. Gaussian smoothing is optional and applied before
calibration and test evaluation when configured.

Calibration stores separate thresholds: a pixel-residual quantile for binary
maps and a quantile of normal image scores for image classification. For
example, the 99.5th percentile of held-out normal residuals means roughly
0.5% of calibration pixels exceed that value, subject to finite samples and
distribution shift. It is **not** optimized on defect masks and does not
guarantee a target false-alarm rate on future images. The final test masks are
reserved for honest measurement.

## Evaluation and interpretability

Image detection labels an entire image normal/defective and reports ROC-AUC,
average precision, precision, recall, F1, and confusion matrix. Localization
scores every pixel against ground-truth masks, reporting pixel ROC-AUC,
average precision, IoU, and Dice. Ranking metrics use continuous residual
scores; IoU/Dice use the calibrated fixed pixel threshold. Image detection can
be correct while localization is poor, and vice versa.

Visual reports show the original, reconstruction, mask, residual heatmap, and
thresholded prediction. Encoder feature-map hooks and learned convolution
weights are directly accessible for inspection. No Grad-CAM is included:
the model has no defect classifier head, and residual maps are the actual
defined anomaly score. A residual heatmap is still a model-derived estimate,
not equivalent to a ground-truth segmentation.

## Controlled experiments and reporting

`scripts/run_experiments.py` defines paired one-factor variants:

| Experiment | Comparison | Controlled setting |
|---|---|---|
| A | 3×3 vs 5×5 kernels | Same channels and data |
| B | [16,32,64] vs [32,64,128] | Same kernel and data |
| C | max-pooling vs stride-2 convolution | Same channels/kernel |
| D | MSE vs L1 | Same architecture/data |
| E | 128×128 vs 256×256 | Same architecture/loss |
| F | no smoothing vs Gaussian \(\sigma=1\) | Smoothing used for calibration and test |

Every run uses the configured seed, saves its effective YAML config and
training history, selects by normal validation loss, calibrates only on normal
validation residuals, evaluates the preserved test set, and produces
comparisons from actual outputs. Experiments may be expensive; reduce epochs
for development, report that change, and rerun final comparisons with matched
settings. Do not select among variants against the test set and present that
selection as an unbiased final estimate.

### Measured pipeline smoke test (not a benchmark)

The local bottle split was run for one epoch at 64×64 using channels `[8,16]`,
batch size 8, MSE, and seed 42. The normal-only split contained 188 training
and 21 validation images; all 83 official test images were evaluated with
their masks. The selected epoch had training MSE 0.057523 and validation MSE
0.038833. The 99.5th-percentile normal calibration thresholds were 0.332100
per pixel and 0.342473 for the top-1%-pixel image score.

| Metric | Smoke-test value |
|---|---:|
| Image ROC-AUC | 0.476984 |
| Image average precision | 0.782488 |
| Image precision / recall / F1 at calibrated threshold | 0.888889 / 0.126984 / 0.222222 |
| Image confusion matrix `[[TN,FP],[FN,TP]]` | `[[19,1],[55,8]]` |
| Pixel ROC-AUC / average precision | 0.303842 / 0.038097 |
| Pixel IoU / Dice | 0.002072 / 0.004136 |

These weak localization and recall values are consistent with a tiny model
trained for only one epoch at reduced resolution. They are reported to
demonstrate the end-to-end evaluation path and emphasize that residual
reconstruction is not automatically a useful defect detector. They must not be
compared to fully trained MVTec baselines or treated as final project
performance. The full config and controlled matrix need longer matched
training runs before drawing architectural conclusions.
