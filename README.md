# Pentagon — Artificial Intelligence and the Perceptron

A from-scratch implementation and study of the perceptron and a multilayer
perceptron (MLP), written in Python and NumPy. The project starts with the
original assignment — one binary perceptron with two numerical features and
three experimental settings — and then extends the same ideas to binary MNIST
classification and a fully connected network trained with backpropagation.

No TensorFlow, PyTorch, or scikit-learn model implementations are used. Every
weight update, forward pass, and gradient is computed explicitly with NumPy.
scikit-learn appears only in notebook 04 and the root end-to-end notebook, for
the stratified train/validation split; the models and all evaluation metrics
are implemented in this repository.

---

## Explainer video

[![Pentagon explainer video](video/output/pentagon_poster.jpg)](video/output/Pentagon_Perceptron_Explainer.mp4)

A six-minute Manim explainer, **Pentagon — Artificial Intelligence and the
Perceptron**, walks through the linear-algebra foundations, one verified
perceptron update, the three required experiments, and the MLP extension.

[Watch or download the MP4](video/output/Pentagon_Perceptron_Explainer.mp4)
(1920 × 1080, 30 fps, 6:03). Rendering instructions and scene-by-scene notes
are in [`video/README.md`](video/README.md).

---

## Overview

The perceptron is the oldest trainable neural classifier. It computes a
weighted sum of its inputs and fires when that sum crosses a threshold. That
simple rule can separate linearly separable classes, but it cannot represent
XOR. The project demonstrates both sides of that statement experimentally, then
shows how adding hidden layers and a differentiable loss removes the
limitation.

All experiments run on a CPU. The four numbered notebooks and the root
end-to-end notebook are self-contained and were executed from top to bottom;
the results reported below are the outputs of those runs.

---

## Original assignment vs. extensions

| Part | Requirement | Where it lives | Status |
|---|---|---|---|
| **Original assignment** | One binary perceptron, two numerical features | `models/perceptron.py`, notebook 01 | Complete |
| **Original assignment** | Experiment 1: AND gate | Notebook 01 | Complete |
| **Original assignment** | Experiment 2: synthetic linearly separable data | Notebook 01 | Complete |
| **Original assignment** | Experiment 3: XOR, the non-linearly separable case | Notebook 01 | Complete |
| **Original assignment** | Manual numerical prediction and weight update, checked against code | Notebook 01 | Complete |
| **Extension** | Binary MNIST classifier (digit 0 vs. digit 1) using the same perceptron | Notebook 02 | Complete |
| **Extension** | MLP from scratch, applied to XOR | `models/mlp.py`, notebook 03 | Complete |
| **Extension** | MLP applied to all ten MNIST digits | Notebook 04 | Complete |

---

## Results at a glance

| Experiment | Model | Training accuracy | Test accuracy | Notes |
|---|---|---:|---:|---|
| AND gate | Perceptron, 2 features | 100% | — | Converged in 8 epochs; `w = [1.0, 0.5]`, `b = -1.5` |
| Synthetic 2-D | Perceptron, 2 features | 100% | 100% | Converged in 2 epochs |
| XOR | Perceptron, 2 features | 50% | — | Never converged; best epoch still had 1 mistake |
| MNIST 0 vs. 1 | Perceptron, 784 features | 100% | **99.9054%** | 2 mistakes out of 2,115 test images |
| XOR | MLP 2→8→8→2 (114 parameters) | 100% | — | Final loss 0.000589 after 2,000 epochs |
| MNIST 0–9 | MLP 784→128→64→10 (109,386 parameters) | 99.978% | **97.98%** | 202 mistakes out of 10,000 test images |

The MLP MNIST run used 55,000 training images, 5,000 validation images, and
the standard 10,000-image test set. Training took 107.7 seconds in the final
verified run on a CPU-only laptop; timing varies with machine load.

---

## Repository structure

```text
pentagon-perceptron/
├── MLP_Handwritten_Digit_Classifier.ipynb  # main end-to-end demo
├── data/
│   └── mnist/                  # IDX files, downloaded on first use (ignored by Git)
├── models/
│   ├── __init__.py
│   ├── perceptron.py           # binary perceptron: fit, predict, update, save/load
│   └── mlp.py                  # fully connected MLP: forward, backward, SGD
├── notebooks/
│   ├── 01_binary_perceptron.ipynb
│   ├── 02_binary_digit_classifier.ipynb
│   ├── 03_mlp_xor.ipynb
│   └── 04_mlp_mnist.ipynb
├── utils/
│   ├── __init__.py
│   ├── data_loader.py          # MNIST download, IDX parsing, dataset builders
│   ├── metrics.py              # confusion matrix, precision, recall, F1
│   └── visualization.py        # decision boundaries, curves, samples, filters
├── tests/
│   ├── __init__.py
│   ├── test_perceptron.py      # threshold, updates, AND/XOR behaviour
│   ├── test_mlp.py             # forward pass, softmax, loss, XOR, save/load
│   ├── test_gradients.py       # finite-difference gradient checks
│   ├── test_data_loader.py     # IDX parsing, split shapes, synthetic data
│   └── test_metrics.py         # accuracy, confusion matrix, P/R/F1
├── results/
│   ├── figures/                # tracked PNG figures used in this README
│   ├── logs/                   # generated training CSV logs (ignored)
│   └── saved_models/           # generated .npz model files (ignored)
├── video/
│   ├── README.md               # setup and render instructions
│   ├── build_video.py          # renders every scene and concatenates them
│   ├── components.py           # reusable Manim components
│   ├── project_data.py         # verified values and models used by the scenes
│   ├── styles.py               # shared colours and typography
│   ├── tools_video.py          # PyAV helpers for inspecting and joining MP4s
│   ├── manim.cfg               # Manim render configuration
│   ├── scene_01_foundations.py # vectors, dot products, linear combinations, bias
│   ├── scene_02_perceptron.py  # perceptron pipeline and decision boundary
│   ├── scene_03_learning.py    # one complete, verified perceptron update
│   ├── scene_04_experiments.py # AND, synthetic data, XOR
│   ├── scene_05_mlp.py         # MLP extension, nonlinearity, results
│   ├── scene_06_conclusion.py  # findings and closing sentence
│   └── output/
│       ├── Pentagon_Perceptron_Explainer.mp4
│       └── pentagon_poster.jpg
├── documentation/
│   ├── references.md
│   └── contributions.md
├── docs/                       # the drawing demo, served by GitHub Pages as-is
│   ├── index.html
│   ├── style.css
│   ├── app.js                  # canvas, read-out, sample buttons
│   ├── inference.js            # the forward pass, in JavaScript
│   ├── preprocess.js           # drawing -> 28x28 MNIST-style input
│   ├── model.json              # exported weights (generated, committed)
│   ├── samples.json            # four test images + their NumPy logits
│   └── .nojekyll
├── scripts/
│   ├── export_web_model.py     # checkpoint -> docs/model.json (+ --check)
│   └── check_web_model.mjs     # compares the JavaScript against NumPy
├── README.md
├── requirements.txt
└── .gitignore
```

---

## How the models work

### Binary perceptron

For an input vector `x = (x₁, x₂)` the perceptron computes

```text
z = w₁x₁ + w₂x₂ + b
ŷ = 1 if z ≥ 0 else 0
```

and updates its parameters after every mistake:

```text
w ← w + η (y − ŷ) x
b ← b + η (y − ŷ)
```

where `η` is the learning rate. If the prediction is correct, `y − ŷ = 0` and
nothing changes. The decision boundary `w₁x₁ + w₂x₂ + b = 0` is a straight
line; `w` is perpendicular to it and `b` shifts it away from the origin.

The perceptron convergence theorem guarantees that this procedure stops after
a finite number of updates **only when the data is linearly separable**. XOR
is the standard counterexample: its four points impose contradictory
inequalities, so no straight line can separate them. Notebook 01 proves this
and then shows the algorithm cycling near 50% accuracy rather than converging.

### Multilayer perceptron

The MLP stacks linear layers with a non-linear activation:

```text
h⁽¹⁾ = ReLU(x W⁽¹⁾ + b⁽¹⁾)
h⁽²⁾ = ReLU(h⁽¹⁾ W⁽²⁾ + b⁽²⁾)
z    = h⁽²⁾ W⁽³⁾ + b⁽³⁾
p    = softmax(z)
L    = −(1/N) Σᵢ Σₖ Yᵢₖ log pᵢₖ
```

The implementation uses the row-vector convention: `X` has shape
`(n_samples, n_features)` and each weight matrix has shape
`(fan_in, fan_out)`. Hidden layers use ReLU; the output uses softmax.

Backpropagation starts from the softmax–cross-entropy shortcut

```text
∂L/∂z = (p − Y) / N
```

and propagates the error backwards through each layer. For a hidden layer the
gradient is

```text
δ⁽ˡ⁾ = (δ⁽ˡ⁺¹⁾ W⁽ˡ⁺¹⁾ᵀ) ⊙ 1[z⁽ˡ⁾ > 0]
```

with weight and bias gradients `∂L/∂W⁽ˡ⁾ = A⁽ˡ⁻¹⁾ᵀ δ⁽ˡ⁾` and
`∂L/∂b⁽ˡ⁾ = Σ δ⁽ˡ⁾`. Parameters are updated with mini-batch stochastic
gradient descent.

Two numerical details matter in the code:

- Softmax subtracts the row maximum before exponentiating, which prevents
  overflow without changing the result.
- Cross-entropy is computed directly from the logits with the log-sum-exp
  trick, rather than from probabilities with an added epsilon. This keeps the
  loss finite for very small probabilities and makes the analytic gradient
  match a finite-difference check to about `1e-7` relative error.

Weights are initialised with He scaling, `N(0, √(2/fan_in))`, which suits ReLU
networks.

---

## Experiments

### 01 — The perceptron: AND, synthetic data, and XOR

[Open the notebook](notebooks/01_binary_perceptron.ipynb)

The notebook begins with a fully worked manual example. With
`x = (2, 3)`, `w = (-0.2, 0.1)`, `b = -0.5`, and `η = 0.1`, the score is
`z = (-0.2)(2) + (0.1)(3) - 0.5 = -0.6`, so `ŷ = 0`. For the true label
`y = 1` the error is `e = 1`, so
`w ← (-0.2, 0.1) + 0.1(1)(2, 3) = (0, 0.4)` and
`b ← -0.5 + 0.1(1) = -0.4`. The notebook then calls
`Perceptron.update` on the same input and asserts that the results agree.

| Experiment | Separable? | Training accuracy | Epochs | Learned parameters |
|---|---|---:|---:|---|
| AND | Yes | 100% | 8 | `w = [1.0, 0.5]`, `b = -1.5` |
| Synthetic 2-D | Yes | 100% | 2 | `w = [0.25263, 0.32649]`, `b = 0.0` |
| XOR | No | 50% | 200 | `w = [-0.1, 0.0]`, `b = -0.2` |

The AND boundary passes through `(1, 1)` because the prediction rule uses
`z ≥ 0`; that point is classified as 1. In the XOR run the best epoch still
contained one mistake, and no epoch reached zero mistakes — direct experimental
evidence of the limitation proved in the same notebook.

| AND boundary | AND training curve |
|---|---|
| ![AND decision boundary](results/figures/01_and_decision_boundary.png) | ![AND training curve](results/figures/01_and_training.png) |

| XOR boundary | XOR training curve |
|---|---|
| ![XOR decision boundary](results/figures/01_xor_decision_boundary.png) | ![XOR training curve](results/figures/01_xor_training.png) |

### 02 — Binary MNIST classifier (0 vs. 1)

[Open the notebook](notebooks/02_binary_digit_classifier.ipynb)

The 28×28 images are flattened row-major into 784 features and scaled to
`[0, 1]`. Filtering the training set to digits 0 and 1 leaves 12,665 examples;
the test set leaves 2,115. The same `Perceptron` class from notebook 01 is
used unchanged.

| Metric | Value |
|---|---:|
| Training accuracy | 100% |
| Test accuracy | **99.9054%** |
| Epochs run | 10 (of a maximum of 30) |
| Test mistakes | 2 |

Confusion matrix (rows = true, columns = predicted):

```text
[[ 979    1]
 [   1 1134]]
```

The two errors are a 1 predicted as 0 (score `-0.767`) and a 0 predicted as 1
(score `0.863`). Visualising the 784 weights as a 28×28 image shows the
classifier learned a stroke template: positive weights concentrate on the
central vertical stroke that distinguishes a 1, and negative weights sit where
a 0's ring would be. The notebook also shows the score distribution and the
misclassified images.

| Confusion matrix | Learned weight image |
|---|---|
| ![Confusion matrix](results/figures/02_confusion_matrix.png) | ![Weight image](results/figures/02_weight_image.png) |

### 03 — MLP on XOR

[Open the notebook](notebooks/03_mlp_xor.ipynb)

A `2→8→8→2` network with 114 parameters is trained on the four XOR points with
learning rate 0.5, batch size 4, and 2,000 epochs.

| Model | Parameters | Training accuracy |
|---|---:|---:|
| Perceptron | 3 | 50% |
| MLP 2→8→8→2 | 114 | **100%** |

The final loss is 0.000589. All four points are classified correctly. The
least confident prediction is `(0, 0)`, with `P(class 0) = 0.9978` and
`P(class 1) = 0.0022`, so every probability is within about `0.002` of 0 or 1.
The notebook also
inspects the hidden activations and output logits to show how the hidden
layers bend the input space so that a linear output layer can separate it.

| Architecture | Learned XOR boundary |
|---|---|
| ![XOR architecture](results/figures/03_xor_architecture.png) | ![XOR MLP boundary](results/figures/03_xor_decision_boundary.png) |

### 04 — MLP on all ten MNIST digits

[Open the notebook](notebooks/04_mlp_mnist.ipynb)

The network is `784→128→64→10` with 109,386 parameters. The training set is
split 55,000/5,000 into train/validation, stratified by class with seed 42;
the official 10,000-image test set is held out until the end.

| Hyperparameter | Value |
|---|---|
| Hidden layers | 128, 64 |
| Learning rate | 0.1 |
| Batch size | 64 |
| Epochs | 20 |
| Weight initialisation | He normal |
| Optimiser | Mini-batch SGD |

| Split | Loss | Accuracy |
|---|---:|---:|
| Training | 0.00461 | 99.978% |
| Validation | — | 97.62% |
| Test | — | **97.98%** |

The 202 test mistakes are concentrated in visually similar digits. The
confusion matrix, normalised confusion matrix, per-class precision/recall/F1
table, sample predictions, and first-layer filters are all produced by the
notebook. Training and validation curves show the expected pattern: training
loss keeps falling while validation performance flattens, which is the first
sign of overfitting.

| Training curves | Confusion matrix |
|---|---|
| ![Training curves](results/figures/04_training_curves.png) | ![MNIST confusion matrix](results/figures/04_confusion_matrix.png) |

| First-layer filters | Misclassified examples |
|---|---|
| ![First-layer filters](results/figures/04_first_layer_weights.png) | ![Misclassified digits](results/figures/04_misclassified.png) |

---

## Installation

Requires Python 3.10 or newer. The project runs on CPU and needs no GPU.

```bash
git clone https://github.com/ohnathani/pentagon-perceptron.git
cd pentagon-perceptron
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

The MNIST files are downloaded automatically on first use from the CVDF
mirror of the original MNIST distribution
(`https://storage.googleapis.com/cvdf-datasets/mnist/`). The loader accepts
both gzip-compressed and already-extracted IDX files and validates the magic
numbers, dimensions, and label counts.

---

## Running the notebooks

Start Jupyter from the repository root so the imports resolve:

```bash
pip install -r requirements.txt
jupyter notebook
```

## The drawing demo

`docs/` is a small static site: draw a digit with the mouse or a finger and the
network classifies it in the browser. There is no server and no build step — the
trained weights are exported to `docs/model.json` and the forward pass is
re-implemented in `docs/inference.js`, because GitHub Pages cannot run Python.

The page shows the predicted digit, the confidence, all ten probabilities, the
28 × 28 image the network received, both hidden-layer activations and the raw
logits. The page opens in a light theme and the header toggle switches to dark,
remembering the choice on later visits. Four buttons load real MNIST test images; for those the page compares
its own logits with the ones NumPy wrote into `docs/samples.json` and displays
the difference, so the JavaScript is checked against Python every time it runs.

Serve it locally from the repository root (fetching `model.json` needs HTTP,
not `file://`):

```bash
python3 -m http.server -d docs
# open http://localhost:8000/
```

To publish it: **Settings → Pages → Deploy from a branch**, branch `main`,
folder `/docs`. The site is plain HTML, CSS and JavaScript, so GitHub serves the
files exactly as they are (`.nojekyll` keeps Jekyll out of the way).

`docs/model.json` is generated and committed, because the checkpoint it comes
from lives in `results/saved_models/` which is ignored by Git and MNIST is not
in the repository. Regenerate it after retraining, and verify at the same time:

```bash
python3 scripts/export_web_model.py --check
```

That rewrites `docs/model.json` and `docs/samples.json`, then runs the 200-image
sample plus the four demo images through `node` and compares the JavaScript
logits with NumPy's (largest difference is currently about 9e-5, against a
tolerance of 1e-3). Commit the two JSON files with the change.

`MLP_Handwritten_Digit_Classifier.ipynb` looks after itself in its first cell:
it pip-installs whichever dependencies the kernel cannot import and, when
`models/` and `utils/` are not on the machine, it fetches the repository from
GitHub. Uploading only the `.ipynb` to Google Colab therefore works, and the
notebook can be run from top to bottom anywhere.

For a compact end-to-end run, open
`MLP_Handwritten_Digit_Classifier.ipynb` at the repository root: it loads the
data, trains the network, and evaluates it in one place. For the full
explanations, run the numbered notebooks in order:

1. `notebooks/01_binary_perceptron.ipynb`
2. `notebooks/02_binary_digit_classifier.ipynb`
3. `notebooks/03_mlp_xor.ipynb`
4. `notebooks/04_mlp_mnist.ipynb`

To re-execute everything from the command line:

```bash
python3 -m nbconvert --to notebook --execute --inplace MLP_Handwritten_Digit_Classifier.ipynb
python3 -m nbconvert --to notebook --execute --inplace notebooks/01_binary_perceptron.ipynb
python3 -m nbconvert --to notebook --execute --inplace notebooks/02_binary_digit_classifier.ipynb
python3 -m nbconvert --to notebook --execute --inplace notebooks/03_mlp_xor.ipynb
python3 -m nbconvert --to notebook --execute --inplace notebooks/04_mlp_mnist.ipynb
```

Training the MNIST MLP typically takes one to two minutes on an unloaded
CPU-only laptop. A later audit run on the same machine, under heavier load,
measured 408 seconds for the same 20 epochs. The main notebook and notebook 04
both print the measured time rather than assuming a value. Figures are written
to `results/figures/`, training logs to `results/logs/`, and model checkpoints
to `results/saved_models/`.

---

## Reproducibility

- Every experiment uses a fixed seed (`SEED = 42` for data splitting and model
  initialisation).
- Batch order and weight initialisation come from
  `numpy.random.default_rng(seed)`, so runs are repeatable.
- The train/validation/test split is stratified and performed before any
  training, and the test set is never used for model selection.
- Datasets are not committed to Git; `.gitignore` excludes `data/` and
  `archive/`.
- All notebooks in this repository were executed with the final code, and the
  numbers in this README come from those executions.

Exact accuracy may vary by a small amount across NumPy versions or BLAS
backends because floating-point summation order can differ. The reported
figures are the values produced in the verified run recorded in the notebooks.

---

## Verification performed

- The hand-worked perceptron update in notebook 01 is asserted against
  `Perceptron.update`; both produce `w = [-0.4, 0.5]`, `b = 0.1`.
- AND and the synthetic dataset converge to 100% training accuracy; XOR does
  not, and the notebook reports the minimum mistakes per epoch rather than
  hiding the failure.
- The IDX loader validates magic numbers, header dimensions, sample counts,
  image shape, and label range before returning any array.
- Weight gradients were checked against central finite differences for
  architectures with zero, one, and two hidden layers; the largest relative
  error was `3.7e-7`.
- Model `save`/`load` round-trips were checked, including identical
  predictions after reloading.
- All five notebooks (the four numbered notebooks and the root end-to-end
  notebook) were executed from top to bottom and contain no error outputs.
- The automated test suite in `tests/` passes; it covers perceptron updates,
  MLP forward/backward passes, finite-difference gradient checks, XOR
  learning, IDX loading, and the evaluation metrics.

## Automated tests

The `tests/` directory uses only the standard-library `unittest` framework, so
no extra dependency is required. Run the suite from the repository root:

```bash
python3 -m unittest discover -s tests -v
```

The tests check behaviour rather than merely checking that functions run. They
cover the threshold convention, one-step weight and bias updates (including
the hand-worked example above), the no-update case, AND learning, the XOR
failure of the linear perceptron, MLP forward shapes and probability
normalisation, stable softmax, cross-entropy, finite-difference gradient
checks for zero, one, and two hidden layers, MLP learning of XOR, save/load
round-trips, IDX parsing and validation, the MNIST split shapes, and the
accuracy, confusion-matrix, precision, recall, and F1 calculations.

## Evaluation

The project does not rely on accuracy alone. `utils/metrics.py` implements:

- **Confusion matrix** with rows as true labels and columns as predictions.
- **Precision, recall, and F1** per class, with zero denominators handled as
  0.0 rather than raising.
- **Macro and weighted averages** for the multi-class MNIST experiment.

For binary MNIST the classes are almost balanced, so accuracy is informative;
for ten-class MNIST the per-class table and confusion matrix expose which
digits are confused (for example, 4/9 and 3/5/8).

---

## Limitations

- The perceptron is a linear classifier. It cannot solve XOR or any other
  non-linearly separable problem, no matter how long it trains.
- The MLP uses a fixed architecture and fixed hyperparameters; no grid search
  or regularisation (dropout, weight decay) is applied.
- The MNIST MLP reaches about 98% test accuracy. Convolutional networks reach
  much higher, but implementing one is outside the scope of this project.
- The implementation favours clarity over speed: loops are explicit and
  gradient computation is not fused.
- Only fully connected layers, ReLU, and softmax are implemented. There is no
  GPU support, autograd, or mini-batch optimiser beyond plain SGD.

---

## What this project demonstrates

1. A perceptron can be derived, implemented, and verified by hand.
2. It converges on linearly separable data and fails on XOR, matching theory.
3. The same linear unit scales to 784-dimensional MNIST and reaches 99.9% on a
   two-class problem.
4. Hidden layers plus a non-linear activation solve XOR with 114 parameters.
5. Backpropagation, implemented from scratch, trains a 109,386-parameter
   network to 97.98% on ten-class MNIST.
6. Correct evaluation requires confusion matrices and per-class metrics, not
   just a single accuracy number.

---

## Documentation

- [References](documentation/references.md) — the papers and tools behind the project.
- [Contributions](documentation/contributions.md) — milestone breakdown and AI-assistance
  disclosure.

## Contributors

This is a collaborative student project. The full contributor list and the
project's AI-assistance disclosure are in
[Contributions](documentation/contributions.md).

- Nathaniel (repository owner) — [@ohnathani](https://github.com/ohnathani)
- Sara Belga — [@aratzki](https://github.com/aratzki)
- Leo — [@C-Rndm](https://github.com/C-Rndm)
- lumpybeez — [@crystalcantero](https://github.com/crystalcantero)
- viaangela-max — [@viaangela-max](https://github.com/viaangela-max)
- Arjay Cedigo — [@RJCed](https://github.com/RJCed)
