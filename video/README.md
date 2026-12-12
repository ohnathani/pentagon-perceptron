# Pentagon — Artificial Intelligence and the Perceptron

A six-part Manim explainer that follows the repository from the linear-algebra
building blocks of a single perceptron to a trained multilayer network. Every
number that appears as a *result* is produced by this project's own code; the
figures are recomputed and asserted when the scene is built.

- **Final video:** `output/Pentagon_Perceptron_Explainer.mp4`
- **Format:** 1920 × 1080, 16:9, 30 fps
- **Length:** 363.3 s (6:03), verified after concatenation
- **Source:** six Python files in this directory, with shared components

The closing sentence is exactly:

> Linear algebra provides the mathematical foundation for representing data,
> learning relationships, and making predictions.

---

## 1. Windows setup

These instructions assume PowerShell and a fresh checkout.

### 1.1 Python and the virtual environment

Manim CE supports Python 3.9–3.12; this project was rendered with **Python
3.12**.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r ..\requirements.txt
```

If PowerShell refuses to run the activation script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

### 1.2 LaTeX (required by `MathTex`)

Install [MiKTeX](https://miktex.org/download) and let it install missing
packages automatically. The default location is:

```
%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64
```

`build_video.py` adds that directory to `PATH` when `latex` is not already
available. If you render scenes by hand, add it yourself:

```powershell
$env:PATH = "$env:LOCALAPPDATA\Programs\MiKTeX\miktex\bin\x64;$env:PATH"
```

### 1.3 FFmpeg

Manim writes video through FFmpeg. Install it with one of:

```powershell
winget install Gyan.FFmpeg
# or
choco install ffmpeg
```

Then confirm `ffmpeg -version` works in a new terminal.

---

## 2. Rendering

All paths below are relative to `video/`.

### 2.1 Full build (recommended)

```powershell
python build_video.py
```

The script:

1. renders all eight scene classes at 1080p,
2. checks that every clip has the same dimensions and frame rate,
3. concatenates them into `output/Pentagon_Perceptron_Explainer.mp4`,
4. probes the result and fails if it is shorter than 300 seconds.

Useful variants:

```powershell
python build_video.py --quality low     # fast 480p preview
python build_video.py --skip-render     # concatenate existing clips only
python build_video.py --output my.mp4
```

### 2.2 Rendering one scene

```powershell
manim -qh scene_02_perceptron.py BinaryPerceptron
manim -ql scene_04_experiments.py ExperimentXOR
```

Manim writes to `media/videos/<file>/<quality>/<Class>.mp4`. The build script
pins the final render to 30 fps; `manim.cfg` supplies the 30 fps default and
the dark `#0B1020` background for renders that do not override it.

### 2.3 Verifying the data without rendering

```powershell
python project_data.py
```

This re-runs the perceptron experiments, the hand-worked update, and the XOR
MLP, printing the same values used by the scenes. Every helper in
`project_data.py` asserts its results against `models/perceptron.py`,
`models/mlp.py`, or the recorded notebook run before returning.

The repository's own tests can be run from the project root:

```powershell
pip install pytest
python -m pytest tests
```

---

## 3. Scene-by-scene explanation

| # | Class | File | Length | Purpose |
|---|-------|------|--------|---------|
| 1 | `Foundations` | `scene_01_foundations.py` | 53.3 s | Vectors, dot product, linear score |
| 2 | `BinaryPerceptron` | `scene_02_perceptron.py` | 52.3 s | Pipeline, boundary, rotation and bias |
| 3 | `PerceptronLearning` | `scene_03_learning.py` | 61.0 s | One verified update, error cases, η |
| 4a | `ExperimentAND` | `scene_04_experiments.py` | 33.1 s | AND gate converges |
| 4b | `ExperimentSynthetic` | `scene_04_experiments.py` | 37.1 s | 300 separable points, held-out test |
| 4c | `ExperimentXOR` | `scene_04_experiments.py` | 40.0 s | Impossibility proof, cyclic mistakes |
| 5 | `MLPExtension` | `scene_05_mlp.py` | 47.4 s | Layers, ReLU, XOR boundary, MNIST |
| 6 | `Conclusion` | `scene_06_conclusion.py` | 39.1 s | Results, three regimes, closing line |

### Scene 1 — Linear algebra foundations

A data table becomes a set of points; one row, `x = (2, 1.5)`, is promoted to
a vector. A second vector `w = (1, 0.5)` is introduced, and the dot product is
computed term by term (`2 + 0.75 = 2.75`). The geometric reading is shown with
a projection and the identity `w·x = ‖w‖‖x‖cos θ`. A bias `b = -0.5` turns the
weighted sum into the complete linear score `z = 2.25`, displayed as both a
sum and a matrix-vector product.

### Scene 2 — The binary perceptron

The forward pipeline (`inputs → weighted sum → step → prediction`) is built
once, then the rule `ŷ = 1 iff z ≥ 0` is derived. Setting `z = 0` gives the
boundary `x₂ = -2x₁ + 1`, drawn on a plane with the weight vector perpendicular
to it. Two points are classified from their scores. The scene then changes the
weights to `(0.6, 1.5)` to show rotation, and the bias from `-0.5` to `0.9` to
show a parallel shift of `|Δb| / ‖w′‖ ≈ 0.87`. The step activation is plotted
last, including the tie convention at `z = 0`.

### Scene 3 — Learning from mistakes

The update rule is stated with its three pieces: prediction, error
`e = y - ŷ`, and the parameter updates. A hand-worked example from the
repository (`x = (2,3)`, `w = (-0.2,0.1)`, `b = -0.5`, `η = 0.1`) is carried
through: `z = -0.6`, `ŷ = 0`, `e = 1`, new `w = (0, 0.4)`, new `b = -0.4`, and
`z_new = 0.8`. A number line shows the score crossing zero. The four
label/prediction cases are tabulated (only mistakes update), and the change in
score is derived as `Δz = ηe(‖x‖² + 1) = 14η`. A small table varies η to show
that the rule is unchanged while the step size grows.

### Scene 4 — Three experiments

**AND.** The four examples and their labels are plotted. Training is replayed
epoch by epoch: the boundary first enters the view at epoch 5, converges at
epoch 8 with zero mistakes, and ends at `w = (1.0, 0.5)`, `b = -1.5`. The four
scores are `-1.5, -1.0, -0.5, 0.0`; the last is a tie, which the `z ≥ 0` rule
assigns to class 1. A bar chart shows the actual mistake count per epoch.

**Synthetic data.** 300 points are generated with a known margin (`0.4`,
seed `42`) and split 240/60. The first epoch's eight corrections are replayed
one at a time, so the boundary visibly moves. Training stops after epoch 2
with zero mistakes; both train and held-out accuracy are 100%, and the final
line is `w = (0.2526, 0.3265)`, `b = 0`. The caption notes that this is *a*
separating line, not a maximum-margin one.

**XOR.** The alternating labels are plotted and three candidate lines are
tried; for each candidate the scene computes which corner it misses (the
highlighted mistake is not hard-coded). The four labels imply
`b < 0`, `w₂ + b ≥ 0`, `w₁ + b ≥ 0`, `w₁ + w₂ + b < 0`, hence
`-2b ≤ w₁ + w₂ < -b`, hence `b ≥ 0` — a contradiction. The actual 200-epoch
run is then charted: accuracy 50%, minimum mistakes 1, zero-mistake epochs 0,
final `w = (-0.1, 0.0)`, `b = -0.2`.

### Scene 5 — Extension: neural networks

A 2→8→8→2 network is drawn, and the forward pass is written one layer at a
time in row-vector form. The 114 parameters are counted explicitly, and the
trained XOR network is queried at `(0,0)`: `P(class 0) = 0.9978`. ReLU is
plotted, and the scene shows algebraically why two linear layers without a
nonlinearity collapse into one. The real 0.5-probability contour of the
trained network is drawn over the four XOR points, then two result cards
summarize XOR (100%, loss `0.000589`) and MNIST (97.98% test, 202 mistakes,
109,386 parameters).

### Scene 6 — Conclusion

The conceptual chain (features → weights → dot product → bias → separability)
is restated next to a card of verified results. The limits are made explicit:
separable data converge, non-separable data cycle, and a nonlinear hidden
layer bends the space. The video closes on the required sentence about linear
algebra.

---

## 4. Equations used

**Foundations**

```
x = [x₁, x₂]ᵀ,   w = [w₁, w₂]ᵀ,   b ∈ ℝ
w·x = w₁x₁ + w₂x₂ = ‖w‖ ‖x‖ cos θ
z = [w₁ w₂] [x₁, x₂]ᵀ + b
```

**Perceptron**

```
z = w·x + b
ŷ = step(z) = 1 if z ≥ 0 else 0
w₁x₁ + w₂x₂ + b = 0
x₂ = -(w₁/w₂)x₁ - b/w₂
distance to boundary = |z| / ‖w‖
bias shift distance = |Δb| / ‖w‖
```

**Learning rule**

```
e = y - ŷ,   e ∈ {-1, 0, +1}
w ← w + η e x
b ← b + η e
Δz = η e (‖x‖² + 1)
```

**XOR impossibility**

```
b < 0,  w₂ + b ≥ 0,  w₁ + b ≥ 0,  w₁ + w₂ + b < 0
⇒ -2b ≤ w₁ + w₂ < -b
⇒ b ≥ 0,  contradicting b < 0
```

**Multilayer perceptron (row-vector convention)**

```
z⁽¹⁾ = x W⁽¹⁾ + b⁽¹⁾        a⁽¹⁾ = ReLU(z⁽¹⁾)
z⁽²⁾ = a⁽¹⁾ W⁽²⁾ + b⁽²⁾     a⁽²⁾ = ReLU(z⁽²⁾)
z⁽³⁾ = a⁽²⁾ W⁽³⁾ + b⁽³⁾     p = softmax(z⁽³⁾)
ReLU(z) = max(0, z)
without nonlinearity: W⁽²⁾(W⁽¹⁾x + b⁽¹⁾) + b⁽²⁾ = (W⁽²⁾W⁽¹⁾)x + b′
parameters: 2(8) + 8 + 8(8) + 8 + 8(2) + 2 = 114
loss: categorical cross-entropy
```

---

## 5. How the animation maps onto the project

| Animation element | Project source |
|---|---|
| `z = w·x + b`, `ŷ = step(z)` | `models/perceptron.py` → `decision_function`, `predict` |
| One update, `w`/`b` changes, error `e` | `models/perceptron.py` → `update` |
| Epochs, mistake counts, early stopping | `models/perceptron.py` → `fit` |
| AND, separable, XOR data sets | `utils/data_loader.py` → `make_and_dataset`, `make_linearly_separable`, `make_xor_dataset` |
| Replayed per-epoch boundaries | `video/project_data.py` → `_record_training` (calls `Perceptron.update`, then asserts against `Perceptron.fit`) |
| Worked update in Scene 3 | `video/project_data.py` → `manual_example` (asserted against `Perceptron.update`) |
| XOR MLP metrics and probabilities | `video/project_data.py` → `load_xor_mlp` (trains `models/mlp.py` `MLP`) |
| Yellow decision contour in Scene 5 | `video/project_data.py` → `xor_boundary_paths` (0.5 level of the trained `MLP.predict_proba`) |
| MNIST card | The recorded run documented in the root `README.md` (97.98%, 202 mistakes, 109,386 parameters) |

The animation code never re-implements training: it imports the repository
modules through `project_data.py`. `project_data.py` asserts the replayed
weights, biases, mistake history, MLP accuracy (100%), parameter count (114),
and loss (`< 1e-3`) before any scene is allowed to use them.

---

## 6. Actual results vs. illustrative visuals

**Recomputed from the project at render time**

- Scene 3: every number in the hand-worked update (`-0.6`, `e = 1`,
  `w = (0, 0.4)`, `b = -0.4`, `z_new = 0.8`).
- Scene 4: AND convergence (8 epochs, 0 mistakes, scores `-1.5, -1.0, -0.5,
  0.0`), the synthetic 240/60 split and 100%/100% accuracies, the first-epoch
  boundary trace, and the full XOR mistake history (200 epochs, 50%, minimum
  1, zero-mistake epochs 0).
- Scene 5: the XOR MLP is trained in `load_xor_mlp` (100%, loss `0.000589`,
  114 parameters, `P((0,0) → 0) = 0.9978`) and its real decision contour is
  plotted.

**Recorded from the project, displayed as a result**

- The MNIST card (`97.98%`, `202` test mistakes, `109,386` parameters) comes
  from the notebook/root README run. The video does not retrain MNIST.

**Illustrative, with exact arithmetic**

- Scene 1's four-row table, `x = (2, 1.5)`, `w = (1, 0.5)`, `b = -0.5`, and
  the dot product `2.75` are a teaching example, not a data-set sample. The
  vector arithmetic shown is exact.
- Scene 2's plane, `w = (1, 0.5)`, `b = -0.5`, the boundary
  `x₂ = -2x₁ + 1`, the two probe points (`z = 1.70` and `z = -2.50`), the
  rotation to `w′ = (0.6, 1.5)`, and the shift to `b = 0.9`
  (`0.87` units) are pedagogical.
- Scene 2's step-function probes (`z = -1.2`, `z = 1.3`) illustrate the
  activation; they are not data points.
- Scene 4's three XOR candidate lines are chosen to make the impossibility
  concrete. The *mistake each line makes* is computed from the labels, and
  the three candidates are not claimed to be trained models.

The network diagram in Scene 5 is schematic, but its layer widths (2, 8, 8, 2)
and parameter count are those of the trained model.

---

## 7. Files

```
video/
  scene_01_foundations.py     Scene 1
  scene_02_perceptron.py      Scene 2
  scene_03_learning.py        Scene 3
  scene_04_experiments.py     Scenes 4a, 4b, 4c
  scene_05_mlp.py             Scene 5
  scene_06_conclusion.py      Scene 6
  components.py               Shared planes, arrows, cards, captions
  styles.py                   Palette, fonts, chapter titles
  project_data.py             Data and assertions against the real models
  tools_video.py              PyAV probe / frame extraction / concat
  build_video.py              Render, concatenate, verify duration
  manim.cfg                   1080p, 30 fps, dark background
  output/                     Final MP4 (created by build_video.py)
```

`media/` holds Manim's intermediate renders and is not part of the deliverable.

---

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `FileNotFoundError: latex` | Install MiKTeX; reopen the terminal; run `build_video.py`, which adds the default path |
| LaTeX stalls on a missing package | Open MiKTeX Console once and allow automatic package installation |
| `ffmpeg` not found | Install FFmpeg with `winget`/`choco` and reopen the terminal |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process RemoteSigned` |
| Manim renders the wrong clip during concat | Re-run without `--skip-render`; the build selects by frame height |
| Video under 300 s | Do not cut waits; the scene timings are part of the pacing requirement |
