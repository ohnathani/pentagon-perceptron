# Contributions

**Project:** Pentagon — Artificial Intelligence and the Perceptron
**Author:** ohnathani
**Repository:** <https://github.com/ohnathani/pentagon-perceptron>

## Work by milestone

| Milestone | Deliverable | What was done |
|---|---|---|
| 1 | Repository setup and perceptron | Restructured the repository, wrote `.gitignore` and `requirements.txt`, implemented `models/perceptron.py` from scratch, and added the MNIST IDX loader. |
| 2 | Perceptron experiments | Built notebook `01_binary_perceptron.ipynb`: manual update calculation, AND gate, synthetic linearly separable data, and the XOR failure case with its proof. |
| 3 | Binary MNIST classifier | Built notebook `02_binary_digit_classifier.ipynb`: 0-vs-1 filtering, flattening, normalization, training, confusion matrix, misclassified examples, and weight-image interpretation. |
| 4 | MLP and XOR | Implemented `models/mlp.py` (forward pass, ReLU, softmax, cross-entropy, backpropagation, SGD) and built notebook `03_mlp_xor.ipynb`. |
| 5 | MLP on MNIST | Built notebook `04_mlp_mnist.ipynb`: 784→128→64→10 network, train/validation/test split, training curves, per-class metrics, and filter visualisation. |
| 6 | Visualisation, documentation, verification | Wrote `utils/visualization.py`, `utils/metrics.py`, figures, the root end-to-end notebook, README, references, and this document; re-executed every notebook to confirm the reported numbers. |

## Author contributions

- **ohnathani** — project scope, experiment design, implementation, execution,
  analysis, and written documentation.

## AI assistance disclosure

Claude (Anthropic), accessed through Claude Code, was used as a coding and
writing assistant. It helped scaffold the repository, draft implementations
and notebook prose, debug issues, and review the mathematical explanations.

All code in this repository was executed locally on the author's machine, and
every accuracy, loss, and timing value shown in the notebooks and README comes
from those executions. No results were copied from external sources or
invented. The author reviewed the final code and text and is responsible for
its content.

## Reproducibility

- Random seeds are fixed (`SEED = 42`) throughout.
- Training runs on CPU with NumPy only; no GPU is required.
- Dataset files are downloaded by `utils/data_loader.py` and are not stored in
  Git.
- Re-running the notebooks from top to bottom regenerates the figures, logs,
  and saved models.
