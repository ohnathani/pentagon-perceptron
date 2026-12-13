# Contributions

**Project:** Pentagon — Artificial Intelligence and the Perceptron
**Repository:** <https://github.com/ohnathani/pentagon-perceptron>

## Contributors

This repository is a collaborative undergraduate project. All six people
below are project contributors and collaborators.

| Name | GitHub profile |
|---|---|
| Nathaniel (repository owner) | [@ohnathani](https://github.com/ohnathani) |
| Sara Belga | [@aratzki](https://github.com/aratzki) |
| Leo | [@C-Rndm](https://github.com/C-Rndm) |
| lumpybeez | [@crystalcantero](https://github.com/crystalcantero) |
| viaangela-max | [@viaangela-max](https://github.com/viaangela-max) |
| Arjay Cedigo | [@RJCed](https://github.com/RJCed) |

The milestone table below records the project's deliverables. It is not an
attribution of individual commits, and the Git history alone does not
represent the full contribution of every collaborator.

## Work by milestone

| Milestone | Deliverable | What was done |
|---|---|---|
| 1 | Repository setup and perceptron | Restructured the repository, wrote `.gitignore` and `requirements.txt`, implemented `models/perceptron.py` from scratch, and added the MNIST IDX loader. |
| 2 | Perceptron experiments | Built notebook `01_binary_perceptron.ipynb`: manual update calculation, AND gate, synthetic linearly separable data, and the XOR failure case with its proof. |
| 3 | Binary MNIST classifier | Built notebook `02_binary_digit_classifier.ipynb`: 0-vs-1 filtering, flattening, normalization, training, confusion matrix, misclassified examples, and weight-image interpretation. |
| 4 | MLP and XOR | Implemented `models/mlp.py` (forward pass, ReLU, softmax, cross-entropy, backpropagation, SGD) and built notebook `03_mlp_xor.ipynb`. |
| 5 | MLP on MNIST | Built notebook `04_mlp_mnist.ipynb`: 784→128→64→10 network, train/validation/test split, training curves, per-class metrics, and filter visualisation. |
| 6 | Visualisation, documentation, verification | Wrote `utils/visualization.py`, `utils/metrics.py`, figures, the root end-to-end notebook, README, references, this document, and the `tests/` suite; re-executed every notebook to confirm the reported numbers. |

## AI assistance disclosure

Claude (Anthropic), accessed through Claude Code, was used as a coding and
writing assistant. It helped scaffold the repository, draft implementations
and notebook prose, debug issues, and review the mathematical explanations.

All code in this repository was executed locally on the contributors'
machines, and every accuracy, loss, and timing value shown in the notebooks
and README comes from those executions. No results were copied from external
sources or invented. The contributors reviewed the final code and text and are
responsible for its content.

## Reproducibility

- Random seeds are fixed (`SEED = 42`) throughout.
- Training runs on CPU with NumPy only; no GPU is required.
- Dataset files are downloaded by `utils/data_loader.py` and are not stored in
  Git.
- Re-running the notebooks from top to bottom regenerates the figures, logs,
  and saved models.
- The automated tests can be run with
  `python -m unittest discover -s tests -v`.
