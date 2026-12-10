"""Evaluation metrics implemented directly from their definitions.

Scikit-learn is allowed in this project for convenience, but writing the
metrics by hand makes their meaning explicit. All functions take 1-D
arrays of integer class labels and use rows = true class, columns =
predicted class for the confusion matrix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _as_labels(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(
            f"y_true and y_pred have different lengths: "
            f"{y_true.shape[0]} vs {y_pred.shape[0]}"
        )
    if y_true.shape[0] == 0:
        raise ValueError("Arrays must not be empty")
    return y_true, y_pred


def accuracy_score(y_true, y_pred) -> float:
    """Fraction of predictions that equal the true label."""
    y_true, y_pred = _as_labels(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


def one_hot(y, n_classes: int | None = None) -> np.ndarray:
    """Convert integer labels into a one-hot matrix.

    Example: y = [0, 2, 1] with n_classes=3 becomes
    [[1, 0, 0], [0, 0, 1], [0, 1, 0]].
    """
    y = np.asarray(y).ravel().astype(int)
    if n_classes is None:
        n_classes = int(y.max()) + 1
    if n_classes < 1:
        raise ValueError("n_classes must be positive")
    if np.any(y < 0) or np.any(y >= n_classes):
        raise ValueError(f"Labels must lie in [0, {n_classes - 1}]")
    encoded = np.zeros((y.shape[0], n_classes), dtype=float)
    encoded[np.arange(y.shape[0]), y] = 1.0
    return encoded


def confusion_matrix(y_true, y_pred, labels=None) -> np.ndarray:
    """Count predictions by (true class, predicted class).

    ``cm[i, j]`` is the number of samples whose true class is
    ``labels[i]`` and whose predicted class is ``labels[j]``.
    """
    y_true, y_pred = _as_labels(y_true, y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels)
    index = {label: i for i, label in enumerate(labels.tolist())}

    unknown = (set(np.unique(y_true).tolist()) | set(np.unique(y_pred).tolist())) - set(
        labels.tolist()
    )
    if unknown:
        raise ValueError(f"Found labels not listed in `labels`: {sorted(unknown)}")

    cm = np.zeros((labels.shape[0], labels.shape[0]), dtype=int)
    for true_label, pred_label in zip(y_true, y_pred):
        cm[index[true_label], index[pred_label]] += 1
    return cm


def precision_recall_f1(y_true, y_pred, labels=None) -> pd.DataFrame:
    """Per-class precision, recall, F1-score and support.

    precision = TP / (TP + FP)
    recall    = TP / (TP + FN)
    F1        = 2 * precision * recall / (precision + recall)

    A zero denominator is reported as 0.0 rather than raising or using
    NaN; this keeps the table readable for classes that are never
    predicted (or never present).
    """
    y_true, y_pred = _as_labels(y_true, y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))

    rows = []
    for label in np.asarray(labels):
        true_positive = np.sum((y_true == label) & (y_pred == label))
        false_positive = np.sum((y_true != label) & (y_pred == label))
        false_negative = np.sum((y_true == label) & (y_pred != label))
        support = np.sum(y_true == label)

        precision = (
            true_positive / (true_positive + false_positive)
            if (true_positive + false_positive) > 0
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if (true_positive + false_negative) > 0
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        rows.append(
            {
                "class": label,
                "precision": float(precision),
                "recall": float(recall),
                "f1_score": float(f1),
                "support": int(support),
            }
        )

    return pd.DataFrame(rows).set_index("class")


def classification_report(y_true, y_pred, labels=None) -> pd.DataFrame:
    """Return the per-class table plus macro and weighted averages."""
    table = precision_recall_f1(y_true, y_pred, labels=labels)
    support = table["support"].to_numpy(dtype=float)
    total = support.sum()

    macro = {
        "precision": table["precision"].mean(),
        "recall": table["recall"].mean(),
        "f1_score": table["f1_score"].mean(),
        "support": int(total),
    }
    weighted = {
        "precision": float(np.average(table["precision"], weights=support)),
        "recall": float(np.average(table["recall"], weights=support)),
        "f1_score": float(np.average(table["f1_score"], weights=support)),
        "support": int(total),
    }

    averages = pd.DataFrame(
        [macro, weighted], index=["macro_avg", "weighted_avg"]
    )
    return pd.concat([table, averages])
