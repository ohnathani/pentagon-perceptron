"""Matplotlib helpers used by the notebooks.

Every function returns a Matplotlib object so the notebooks can display
it and also save it with :func:`save_figure`. Plotting code lives here
instead of being copied between notebooks.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

CLASS_COLORS = {0: "#3A6EA5", 1: "#D1495B"}
CLASS_NAMES = {0: "class 0", 1: "class 1"}


def save_figure(fig, filename: str, figures_dir: Path | str = FIGURES_DIR) -> Path:
    """Save a figure and return its path (creating the folder if needed)."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


# ----------------------------------------------------------------------
# Perceptron experiments
# ----------------------------------------------------------------------
def plot_decision_boundary(
    model,
    X,
    y,
    ax=None,
    title: str = "Decision boundary",
    resolution: int = 400,
    padding: float = 0.5,
    show_line: bool = True,
):
    """Shade the two predicted regions and scatter the labelled points.

    ``model`` only needs a ``predict`` method, so the same helper works
    for both the Perceptron and the MLP.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("Decision-boundary plots require exactly two features")
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    x_min, x_max = X[:, 0].min() - padding, X[:, 0].max() + padding
    y_min, y_max = X[:, 1].min() - padding, X[:, 1].max() + padding
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(grid).reshape(xx.shape)

    ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5], colors=["#DCE6F2", "#F6D9DC"])
    ax.contour(xx, yy, Z, levels=[0.5], colors="black", linewidths=0.8, alpha=0.5)

    for label in (0, 1):
        mask = y == label
        if np.any(mask):
            ax.scatter(
                X[mask, 0],
                X[mask, 1],
                c=CLASS_COLORS[label],
                edgecolor="black",
                linewidth=0.5,
                s=70,
                label=CLASS_NAMES[label],
                zorder=3,
            )

    # Draw the exact boundary w1*x1 + w2*x2 + b = 0 for a fitted
    # two-input perceptron, if the model exposes its weights.
    weights = getattr(model, "weights", None)
    if show_line and isinstance(weights, np.ndarray) and weights.size == 2:
        w1, w2 = np.asarray(weights, dtype=float)
        b = float(model.bias)
        xs = np.linspace(x_min, x_max, 200)
        if abs(w2) > 1e-12:
            ax.plot(xs, -(w1 * xs + b) / w2, "k--", linewidth=1.2, label="w.x + b = 0")
        elif abs(w1) > 1e-12:
            ax.axvline(-b / w1, color="black", linestyle="--", linewidth=1.2)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.2)
    return ax


def plot_perceptron_history(history, title: str = "Perceptron training"):
    """Plot mistakes and training accuracy for each epoch."""
    epochs = history["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, history["errors"], color=CLASS_COLORS[1], linewidth=1.5)
    axes[0].set_title("Mistakes per epoch")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("wrong predictions")

    axes[1].plot(epochs, history["accuracy"], color=CLASS_COLORS[0], linewidth=1.5)
    axes[1].set_title("Training accuracy per epoch")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_ylim(0.0, 1.05)

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_decision_scores(scores, y, threshold: float = 0.0, title: str = "Decision scores"):
    """Histogram the raw scores z = w.x + b for each true class."""
    scores = np.asarray(scores).ravel()
    y = np.asarray(y).ravel()
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(scores.min(), scores.max(), 60)
    for label in (0, 1):
        ax.hist(
            scores[y == label],
            bins=bins,
            alpha=0.6,
            color=CLASS_COLORS[label],
            label=CLASS_NAMES[label],
        )
    ax.axvline(threshold, color="black", linestyle="--", label=f"threshold = {threshold}")
    ax.set_xlabel("score z = w.x + b")
    ax.set_ylabel("count")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.2)
    return fig


# ----------------------------------------------------------------------
# Multilayer perceptron experiments
# ----------------------------------------------------------------------
def plot_mlp_history(history, title: str = "MLP training"):
    """Plot loss and accuracy curves, including validation curves."""
    epochs = np.arange(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["loss"], color=CLASS_COLORS[0], label="train")
    if "val_loss" in history and np.any(np.isfinite(history["val_loss"])):
        axes[0].plot(epochs, history["val_loss"], color=CLASS_COLORS[1], label="validation")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy loss")
    axes[0].set_title("Loss")

    axes[1].plot(epochs, history["accuracy"], color=CLASS_COLORS[0], label="train")
    if "val_accuracy" in history and np.any(np.isfinite(history["val_accuracy"])):
        axes[1].plot(epochs, history["val_accuracy"], color=CLASS_COLORS[1], label="validation")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Accuracy")
    axes[1].set_ylim(0.0, 1.05)

    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_network_architecture(
    layer_sizes,
    ax=None,
    title: str = "Network architecture",
    max_nodes: int = 10,
    figsize=(10, 6),
):
    """Draw a compact all-to-all diagram of a fully connected network.

    Large layers (for example 784 inputs) are represented with at most
    ``max_nodes`` circles plus a label giving the true width. Drawing 784
    circles would be unreadable and slow.
    """
    layer_sizes = list(layer_sizes)
    if len(layer_sizes) < 2:
        raise ValueError("A network needs at least an input and an output layer")
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    n_layers = len(layer_sizes)
    x_positions = np.linspace(0.08, 0.92, n_layers)

    positions = []
    for size in layer_sizes:
        shown = min(size, max_nodes)
        y_positions = np.linspace(0.5 - 0.035 * (shown - 1), 0.5 + 0.035 * (shown - 1), shown)
        positions.append(y_positions)

    for layer in range(n_layers - 1):
        for y1 in positions[layer]:
            for y2 in positions[layer + 1]:
                ax.plot(
                    [x_positions[layer], x_positions[layer + 1]],
                    [y1, y2],
                    color="#9AA5B1",
                    linewidth=0.35,
                    alpha=0.35,
                    zorder=1,
                )

    node_colors = ["#3A6EA5"] + ["#4C9F70"] * (n_layers - 2) + ["#D1495B"]
    for layer, size in enumerate(layer_sizes):
        for y in positions[layer]:
            ax.scatter(
                [x_positions[layer]],
                [y],
                s=110,
                color=node_colors[layer],
                edgecolor="black",
                linewidth=0.5,
                zorder=2,
            )
        label = f"{size}"
        if size > max_nodes:
            label = f"{size}\n({max_nodes} shown)"
        ax.text(
            x_positions[layer],
            positions[layer].min() - 0.06,
            label,
            ha="center",
            va="top",
            fontsize=9,
        )

    names = ["Input"] + [f"Hidden {i}" for i in range(1, n_layers - 1)] + ["Output"]
    for x, name in zip(x_positions, names):
        ax.text(x, 0.96, name, ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title)
    return ax


def plot_confusion_matrix(
    cm,
    class_names=None,
    normalize: bool = False,
    ax=None,
    title: str = "Confusion matrix",
    cmap: str = "Blues",
):
    """Draw a confusion matrix with counts (or row-normalised rates)."""
    cm = np.asarray(cm, dtype=float if normalize else int)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError("Confusion matrix must be square")
    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    display = cm.astype(float)
    if normalize:
        row_sums = display.sum(axis=1, keepdims=True)
        display = np.divide(display, row_sums, out=np.zeros_like(display), where=row_sums != 0)

    image = ax.imshow(display, cmap=cmap)
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(cm.shape[1]))
    ax.set_yticks(np.arange(cm.shape[0]))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    threshold = display.max() / 2.0 if display.size else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text = f"{display[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if display[i, j] > threshold else "black",
                fontsize=8,
            )

    ax.set_xticks(np.arange(-0.5, cm.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, cm.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    return ax


# ----------------------------------------------------------------------
# MNIST image helpers
# ----------------------------------------------------------------------
def _as_image_stack(images) -> np.ndarray:
    images = np.asarray(images)
    if images.ndim == 2 and images.shape[1] == IMAGE_PIXELS:
        images = images.reshape(-1, IMAGE_HEIGHT, IMAGE_WIDTH)
    if images.ndim != 3:
        raise ValueError("images must be (n, 28, 28) or (n, 784)")
    return images


IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_PIXELS = 28, 28, 784


def plot_mnist_samples(
    images,
    labels=None,
    predictions=None,
    n: int = 10,
    cols: int = 5,
    title: str = "MNIST samples",
    figsize=(12, 5),
):
    """Show images with optional true/predicted labels."""
    images = _as_image_stack(images)
    n = min(n, images.shape[0])
    if n < 1:
        raise ValueError("At least one image is required")
    cols = min(cols, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()

    for i in range(n):
        ax = axes[i]
        ax.imshow(images[i], cmap="gray", vmin=0, vmax=255 if images[i].max() > 1 else 1)
        ax.axis("off")

        parts = []
        if labels is not None:
            parts.append(f"true {np.asarray(labels).ravel()[i]}")
        if predictions is not None:
            predicted = np.asarray(predictions).ravel()[i]
            parts.append(f"pred {predicted}")
            if labels is not None:
                correct = predicted == np.asarray(labels).ravel()[i]
                ax.set_title(
                    "\n".join(parts),
                    fontsize=9,
                    color="#1B7F3A" if correct else "#B3202E",
                )
                continue
        if parts:
            ax.set_title("\n".join(parts), fontsize=9)

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_weight_image(weights, image_shape=(28, 28), title: str = "Weight image", ax=None):
    """Show a 784-dimensional weight vector as a signed 28x28 heatmap."""
    weights = np.asarray(weights).ravel()
    if weights.size != image_shape[0] * image_shape[1]:
        raise ValueError(f"Expected {image_shape[0] * image_shape[1]} weights, got {weights.size}")
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4.5))
    limit = float(np.abs(weights).max()) or 1.0
    image = ax.imshow(
        weights.reshape(image_shape),
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
    )
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.axis("off")
    ax.set_title(title)
    return ax


def plot_first_layer_weights(
    weights,
    n: int = 10,
    image_shape=(28, 28),
    title: str = "First-layer weights",
    sort_by_norm: bool = True,
    per_filter_scale: bool = True,
):
    """Show selected hidden units of the first layer as 28x28 filters.

    ``weights`` is expected to have shape (input_dim, n_hidden), matching
    the MLP implementation. Each column is the incoming weight vector of
    one hidden neuron.

    When ``per_filter_scale`` is True each filter uses its own symmetric
    colour range. Fully connected filters often have very different
    magnitudes; a shared scale can make the smaller ones look blank. The
    trade-off is that colours are no longer comparable between panels.
    """
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 2:
        raise ValueError("weights must be 2-D")
    if weights.shape[0] != image_shape[0] * image_shape[1] and weights.shape[1] == (
        image_shape[0] * image_shape[1]
    ):
        weights = weights.T
    if weights.shape[0] != image_shape[0] * image_shape[1]:
        raise ValueError(
            f"One dimension must equal {image_shape[0] * image_shape[1]} (28x28)"
        )

    n_units = weights.shape[1]
    order = np.arange(n_units)
    if sort_by_norm:
        order = np.argsort(-np.linalg.norm(weights, axis=0))
    n = min(n, n_units)
    selected = order[:n]

    cols = min(5, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.atleast_1d(axes).ravel()

    global_limit = float(np.abs(weights).max()) or 1.0
    for ax, unit in zip(axes, selected):
        image = weights[:, unit].reshape(image_shape)
        if per_filter_scale:
            limit = float(np.abs(image).max()) or 1.0
        else:
            limit = global_limit
        ax.imshow(image, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.axis("off")
        ax.set_title(f"unit {unit}\n||w||={np.linalg.norm(weights[:, unit]):.2f}", fontsize=9)

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    return fig
