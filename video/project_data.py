"""Values and models taken from the Pentagon repository.

Nothing in this module hard-codes a metric that the repository does not
produce.  The small perceptron experiments are re-run with the same
seeds, and the recorded per-epoch weights are asserted against the
project's own ``Perceptron.fit`` before they are used by the animation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.mlp import MLP  # noqa: E402
from models.perceptron import Perceptron  # noqa: E402
from utils.data_loader import (  # noqa: E402
    make_and_dataset,
    make_linearly_separable,
    make_xor_dataset,
)

SEED = 42


def _record_training(
    X, y, learning_rate, n_epochs, seed=SEED, trace_first_epoch=False
):
    """Replay ``Perceptron.fit`` and keep the weights after every epoch.

    The replay calls the project's public ``update`` method, so the
    arithmetic is the implementation's, not a copy.  The final state is
    checked against a normal ``fit`` call.  When ``trace_first_epoch`` is
    true, a snapshot after every sample-wise update in the first epoch is
    retained so the animation can show the boundary moving.
    """
    model = Perceptron(
        learning_rate=learning_rate,
        n_epochs=n_epochs,
        random_state=seed,
    )
    model.weights = np.zeros(X.shape[1], dtype=float)
    model.bias = 0.0

    rng = np.random.default_rng(seed)
    states = []
    mistakes = []
    sample_trace = []
    for epoch_index in range(n_epochs):
        order = rng.permutation(len(y))
        epoch_mistakes = 0
        for step, index in enumerate(order, start=1):
            epoch_mistakes += abs(model.update(X[index], int(y[index])))
            if trace_first_epoch and epoch_index == 0:
                sample_trace.append(
                    (
                        model.weights.copy(),
                        float(model.bias),
                        step,
                        int(index),
                        epoch_mistakes,
                    )
                )
        states.append((model.weights.copy(), float(model.bias)))
        mistakes.append(epoch_mistakes)
        if epoch_mistakes == 0:
            break

    reference = Perceptron(
        learning_rate=learning_rate,
        n_epochs=n_epochs,
        random_state=seed,
    ).fit(X, y)

    assert len(states) == reference.n_iter_
    assert mistakes == reference.history["errors"]
    assert np.allclose(model.weights, reference.weights)
    assert np.isclose(model.bias, reference.bias)

    return {
        "states": states,
        "mistakes": mistakes,
        "sample_trace": sample_trace,
        "model": reference,
        "n_iter": reference.n_iter_,
        "accuracy": reference.score(X, y),
    }


def load_perceptron_experiments():
    """Return the three original assignment experiments."""
    X_and, y_and = make_and_dataset()
    and_result = _record_training(X_and, y_and, learning_rate=0.5, n_epochs=100)

    X_lin, y_lin = make_linearly_separable(
        n_samples=300, margin=0.4, random_state=SEED
    )
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(y_lin))
    train_idx, test_idx = order[:240], order[240:]
    X_train, y_train = X_lin[train_idx], y_lin[train_idx]
    X_test, y_test = X_lin[test_idx], y_lin[test_idx]
    linear_result = _record_training(
        X_train,
        y_train,
        learning_rate=0.1,
        n_epochs=100,
        trace_first_epoch=True,
    )
    linear_result.update(
        {
            "X_all": X_lin,
            "y_all": y_lin,
            "X_train": X_train,
            "y_train": y_train,
            "X_test": X_test,
            "y_test": y_test,
            "train_accuracy": linear_result["model"].score(X_train, y_train),
            "test_accuracy": linear_result["model"].score(X_test, y_test),
        }
    )

    X_xor, y_xor = make_xor_dataset()
    xor_result = _record_training(X_xor, y_xor, learning_rate=0.1, n_epochs=200)

    return {
        "and": {
            "X": X_and,
            "y": y_and,
            **and_result,
        },
        "linear": linear_result,
        "xor": {
            "X": X_xor,
            "y": y_xor,
            **xor_result,
        },
    }


def manual_example():
    """The hand-worked update used in notebook 01 and the README."""
    x = np.array([2.0, 3.0])
    w_before = np.array([-0.2, 0.1])
    b_before = -0.5
    eta = 0.1
    y = 1

    z = float(w_before @ x + b_before)
    y_hat = int(z >= 0)
    error = y - y_hat
    w_after = w_before + eta * error * x
    b_after = b_before + eta * error
    z_after = float(w_after @ x + b_after)

    # Verify against the implementation used in the repository.
    model = Perceptron(learning_rate=eta)
    model.weights = w_before.copy()
    model.bias = b_before
    returned_error = model.update(x, y)
    assert returned_error == error
    assert np.allclose(model.weights, w_after)
    assert np.isclose(model.bias, b_after)
    assert np.isclose(z, -0.6)
    assert y_hat == 0
    assert np.isclose(z_after, 0.8)

    return {
        "x": x,
        "w_before": w_before,
        "b_before": b_before,
        "eta": eta,
        "y": y,
        "z": z,
        "y_hat": y_hat,
        "error": error,
        "w_after": w_after,
        "b_after": b_after,
        "z_after": z_after,
    }


def load_xor_mlp():
    """Train the notebook's XOR MLP and verify its reported results."""
    X, y = make_xor_dataset()
    model = MLP(
        hidden_layers=(8, 8),
        n_classes=2,
        learning_rate=0.5,
        batch_size=4,
        n_epochs=2000,
        random_state=SEED,
    ).fit(X, y)

    probabilities = model.predict_proba(X)
    result = {
        "model": model,
        "X": X,
        "y": y,
        "probabilities": probabilities,
        "accuracy": model.score(X, y),
        "loss": model.history["loss"][-1],
        "predictions": model.predict(X),
        "n_parameters": sum(
            W.size + b.size for W, b in zip(model.weights, model.biases)
        ),
    }
    assert result["accuracy"] == 1.0
    assert np.array_equal(result["predictions"], [0, 1, 1, 0])
    assert result["n_parameters"] == 114
    assert result["loss"] < 1e-3
    return result


def xor_boundary_paths(model, xlim=(-0.25, 1.25), ylim=(-0.25, 1.25), n=220):
    """Extract p(class 1) = 0.5 contours from the real XOR MLP."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = np.linspace(*xlim, n)
    ys = np.linspace(*ylim, n)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    values = model.predict_proba(grid)[:, 1].reshape(n, n)

    figure = plt.figure()
    contours = plt.contour(xx, yy, values, levels=[0.5])
    paths = [segment for segment in contours.allsegs[0] if len(segment) > 8]
    plt.close(figure)
    return paths


if __name__ == "__main__":
    experiments = load_perceptron_experiments()
    for name in ("and", "linear", "xor"):
        result = experiments[name]
        print(
            name,
            "accuracy", result.get("accuracy"),
            "epochs", result["n_iter"],
            "final w", result["model"].weights,
            "b", result["model"].bias,
        )
    print("manual", manual_example())
    mlp = load_xor_mlp()
    print("xor mlp", mlp["accuracy"], mlp["loss"], mlp["n_parameters"])
