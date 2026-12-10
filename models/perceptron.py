"""A binary perceptron implemented from scratch with NumPy.

The model follows the classic Rosenblatt perceptron:

    z     = w . x + b
    y_hat = 1 if z >= 0 else 0
    update: w <- w + learning_rate * (y - y_hat) * x
            b <- b + learning_rate * (y - y_hat)

Labels must be 0 or 1. The rule only updates the weights when the
prediction is wrong, so a correctly classified point leaves the model
unchanged.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


class Perceptron:
    """Binary linear classifier trained with the perceptron learning rule.

    Parameters
    ----------
    learning_rate:
        Step size used by the update rule. Must be positive.
    n_epochs:
        Maximum number of passes over the training data.
    random_state:
        Seed for the per-epoch shuffling, making runs reproducible.
    shuffle:
        If True, visit the training samples in a different random order
        each epoch.

    Attributes
    ----------
    weights : ndarray of shape (n_features,)
        Weight vector, initialised to zeros by ``fit``.
    bias : float
        Bias term, initialised to zero by ``fit``.
    history : dict
        Per-epoch ``errors`` (number of mistakes) and ``accuracy``.
    n_iter_ : int
        Number of epochs actually run. This can be smaller than
        ``n_epochs`` when the data are perfectly classified early.
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        n_epochs: int = 100,
        random_state: int | None = 0,
        shuffle: bool = True,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if n_epochs < 1:
            raise ValueError("n_epochs must be at least 1")

        self.learning_rate = float(learning_rate)
        self.n_epochs = int(n_epochs)
        self.random_state = random_state
        self.shuffle = bool(shuffle)

        self.weights: np.ndarray | None = None
        self.bias: float | None = None
        self.history: dict[str, list[float]] = {
            "epoch": [],
            "errors": [],
            "accuracy": [],
        }
        self.n_iter_ = 0

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _check_X(X: Iterable) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_samples, n_features); got {X.shape}")
        if X.shape[0] == 0:
            raise ValueError("X must contain at least one sample")
        return X

    @staticmethod
    def _check_y(y: Iterable, n_samples: int) -> np.ndarray:
        y = np.asarray(y).ravel()
        if y.shape[0] != n_samples:
            raise ValueError(
                f"X and y have different lengths: {n_samples} vs {y.shape[0]}"
            )
        unique = np.unique(y)
        if not np.all(np.isin(unique, (0, 1))):
            raise ValueError(
                "This perceptron expects binary labels 0/1; "
                f"found labels {unique.tolist()}"
            )
        return y.astype(int)

    def _check_fitted(self) -> None:
        if self.weights is None or self.bias is None:
            raise RuntimeError("The model is not fitted yet. Call fit() first.")

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------
    def decision_function(self, X: Iterable) -> np.ndarray:
        """Return the raw linear score z = X @ w + b for each sample."""
        self._check_fitted()
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.weights.shape[0]:
            raise ValueError(
                f"Expected {self.weights.shape[0]} features, got {X.shape[1]}"
            )
        return X @ self.weights + self.bias

    def predict(self, X: Iterable) -> np.ndarray:
        """Return class labels 0/1 using the step activation."""
        scores = self.decision_function(X)
        return (scores >= 0).astype(int)

    def score(self, X: Iterable, y: Iterable) -> float:
        """Return classification accuracy."""
        y = np.asarray(y).ravel()
        return float(np.mean(self.predict(X) == y))

    def update(self, x: Iterable, y: int) -> int:
        """Apply one perceptron update and return the error (y - y_hat).

        This method is public so the learning rule can be tested on a
        single hand-calculated example in the notebook.
        """
        self._check_fitted()
        x = np.asarray(x, dtype=float).ravel()
        y = int(y)
        if x.shape[0] != self.weights.shape[0]:
            raise ValueError(
                f"Expected {self.weights.shape[0]} features, got {x.shape[0]}"
            )
        if y not in (0, 1):
            raise ValueError("y must be 0 or 1")

        y_hat = int(self.decision_function(x)[0] >= 0)
        error = y - y_hat
        if error != 0:
            self.weights = self.weights + self.learning_rate * error * x
            self.bias = float(self.bias + self.learning_rate * error)
        return error

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, X: Iterable, y: Iterable, verbose: bool = False) -> "Perceptron":
        """Train the perceptron with the classic sample-by-sample rule.

        The perceptron convergence theorem guarantees that this procedure
        finds a separating hyperplane in a finite number of updates *if*
        the data are linearly separable. If they are not, the weights keep
        changing and the mistake count generally does not reach zero.
        """
        X = self._check_X(X)
        y = self._check_y(y, X.shape[0])

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features, dtype=float)
        self.bias = 0.0
        self.history = {"epoch": [], "errors": [], "accuracy": []}
        self.n_iter_ = 0

        rng = np.random.default_rng(self.random_state)

        for epoch in range(1, self.n_epochs + 1):
            order = rng.permutation(n_samples) if self.shuffle else np.arange(n_samples)
            mistakes = 0
            for i in order:
                mistakes += abs(self.update(X[i], y[i]))

            accuracy = self.score(X, y)
            self.history["epoch"].append(epoch)
            self.history["errors"].append(mistakes)
            self.history["accuracy"].append(accuracy)
            self.n_iter_ = epoch

            if verbose:
                print(
                    f"epoch {epoch:3d} | mistakes {mistakes:4d} | "
                    f"accuracy {accuracy:.3f}"
                )

            # Perfect classification means the update rule made no changes
            # during this pass, so there is nothing left to learn.
            if mistakes == 0:
                break

        return self

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Save weights, bias and hyper-parameters to a compressed .npz file."""
        self._check_fitted()
        np.savez_compressed(
            path,
            weights=self.weights,
            bias=np.array(self.bias),
            learning_rate=np.array(self.learning_rate),
            n_epochs=np.array(self.n_epochs),
            random_state=np.array(-1 if self.random_state is None else self.random_state),
            shuffle=np.array(self.shuffle),
        )

    @classmethod
    def load(cls, path: str) -> "Perceptron":
        """Load a model saved with :meth:`save`."""
        with np.load(path) as data:
            seed = int(data["random_state"])
            model = cls(
                learning_rate=float(data["learning_rate"]),
                n_epochs=int(data["n_epochs"]),
                random_state=None if seed == -1 else seed,
                shuffle=bool(data["shuffle"]),
            )
            model.weights = np.asarray(data["weights"], dtype=float)
            model.bias = float(data["bias"])
        return model
