"""A fully connected multilayer perceptron implemented from scratch.

Architecture
------------
    input -> [Linear -> ReLU] * (L - 1) -> Linear -> Softmax

Training uses mini-batch stochastic gradient descent on the categorical
cross-entropy loss. The backward pass relies on the well-known shortcut
that, for softmax followed by cross-entropy,

    dL/dz_output = (softmax(z) - one_hot(y)) / batch_size,

so the output gradient is simply the prediction error.
"""

from __future__ import annotations

import json
from typing import Iterable, Sequence

import numpy as np

from utils.metrics import one_hot


class MLP:
    """Fully connected neural network trained with backpropagation.

    Parameters
    ----------
    hidden_layers:
        Widths of the hidden layers, e.g. ``(128, 64)``.
    n_classes:
        Number of output classes. For XOR use 2; for MNIST use 10.
    learning_rate:
        SGD step size.
    batch_size:
        Number of samples per gradient update.
    n_epochs:
        Number of passes over the training set.
    random_state:
        Seed for weight initialisation and batch shuffling.
    verbose:
        Print one line of metrics per epoch.

    Attributes
    ----------
    weights : list of ndarray
        ``weights[l]`` has shape (fan_in, fan_out) for layer ``l``.
    biases : list of ndarray
        ``biases[l]`` has shape (fan_out,).
    history : dict
        Training and optional validation loss/accuracy per epoch.
    """

    def __init__(
        self,
        hidden_layers: Sequence[int] = (128, 64),
        n_classes: int = 10,
        learning_rate: float = 0.1,
        batch_size: int = 64,
        n_epochs: int = 20,
        random_state: int | None = 0,
        verbose: bool = False,
    ) -> None:
        self.hidden_layers = tuple(int(width) for width in hidden_layers)
        if any(width < 1 for width in self.hidden_layers):
            raise ValueError("Every hidden layer must have at least one unit")
        if n_classes < 2:
            raise ValueError("n_classes must be at least 2")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if n_epochs < 1:
            raise ValueError("n_epochs must be at least 1")

        self.n_classes = int(n_classes)
        self.learning_rate = float(learning_rate)
        self.batch_size = int(batch_size)
        self.n_epochs = int(n_epochs)
        self.random_state = random_state
        self.verbose = bool(verbose)

        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self.history: dict[str, list[float]] = {
            "loss": [],
            "accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
        }
        self.n_features_in_: int | None = None
        self.is_fitted_ = False

    # ------------------------------------------------------------------
    # Validation and initialisation
    # ------------------------------------------------------------------
    @staticmethod
    def _check_X(X: Iterable) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_samples, n_features); got {X.shape}")
        if X.shape[0] == 0:
            raise ValueError("X must contain at least one sample")
        return X

    def _check_y(self, y: Iterable, n_samples: int) -> np.ndarray:
        raw = np.asarray(y).ravel()
        if raw.shape[0] != n_samples:
            raise ValueError(
                f"X and y have different lengths: {n_samples} vs {raw.shape[0]}"
            )
        try:
            y = raw.astype(int)
        except (TypeError, ValueError) as exc:
            raise ValueError("Labels must be integers") from exc
        if not np.all(raw == y):
            raise ValueError("Labels must be integers")
        if y.min() < 0 or y.max() >= self.n_classes:
            raise ValueError(
                f"Labels must lie in [0, {self.n_classes - 1}]; "
                f"found [{y.min()}, {y.max()}]"
            )
        return y

    @property
    def layer_sizes(self) -> list[int]:
        """Return [input, hidden..., output]; valid only after fitting."""
        if self.n_features_in_ is None:
            raise RuntimeError("Layer sizes are known only after fit()")
        return [self.n_features_in_, *self.hidden_layers, self.n_classes]

    def _initialize(self, n_features: int, rng: np.random.Generator) -> None:
        """He initialisation: weights ~ N(0, sqrt(2 / fan_in))."""
        sizes = [n_features, *self.hidden_layers, self.n_classes]
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            scale = np.sqrt(2.0 / fan_in)
            self.weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out, dtype=float))
        self.n_features_in_ = n_features

    # ------------------------------------------------------------------
    # Activations and loss
    # ------------------------------------------------------------------
    @staticmethod
    def _relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(z, 0.0)

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        # Subtracting the row maximum does not change the softmax values,
        # but prevents exp() from overflowing on large logits.
        shifted = z - z.max(axis=1, keepdims=True)
        exped = np.exp(shifted)
        return exped / exped.sum(axis=1, keepdims=True)

    @staticmethod
    def _cross_entropy_from_logits(logits: np.ndarray, y_one_hot: np.ndarray) -> float:
        """Categorical cross-entropy computed directly from logits.

        Using the log-sum-exp form avoids taking log(0) and avoids the
        small gradient bias that a hand-added epsilon inside log(p)
        would introduce when a probability is very close to zero.
        """
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_sum_exp = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        log_probabilities = shifted - log_sum_exp
        return float(
            -np.mean(np.sum(y_one_hot * log_probabilities, axis=1))
        )

    # ------------------------------------------------------------------
    # Forward and backward passes
    # ------------------------------------------------------------------
    def _forward(self, X: np.ndarray):
        """Return output probabilities and the caches needed by backprop."""
        activations = [X]
        pre_activations = []
        a = X
        last_layer = len(self.weights) - 1

        for layer, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ W + b
            pre_activations.append(z)
            a = self._softmax(z) if layer == last_layer else self._relu(z)
            activations.append(a)

        return a, activations, pre_activations

    def _backward(self, activations, pre_activations, y_one_hot):
        """Return gradients for every weight matrix and bias vector."""
        grad_weights = [None] * len(self.weights)
        grad_biases = [None] * len(self.weights)

        # Softmax + cross-entropy shortcut: dL/dz = prediction - target.
        delta = (activations[-1] - y_one_hot) / y_one_hot.shape[0]

        for layer in range(len(self.weights) - 1, -1, -1):
            grad_weights[layer] = activations[layer].T @ delta
            grad_biases[layer] = delta.sum(axis=0)

            if layer > 0:
                # ReLU derivative: 1 where the pre-activation was > 0, else 0.
                delta = (delta @ self.weights[layer].T) * (
                    pre_activations[layer - 1] > 0
                )

        return grad_weights, grad_biases

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def _check_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError("The model is not fitted yet. Call fit() first.")

    def predict_proba(self, X: Iterable) -> np.ndarray:
        """Return class probabilities with shape (n_samples, n_classes)."""
        self._check_fitted()
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X.shape[1]}"
            )
        probabilities, _, _ = self._forward(X)
        return probabilities

    def predict(self, X: Iterable) -> np.ndarray:
        """Return the most probable class for each sample."""
        return np.argmax(self.predict_proba(X), axis=1)

    def score(self, X: Iterable, y: Iterable) -> float:
        """Return classification accuracy."""
        y = np.asarray(y).ravel()
        return float(np.mean(self.predict(X) == y))

    def _loss_and_accuracy(self, X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        probabilities, _, pre_activations = self._forward(X)
        loss = self._cross_entropy_from_logits(
            pre_activations[-1], one_hot(y, self.n_classes)
        )
        accuracy = float(np.mean(np.argmax(probabilities, axis=1) == y))
        return loss, accuracy

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(
        self,
        X: Iterable,
        y: Iterable,
        validation_data: tuple[Iterable, Iterable] | None = None,
    ) -> "MLP":
        """Train with mini-batch gradient descent and backpropagation.

        ``validation_data=(X_val, y_val)`` is optional; when supplied,
        validation loss and accuracy are recorded after every epoch.
        """
        X = self._check_X(X)
        y = self._check_y(y, X.shape[0])

        if validation_data is not None:
            X_val = self._check_X(validation_data[0])
            y_val = self._check_y(validation_data[1], X_val.shape[0])
            if X_val.shape[1] != X.shape[1]:
                raise ValueError("Validation and training features disagree")
        else:
            X_val, y_val = None, None

        if not self.weights:
            self._initialize(X.shape[1], np.random.default_rng(self.random_state))
        elif X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Model expects {self.n_features_in_} features, got {X.shape[1]}"
            )

        self.history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
        y_one_hot = one_hot(y, self.n_classes)
        rng = np.random.default_rng(self.random_state)
        n_samples = X.shape[0]

        for epoch in range(1, self.n_epochs + 1):
            order = rng.permutation(n_samples)
            total_loss = 0.0
            total_correct = 0

            for start in range(0, n_samples, self.batch_size):
                batch_indices = order[start : start + self.batch_size]
                X_batch = X[batch_indices]
                y_batch_one_hot = y_one_hot[batch_indices]
                y_batch = y[batch_indices]

                probabilities, activations, pre_activations = self._forward(X_batch)

                # Record metrics from the predictions *before* this update.
                total_loss += self._cross_entropy_from_logits(
                    pre_activations[-1], y_batch_one_hot
                ) * len(batch_indices)
                total_correct += int(
                    np.sum(np.argmax(probabilities, axis=1) == y_batch)
                )

                grad_weights, grad_biases = self._backward(
                    activations, pre_activations, y_batch_one_hot
                )
                for layer in range(len(self.weights)):
                    self.weights[layer] -= self.learning_rate * grad_weights[layer]
                    self.biases[layer] -= self.learning_rate * grad_biases[layer]

            train_loss = total_loss / n_samples
            train_accuracy = total_correct / n_samples
            self.history["loss"].append(train_loss)
            self.history["accuracy"].append(train_accuracy)

            if X_val is not None:
                val_loss, val_accuracy = self._loss_and_accuracy(X_val, y_val)
                self.history["val_loss"].append(val_loss)
                self.history["val_accuracy"].append(val_accuracy)
            else:
                self.history["val_loss"].append(np.nan)
                self.history["val_accuracy"].append(np.nan)

            if self.verbose:
                message = (
                    f"epoch {epoch:3d} | loss {train_loss:.4f} | "
                    f"accuracy {train_accuracy:.4f}"
                )
                if X_val is not None:
                    message += f" | val_loss {val_loss:.4f} | val_accuracy {val_accuracy:.4f}"
                print(message)

        self.is_fitted_ = True
        return self

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Save the architecture, hyper-parameters and parameter arrays."""
        self._check_fitted()
        config = {
            "hidden_layers": list(self.hidden_layers),
            "n_classes": self.n_classes,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "n_epochs": self.n_epochs,
            "random_state": self.random_state,
            "n_features_in": self.n_features_in_,
        }
        arrays = {f"W{layer}": W for layer, W in enumerate(self.weights)}
        arrays.update({f"b{layer}": b for layer, b in enumerate(self.biases)})
        np.savez_compressed(
            path,
            config=np.array(json.dumps(config)),
            **arrays,
        )

    @classmethod
    def load(cls, path: str) -> "MLP":
        """Load a model saved with :meth:`save`."""
        with np.load(path, allow_pickle=False) as data:
            config = json.loads(str(data["config"]))
            model = cls(
                hidden_layers=tuple(config["hidden_layers"]),
                n_classes=int(config["n_classes"]),
                learning_rate=float(config["learning_rate"]),
                batch_size=int(config["batch_size"]),
                n_epochs=int(config["n_epochs"]),
                random_state=config["random_state"],
            )
            n_layers = len(config["hidden_layers"]) + 1
            model.weights = [
                np.asarray(data[f"W{layer}"], dtype=float) for layer in range(n_layers)
            ]
            model.biases = [
                np.asarray(data[f"b{layer}"], dtype=float) for layer in range(n_layers)
            ]
            model.n_features_in_ = int(config["n_features_in"])
            model.is_fitted_ = True
        return model
