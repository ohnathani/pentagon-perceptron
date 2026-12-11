"""Finite-difference checks for the MLP backward pass.

The analytic gradients returned by ``MLP._backward`` are compared with
central finite differences of the cross-entropy loss. The check is run for
a linear model (no hidden layer), one hidden layer, and two hidden layers.
"""

import unittest

import numpy as np

from models.mlp import MLP
from utils.metrics import one_hot


def _loss(model, X, y):
    """Cross-entropy of the current parameters, computed from the logits."""
    _, _, pre_activations = model._forward(X)
    return model._cross_entropy_from_logits(
        pre_activations[-1], one_hot(y, model.n_classes)
    )


def _max_relative_error(model, X, y, epsilon=1e-6):
    """Return the largest relative error over every weight and bias."""
    _, activations, pre_activations = model._forward(X)
    y_one_hot = one_hot(y, model.n_classes)
    grad_weights, grad_biases = model._backward(
        activations, pre_activations, y_one_hot
    )

    worst = 0.0

    def compare(numeric, analytic):
        denominator = max(1e-12, abs(numeric) + abs(analytic))
        return abs(numeric - analytic) / denominator

    for layer in range(len(model.weights)):
        for index in np.ndindex(model.weights[layer].shape):
            original = model.weights[layer][index]
            model.weights[layer][index] = original + epsilon
            plus = _loss(model, X, y)
            model.weights[layer][index] = original - epsilon
            minus = _loss(model, X, y)
            model.weights[layer][index] = original
            numeric = (plus - minus) / (2.0 * epsilon)
            worst = max(worst, compare(numeric, grad_weights[layer][index]))

        for index in np.ndindex(model.biases[layer].shape):
            original = model.biases[layer][index]
            model.biases[layer][index] = original + epsilon
            plus = _loss(model, X, y)
            model.biases[layer][index] = original - epsilon
            minus = _loss(model, X, y)
            model.biases[layer][index] = original
            numeric = (plus - minus) / (2.0 * epsilon)
            worst = max(worst, compare(numeric, grad_biases[layer][index]))

    return worst


class TestMLPGradients(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(123)
        self.X = rng.normal(size=(5, 2))
        self.y = np.array([0, 1, 2, 1, 0])
        self.n_classes = 3

    def _check(self, hidden_layers):
        model = MLP(
            hidden_layers=hidden_layers,
            n_classes=self.n_classes,
            random_state=0,
        )
        model._initialize(self.X.shape[1], np.random.default_rng(0))
        error = _max_relative_error(model, self.X, self.y)
        self.assertLess(error, 1e-5, msg=f"hidden={hidden_layers}: {error}")
        return error

    def test_linear_model_gradients(self):
        self._check(())

    def test_one_hidden_layer_gradients(self):
        self._check((3,))

    def test_two_hidden_layer_gradients(self):
        self._check((4, 3))


if __name__ == "__main__":
    unittest.main()
