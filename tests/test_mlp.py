"""Tests for the from-scratch multilayer perceptron."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from models.mlp import MLP
from utils.data_loader import make_xor_dataset
from utils.metrics import one_hot


class TestMLPActivations(unittest.TestCase):
    def test_relu(self):
        z = np.array([[-2.0, 0.0, 3.0]])
        np.testing.assert_array_equal(MLP._relu(z), [[0.0, 0.0, 3.0]])

    def test_softmax_rows_sum_to_one(self):
        z = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        probabilities = MLP._softmax(z)
        np.testing.assert_allclose(probabilities.sum(axis=1), [1.0, 1.0])
        self.assertTrue(np.all(probabilities >= 0.0))

    def test_softmax_is_stable_for_large_logits(self):
        z = np.array([[1000.0, 1001.0, 999.0]])
        probabilities = MLP._softmax(z)
        self.assertTrue(np.all(np.isfinite(probabilities)))
        self.assertAlmostEqual(float(probabilities.sum()), 1.0)

    def test_cross_entropy_matches_probability_form(self):
        logits = np.array([[1.0, 2.0, 0.0], [0.0, 0.0, 0.0]])
        y = np.array([1, 2])
        y_one_hot = one_hot(y, 3)

        shifted = logits - logits.max(axis=1, keepdims=True)
        probabilities = np.exp(shifted)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        expected = -np.mean(
            np.log(probabilities[np.arange(len(y)), y])
        )

        actual = MLP._cross_entropy_from_logits(logits, y_one_hot)
        self.assertAlmostEqual(actual, expected, places=12)


class TestMLPForward(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.X = rng.normal(size=(6, 2))
        self.y = np.array([0, 1, 2, 1, 2, 0])
        self.model = MLP(
            hidden_layers=(4, 3),
            n_classes=3,
            learning_rate=0.1,
            batch_size=3,
            n_epochs=1,
            random_state=0,
        ).fit(self.X, self.y)

    def test_probability_shape_and_normalisation(self):
        probabilities = self.model.predict_proba(self.X)
        self.assertEqual(probabilities.shape, (6, 3))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        self.assertTrue(np.all(probabilities >= 0.0))
        self.assertTrue(np.all(probabilities <= 1.0))

    def test_predict_is_argmax(self):
        probabilities = self.model.predict_proba(self.X)
        np.testing.assert_array_equal(
            self.model.predict(self.X), np.argmax(probabilities, axis=1)
        )

    def test_layer_sizes(self):
        self.assertEqual(self.model.layer_sizes, [2, 4, 3, 3])

    def test_mnist_parameter_count(self):
        model = MLP(hidden_layers=(128, 64), n_classes=10)
        model._initialize(784, np.random.default_rng(0))
        total = sum(W.size + b.size for W, b in zip(model.weights, model.biases))
        self.assertEqual(total, 109386)
        self.assertEqual(model.weights[0].shape, (784, 128))
        self.assertEqual(model.weights[1].shape, (128, 64))
        self.assertEqual(model.weights[2].shape, (64, 10))

    def test_predict_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            MLP().predict([[0.0, 1.0]])

    def test_invalid_labels_raise(self):
        model = MLP(hidden_layers=(2,), n_classes=2)
        with self.assertRaises(ValueError):
            model.fit([[0.0], [1.0]], [0, 2])  # out of range
        with self.assertRaises(ValueError):
            model.fit([[0.0], [1.0]], [0.5, 1.0])  # not integer-valued

    def test_invalid_hyperparameters_raise(self):
        with self.assertRaises(ValueError):
            MLP(hidden_layers=(0,))
        with self.assertRaises(ValueError):
            MLP(n_classes=1)
        with self.assertRaises(ValueError):
            MLP(learning_rate=-0.1)
        with self.assertRaises(ValueError):
            MLP(batch_size=0)
        with self.assertRaises(ValueError):
            MLP(n_epochs=0)


class TestMLPLearning(unittest.TestCase):
    def test_mlp_learns_xor(self):
        X, y = make_xor_dataset()
        model = MLP(
            hidden_layers=(8, 8),
            n_classes=2,
            learning_rate=0.5,
            batch_size=4,
            n_epochs=2000,
            random_state=42,
        ).fit(X, y)

        self.assertEqual(model.score(X, y), 1.0)
        np.testing.assert_array_equal(model.predict(X), [0, 1, 1, 0])
        self.assertLess(model.history["loss"][-1], 1e-3)

    def test_save_load_round_trip(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(8, 2))
        y = np.array([0, 1, 0, 1, 0, 1, 1, 0])
        model = MLP(
            hidden_layers=(3,),
            n_classes=2,
            learning_rate=0.1,
            batch_size=4,
            n_epochs=2,
            random_state=1,
        ).fit(X, y)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mlp.npz"
            model.save(path)
            loaded = MLP.load(path)

        self.assertEqual(loaded.hidden_layers, model.hidden_layers)
        self.assertEqual(loaded.n_classes, model.n_classes)
        np.testing.assert_allclose(
            loaded.predict_proba(X), model.predict_proba(X)
        )
        np.testing.assert_array_equal(loaded.predict(X), model.predict(X))


if __name__ == "__main__":
    unittest.main()
