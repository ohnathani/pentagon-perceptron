"""Tests for the from-scratch binary perceptron."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from models.perceptron import Perceptron
from utils.data_loader import make_and_dataset, make_xor_dataset


class TestPerceptronThreshold(unittest.TestCase):
    def setUp(self):
        self.model = Perceptron(learning_rate=0.1)
        self.model.weights = np.array([1.0, -1.0])
        self.model.bias = 0.0

    def test_positive_score_predicts_one(self):
        self.assertEqual(self.model.predict([[2.0, 0.0]])[0], 1)

    def test_negative_score_predicts_zero(self):
        self.assertEqual(self.model.predict([[0.0, 2.0]])[0], 0)

    def test_tie_at_zero_predicts_one(self):
        # z = 1*1 + (-1)*1 + 0 = 0, and the rule is z >= 0.
        self.assertEqual(self.model.predict([[1.0, 1.0]])[0], 1)

    def test_decision_function_values(self):
        scores = self.model.decision_function(
            np.array([[3.0, 1.0], [1.0, 3.0]])
        )
        np.testing.assert_allclose(scores, [2.0, -2.0])


class TestPerceptronUpdates(unittest.TestCase):
    def test_readme_manual_example(self):
        """x=(2,3), w=(-0.2,0.1), b=-0.5, y=1, eta=0.1."""
        model = Perceptron(learning_rate=0.1)
        model.weights = np.array([-0.2, 0.1])
        model.bias = -0.5

        error = model.update([2.0, 3.0], 1)

        self.assertEqual(error, 1)
        np.testing.assert_allclose(model.weights, [0.0, 0.4])
        self.assertAlmostEqual(model.bias, -0.4)

    def test_no_update_on_correct_prediction(self):
        model = Perceptron(learning_rate=0.1)
        model.weights = np.array([0.0, 0.4])
        model.bias = -0.4
        weights_before = model.weights.copy()
        bias_before = model.bias

        error = model.update([1.0, 0.0], 0)

        self.assertEqual(error, 0)
        np.testing.assert_allclose(model.weights, weights_before)
        self.assertAlmostEqual(model.bias, bias_before)

    def test_negative_error_update(self):
        model = Perceptron(learning_rate=0.1)
        model.weights = np.array([1.0, 1.0])
        model.bias = 0.0

        error = model.update([1.0, 1.0], 0)

        self.assertEqual(error, -1)
        np.testing.assert_allclose(model.weights, [0.9, 0.9])
        self.assertAlmostEqual(model.bias, -0.1)

    def test_invalid_label_rejected(self):
        model = Perceptron()
        model.weights = np.zeros(2)
        model.bias = 0.0
        with self.assertRaises(ValueError):
            model.update([0.0, 0.0], 2)


class TestPerceptronLearning(unittest.TestCase):
    def test_and_gate_converges(self):
        X, y = make_and_dataset()
        model = Perceptron(learning_rate=0.5, n_epochs=100, random_state=42)
        model.fit(X, y)
        self.assertEqual(model.score(X, y), 1.0)
        self.assertEqual(model.n_iter_, 8)

    def test_xor_does_not_converge(self):
        X, y = make_xor_dataset()
        model = Perceptron(learning_rate=0.1, n_epochs=200, random_state=42)
        model.fit(X, y)
        self.assertLess(model.score(X, y), 1.0)
        self.assertGreater(min(model.history["errors"]), 0)
        self.assertEqual(model.score(X, y), 0.5)

    def test_invalid_inputs_raise(self):
        model = Perceptron()
        with self.assertRaises(ValueError):
            model.fit([[0.0, 1.0]], [0, 1])  # length mismatch
        with self.assertRaises(ValueError):
            model.fit([[0.0, 1.0]], [2])  # not binary
        with self.assertRaises(ValueError):
            model.fit(np.zeros((0, 2)), [])  # no samples
        with self.assertRaises(ValueError):
            Perceptron(learning_rate=0.0)
        with self.assertRaises(ValueError):
            Perceptron(n_epochs=0)


class TestPerceptronPersistence(unittest.TestCase):
    def test_save_load_round_trip(self):
        X, y = make_and_dataset()
        model = Perceptron(learning_rate=0.5, random_state=42).fit(X, y)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "perceptron.npz"
            model.save(path)
            loaded = Perceptron.load(path)

        np.testing.assert_allclose(loaded.weights, model.weights)
        self.assertAlmostEqual(loaded.bias, model.bias)
        np.testing.assert_array_equal(loaded.predict(X), model.predict(X))


if __name__ == "__main__":
    unittest.main()
