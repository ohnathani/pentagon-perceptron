"""Tests for the hand-written evaluation metrics."""

import unittest

import numpy as np

from utils.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    one_hot,
    precision_recall_f1,
)


class TestAccuracyAndEncoding(unittest.TestCase):
    def test_accuracy(self):
        self.assertAlmostEqual(
            accuracy_score([0, 1, 2, 2], [0, 2, 2, 2]), 0.75
        )

    def test_one_hot(self):
        encoded = one_hot([0, 2, 1], n_classes=3)
        expected = np.array(
            [[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=float
        )
        np.testing.assert_array_equal(encoded, expected)

    def test_one_hot_infers_class_count(self):
        np.testing.assert_array_equal(
            one_hot([0, 2]), np.array([[1, 0, 0], [0, 0, 1]], dtype=float)
        )

    def test_one_hot_rejects_out_of_range_labels(self):
        with self.assertRaises(ValueError):
            one_hot([0, 3], n_classes=3)

    def test_length_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            accuracy_score([0, 1], [0])

    def test_empty_arrays_rejected(self):
        with self.assertRaises(ValueError):
            accuracy_score([], [])


class TestConfusionMatrix(unittest.TestCase):
    def test_counts_with_explicit_labels(self):
        y_true = [0, 1, 1, 2]
        y_pred = [0, 1, 2, 2]
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        expected = np.array([[1, 0, 0], [0, 1, 1], [0, 0, 1]])
        np.testing.assert_array_equal(cm, expected)

    def test_unlisted_prediction_rejected(self):
        with self.assertRaises(ValueError):
            confusion_matrix([0, 1], [0, 2], labels=[0, 1])

    def test_rows_are_true_classes(self):
        # One true 0 predicted as 1 and one true 1 predicted as 0.
        cm = confusion_matrix([0, 1], [1, 0], labels=[0, 1])
        np.testing.assert_array_equal(cm, [[0, 1], [1, 0]])


class TestPrecisionRecallF1(unittest.TestCase):
    def test_binary_values(self):
        table = precision_recall_f1(
            [1, 1, 0, 0], [1, 0, 1, 0], labels=[0, 1]
        )
        for label in (0, 1):
            self.assertAlmostEqual(table.loc[label, "precision"], 0.5)
            self.assertAlmostEqual(table.loc[label, "recall"], 0.5)
            self.assertAlmostEqual(table.loc[label, "f1_score"], 0.5)
            self.assertEqual(table.loc[label, "support"], 2)

    def test_zero_denominators_are_zero(self):
        table = precision_recall_f1(
            [0, 0, 0], [0, 0, 0], labels=[0, 1]
        )
        self.assertEqual(table.loc[1, "precision"], 0.0)
        self.assertEqual(table.loc[1, "recall"], 0.0)
        self.assertEqual(table.loc[1, "f1_score"], 0.0)
        self.assertEqual(table.loc[1, "support"], 0)

    def test_multiclass_values(self):
        table = precision_recall_f1(
            [0, 0, 1, 1, 2, 2],
            [0, 1, 1, 2, 2, 2],
            labels=[0, 1, 2],
        )
        self.assertAlmostEqual(table.loc[0, "precision"], 1.0)
        self.assertAlmostEqual(table.loc[0, "recall"], 0.5)
        self.assertAlmostEqual(table.loc[1, "precision"], 0.5)
        self.assertAlmostEqual(table.loc[1, "recall"], 0.5)
        self.assertAlmostEqual(table.loc[2, "precision"], 2 / 3)
        self.assertAlmostEqual(table.loc[2, "recall"], 1.0)
        self.assertAlmostEqual(table.loc[2, "f1_score"], 0.8)


class TestClassificationReport(unittest.TestCase):
    def test_macro_and_weighted_averages(self):
        report = classification_report(
            [0, 0, 1, 1, 2, 2],
            [0, 1, 1, 2, 2, 2],
            labels=[0, 1, 2],
        )
        self.assertAlmostEqual(report.loc["macro_avg", "precision"], 0.722222, places=5)
        self.assertAlmostEqual(report.loc["macro_avg", "recall"], 0.666667, places=5)
        self.assertAlmostEqual(report.loc["macro_avg", "f1_score"], 0.655556, places=5)
        # Every class has support 2, so the weighted averages are equal here.
        self.assertAlmostEqual(report.loc["weighted_avg", "precision"], 0.722222, places=5)
        self.assertAlmostEqual(report.loc["weighted_avg", "recall"], 0.666667, places=5)
        self.assertAlmostEqual(report.loc["weighted_avg", "f1_score"], 0.655556, places=5)
        self.assertEqual(report.loc["macro_avg", "support"], 6)
        self.assertEqual(report.loc["weighted_avg", "support"], 6)

    def test_perfect_predictions(self):
        report = classification_report([0, 1, 2], [0, 1, 2], labels=[0, 1, 2])
        for label in (0, 1, 2):
            self.assertAlmostEqual(report.loc[label, "precision"], 1.0)
            self.assertAlmostEqual(report.loc[label, "recall"], 1.0)
            self.assertAlmostEqual(report.loc[label, "f1_score"], 1.0)


if __name__ == "__main__":
    unittest.main()
