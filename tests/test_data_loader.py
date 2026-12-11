"""Tests for the MNIST IDX loader and the synthetic datasets."""

import gzip
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from utils.data_loader import (
    load_idx_images,
    load_idx_labels,
    load_mnist,
    make_and_dataset,
    make_linearly_separable,
    make_xor_cloud,
    make_xor_dataset,
    prepare_images,
    resolve_mnist_file,
    select_classes,
)


def _image_bytes(images):
    n, rows, cols = images.shape
    header = struct.pack(">IIII", 2051, n, rows, cols)
    return header + images.astype(np.uint8).tobytes()


def _label_bytes(labels):
    header = struct.pack(">II", 2049, len(labels))
    return header + np.asarray(labels, dtype=np.uint8).tobytes()


def _write_images(path, images):
    Path(path).write_bytes(_image_bytes(images))


def _write_labels(path, labels):
    Path(path).write_bytes(_label_bytes(labels))


def _tiny_images(n=2):
    values = np.arange(n * 28 * 28, dtype=np.uint16).reshape(n, 28, 28)
    return (values % 256).astype(np.uint8)


class TestIDXReaders(unittest.TestCase):
    def test_image_and_label_round_trip(self):
        images = _tiny_images(3)
        labels = np.array([3, 7, 0], dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "images.idx3-ubyte"
            label_path = Path(tmp) / "labels.idx1-ubyte"
            _write_images(image_path, images)
            _write_labels(label_path, labels)

            loaded_images = load_idx_images(image_path)
            loaded_labels = load_idx_labels(label_path)

        self.assertEqual(loaded_images.shape, (3, 28, 28))
        self.assertEqual(loaded_images.dtype, np.uint8)
        np.testing.assert_array_equal(loaded_images, images)
        np.testing.assert_array_equal(loaded_labels, labels)

    def test_gzip_compressed_file(self):
        images = _tiny_images(2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.idx3-ubyte.gz"
            with gzip.open(path, "wb") as handle:
                handle.write(_image_bytes(images))
            loaded = load_idx_images(path)
        np.testing.assert_array_equal(loaded, images)

    def test_wrong_image_magic_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.idx3-ubyte"
            path.write_bytes(struct.pack(">IIII", 1234, 1, 28, 28) + b"\x00" * 784)
            with self.assertRaises(ValueError):
                load_idx_images(path)

    def test_truncated_image_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "short.idx3-ubyte"
            path.write_bytes(struct.pack(">IIII", 2051, 2, 28, 28) + b"\x00" * 10)
            with self.assertRaises(ValueError):
                load_idx_images(path)

    def test_wrong_image_dimensions_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "small.idx3-ubyte"
            path.write_bytes(
                struct.pack(">IIII", 2051, 1, 10, 10) + b"\x00" * 100
            )
            with self.assertRaises(ValueError):
                load_idx_images(path)

    def test_out_of_range_label_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.idx1-ubyte"
            path.write_bytes(_label_bytes([10]))
            with self.assertRaises(ValueError):
                load_idx_labels(path)

    def test_nested_extraction_folder_is_found(self):
        images = _tiny_images(1)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "train-images-idx3-ubyte"
            folder.mkdir()
            _write_images(folder / "train-images-idx3-ubyte", images)
            found = resolve_mnist_file(tmp, "train", "images")
        self.assertEqual(found.name, "train-images-idx3-ubyte")


class TestLoadMnist(unittest.TestCase):
    def _make_dataset(self, tmp, train_images, train_labels, test_images, test_labels):
        tmp = Path(tmp)
        _write_images(tmp / "train-images-idx3-ubyte", train_images)
        _write_labels(tmp / "train-labels-idx1-ubyte", train_labels)
        _write_images(tmp / "t10k-images-idx3-ubyte", test_images)
        _write_labels(tmp / "t10k-labels-idx1-ubyte", test_labels)

    def test_shapes_flattening_and_normalisation(self):
        train_images = _tiny_images(2)
        test_images = _tiny_images(1)
        with tempfile.TemporaryDirectory() as tmp:
            self._make_dataset(
                tmp,
                train_images,
                np.array([1, 4]),
                test_images,
                np.array([9]),
            )
            (x_train, y_train), (x_test, y_test) = load_mnist(
                tmp, download=False, flatten=True, normalize=True
            )

        self.assertEqual(x_train.shape, (2, 784))
        self.assertEqual(x_test.shape, (1, 784))
        self.assertEqual(x_train.dtype, np.float32)
        self.assertGreaterEqual(float(x_train.min()), 0.0)
        self.assertLessEqual(float(x_train.max()), 1.0)
        np.testing.assert_array_equal(y_train, [1, 4])
        np.testing.assert_array_equal(y_test, [9])

    def test_unflattened_images_keep_spatial_shape(self):
        images = _tiny_images(2)
        with tempfile.TemporaryDirectory() as tmp:
            self._make_dataset(
                tmp, images, np.array([0, 1]), images[:1], np.array([2])
            )
            (x_train, _), _ = load_mnist(
                tmp, download=False, flatten=False, normalize=False
            )
        self.assertEqual(x_train.shape, (2, 28, 28))
        self.assertEqual(x_train.dtype, np.uint8)

    def test_mismatched_image_and_label_counts_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_dataset(
                tmp,
                _tiny_images(2),
                np.array([0]),
                _tiny_images(1),
                np.array([1]),
            )
            with self.assertRaises(ValueError):
                load_mnist(tmp, download=False)

    def test_missing_files_without_download_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_mnist(tmp, download=False)


class TestPrepareAndSelect(unittest.TestCase):
    def test_prepare_images_flattens_and_normalises(self):
        images = np.array([[[0, 255], [51, 102]]], dtype=np.uint8)
        prepared = prepare_images(images, flatten=True, normalize=True)
        self.assertEqual(prepared.shape, (1, 4))
        np.testing.assert_allclose(prepared, [[0.0, 1.0, 0.2, 0.4]])

    def test_prepare_images_can_skip_steps(self):
        images = np.arange(8, dtype=np.uint8).reshape(1, 2, 2, 2)
        prepared = prepare_images(images, flatten=False, normalize=False)
        np.testing.assert_array_equal(prepared, images)

    def test_select_classes_filters(self):
        X = np.arange(20).reshape(10, 2)
        y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        X_subset, y_subset = select_classes(X, y, [2, 5])
        np.testing.assert_array_equal(y_subset, [2, 5])
        np.testing.assert_array_equal(X_subset, X[[2, 5]])

    def test_select_classes_rejects_missing_class(self):
        X = np.arange(6).reshape(3, 2)
        y = np.array([0, 1, 1])
        with self.assertRaises(ValueError):
            select_classes(X, y, [0, 2])


class TestSyntheticDatasets(unittest.TestCase):
    def test_and_and_xor_tables(self):
        X_and, y_and = make_and_dataset()
        X_xor, y_xor = make_xor_dataset()
        np.testing.assert_array_equal(y_and, [0, 0, 0, 1])
        np.testing.assert_array_equal(y_xor, [0, 1, 1, 0])
        np.testing.assert_array_equal(X_and, X_xor)
        np.testing.assert_array_equal(X_and, [[0, 0], [0, 1], [1, 0], [1, 1]])

    def test_linearly_separable_margin_and_labels(self):
        X, y = make_linearly_separable(
            n_samples=50, margin=0.4, random_state=42
        )
        self.assertEqual(X.shape, (50, 2))
        self.assertTrue(np.all(np.abs(X[:, 0] + X[:, 1]) > 0.4))
        np.testing.assert_array_equal(y, (X[:, 0] + X[:, 1] > 0).astype(int))

    def test_xor_cloud_labels(self):
        X, y = make_xor_cloud(n_samples=100, random_state=42)
        expected = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
        np.testing.assert_array_equal(y, expected)

    def test_invalid_sample_counts_rejected(self):
        with self.assertRaises(ValueError):
            make_linearly_separable(n_samples=0)
        with self.assertRaises(ValueError):
            make_xor_cloud(n_samples=0)


if __name__ == "__main__":
    unittest.main()
