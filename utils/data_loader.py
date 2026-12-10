"""Dataset loading and generation utilities.

The MNIST part understands the original IDX binary format, whether the
files are still gzip-compressed or already extracted. It also handles the
nested-folder layout produced by some unzip tools. The small synthetic
datasets used in the perceptron experiments are generated here so every
notebook can use the same reproducible version.
"""

from __future__ import annotations

import gzip
import shutil
import struct
import urllib.request
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "mnist"

MNIST_BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
MNIST_FILENAMES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

# IDX magic numbers stored in the first four bytes of each file.
IMAGE_MAGIC = 2051
LABEL_MAGIC = 2049

IMAGE_HEIGHT = 28
IMAGE_WIDTH = 28


# ----------------------------------------------------------------------
# Low-level IDX reading
# ----------------------------------------------------------------------
def _candidate_paths(data_dir: Path, split: str, kind: str):
    """Yield plausible file locations for one MNIST split/kind pair."""
    dim = 3 if kind == "images" else 1
    stems = [
        f"{split}-{kind}-idx{dim}-ubyte",  # CVDF naming
        f"{split}-{kind}.idx{dim}-ubyte",  # alternate naming
    ]
    for stem in stems:
        plain = data_dir / stem
        yield plain
        yield data_dir / f"{stem}.gz"
        if plain.is_dir():
            # Some extraction tools create a folder with the same name and
            # put the real file inside it.
            yield plain / stem
            for child in sorted(plain.iterdir()):
                if child.is_file():
                    yield child


def resolve_mnist_file(data_dir: Path | str, split: str, kind: str) -> Path:
    """Return the path of a local MNIST file or raise FileNotFoundError."""
    data_dir = Path(data_dir)
    for candidate in _candidate_paths(data_dir, split, kind):
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    raise FileNotFoundError(
        f"Could not find MNIST {split} {kind} files in {data_dir}. "
        "Run download_mnist(data_dir) or place the original .gz files there."
    )


def _open_binary(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rb")
    return open(path, "rb")


def load_idx_images(path: Path | str) -> np.ndarray:
    """Read an IDX image file and return uint8 pixels (n, rows, cols)."""
    path = Path(path)
    with _open_binary(path) as stream:
        header = stream.read(16)
        if len(header) != 16:
            raise ValueError(f"{path} is too short to contain an IDX image header")
        magic, n_images, rows, cols = struct.unpack(">IIII", header)
        if magic != IMAGE_MAGIC:
            raise ValueError(
                f"{path} has magic {magic}, expected {IMAGE_MAGIC} for images"
            )
        expected = n_images * rows * cols
        raw = stream.read(expected)
        if len(raw) != expected:
            raise ValueError(
                f"{path} is truncated: expected {expected} pixel bytes, "
                f"found {len(raw)}"
            )

    images = np.frombuffer(raw, dtype=np.uint8).reshape(n_images, rows, cols)
    if rows != IMAGE_HEIGHT or cols != IMAGE_WIDTH:
        raise ValueError(
            f"Expected {IMAGE_HEIGHT}x{IMAGE_WIDTH} MNIST images, got {rows}x{cols}"
        )
    return images.copy()


def load_idx_labels(path: Path | str) -> np.ndarray:
    """Read an IDX label file and return int64 labels (n,)."""
    path = Path(path)
    with _open_binary(path) as stream:
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError(f"{path} is too short to contain an IDX label header")
        magic, n_labels = struct.unpack(">II", header)
        if magic != LABEL_MAGIC:
            raise ValueError(
                f"{path} has magic {magic}, expected {LABEL_MAGIC} for labels"
            )
        raw = stream.read(n_labels)
        if len(raw) != n_labels:
            raise ValueError(
                f"{path} is truncated: expected {n_labels} labels, found {len(raw)}"
            )

    labels = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
    if labels.size and (labels.min() < 0 or labels.max() > 9):
        raise ValueError("MNIST labels must lie in the range 0-9")
    return labels


# ----------------------------------------------------------------------
# Download and high-level loading
# ----------------------------------------------------------------------
def download_mnist(data_dir: Path | str = DEFAULT_DATA_DIR, verbose: bool = True) -> Path:
    """Download the four original MNIST .gz files if they are missing.

    Existing non-empty files are left untouched, so the function is safe
    to call repeatedly. Returns the directory containing the files.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    for filename in MNIST_FILENAMES.values():
        destination = data_dir / filename
        if destination.is_file() and destination.stat().st_size > 0:
            continue

        url = MNIST_BASE_URL + filename
        temporary = destination.with_suffix(destination.suffix + ".part")
        if verbose:
            print(f"Downloading {url}")
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                with open(temporary, "wb") as handle:
                    shutil.copyfileobj(response, handle)
            if temporary.stat().st_size == 0:
                raise IOError("downloaded file is empty")
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()

    return data_dir


def _resolve_all_mnist_files(data_dir: Path) -> dict[str, Path]:
    splits = {
        "train_images": ("train", "images"),
        "train_labels": ("train", "labels"),
        "test_images": ("t10k", "images"),
        "test_labels": ("t10k", "labels"),
    }
    return {
        key: resolve_mnist_file(data_dir, split, kind)
        for key, (split, kind) in splits.items()
    }


def load_mnist(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    download: bool = True,
    flatten: bool = False,
    normalize: bool = False,
    verbose: bool = True,
):
    """Load the MNIST train and test sets.

    Returns
    -------
    (x_train, y_train), (x_test, y_test)
        Images are uint8 with shape (n, 28, 28) unless ``flatten`` is True,
        in which case they are (n, 784). If ``normalize`` is True they are
        returned as float32 values in [0, 1].
    """
    data_dir = Path(data_dir)
    try:
        paths = _resolve_all_mnist_files(data_dir)
    except FileNotFoundError:
        if not download:
            raise
        download_mnist(data_dir, verbose=verbose)
        paths = _resolve_all_mnist_files(data_dir)

    x_train = load_idx_images(paths["train_images"])
    y_train = load_idx_labels(paths["train_labels"])
    x_test = load_idx_images(paths["test_images"])
    y_test = load_idx_labels(paths["test_labels"])

    if x_train.shape[0] != y_train.shape[0]:
        raise ValueError(
            f"Training images/labels disagree: {x_train.shape[0]} vs {y_train.shape[0]}"
        )
    if x_test.shape[0] != y_test.shape[0]:
        raise ValueError(
            f"Test images/labels disagree: {x_test.shape[0]} vs {y_test.shape[0]}"
        )
    if x_train.shape[1:] != x_test.shape[1:]:
        raise ValueError("Train and test images have different spatial dimensions")

    if flatten:
        x_train = x_train.reshape(x_train.shape[0], -1)
        x_test = x_test.reshape(x_test.shape[0], -1)

    if normalize:
        x_train = x_train.astype(np.float32) / 255.0
        x_test = x_test.astype(np.float32) / 255.0

    return (x_train, y_train), (x_test, y_test)


def select_classes(X, y, classes):
    """Return only the samples whose labels are in ``classes``."""
    classes = np.asarray(classes, dtype=int)
    X = np.asarray(X)
    y = np.asarray(y).ravel()
    mask = np.isin(y, classes)
    missing = sorted(set(classes.tolist()) - set(y[mask].tolist()))
    if missing:
        raise ValueError(f"Requested classes not present in y: {missing}")
    return X[mask], y[mask]


def prepare_images(images, flatten: bool = True, normalize: bool = True) -> np.ndarray:
    """Flatten and/or scale images for a linear model."""
    images = np.asarray(images)
    if flatten:
        images = images.reshape(images.shape[0], -1)
    if normalize:
        images = images.astype(np.float32) / 255.0
    return images


# ----------------------------------------------------------------------
# Small synthetic datasets
# ----------------------------------------------------------------------
def make_and_dataset() -> tuple[np.ndarray, np.ndarray]:
    """The AND gate: the only positive example is (1, 1)."""
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 0, 0, 1])
    return X, y


def make_xor_dataset() -> tuple[np.ndarray, np.ndarray]:
    """The XOR gate: opposite corners share a class, so no line separates them."""
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    return X, y


def make_linearly_separable(
    n_samples: int = 200,
    margin: float = 0.4,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a 2-D dataset separated by the line x1 + x2 = 0.

    Points closer than ``margin`` to the boundary are discarded, which
    makes the two classes strictly linearly separable. The returned
    labels are 0 for the negative side and 1 for the positive side.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    rng = np.random.default_rng(random_state)

    kept = []
    while sum(len(chunk) for chunk in kept) < n_samples:
        chunk = rng.uniform(-2.0, 2.0, size=(3 * n_samples, 2))
        distance = chunk[:, 0] + chunk[:, 1]
        kept.append(chunk[np.abs(distance) > margin])

    X = np.vstack(kept)[:n_samples]
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


def make_xor_cloud(
    n_samples: int = 400,
    noise: float = 0.0,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample many XOR-labelled points in the square [-1, 1] x [-1, 1].

    This is useful for drawing a dense decision boundary. With noise = 0
    the classes are exactly the quadrants of the XOR function.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
    if noise > 0:
        X = X + rng.normal(0.0, noise, size=X.shape)
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    return X, y
