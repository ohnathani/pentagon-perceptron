"""Export the trained MLP for the browser demo in ``docs/``.

The site cannot run Python, so the network is exported as plain JSON and its
forward pass is re-implemented in JavaScript (``docs/inference.js``). This
script is the only link between the two: it reads the checkpoint written by
``MLP_Handwritten_Digit_Classifier.ipynb`` and writes

* ``docs/model.json``   - weights, biases, shapes and metadata;
* ``docs/samples.json`` - four MNIST test images with the logits the NumPy
  model produces for them, so the page can be checked against Python.

Usage
-----
    python scripts/export_web_model.py            # export
    python scripts/export_web_model.py --check    # export, then verify with node

Run it again after retraining; a stale ``model.json`` is otherwise invisible.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models import MLP  # noqa: E402
from utils.data_loader import load_mnist, prepare_images  # noqa: E402

DEFAULT_NPZ = PROJECT_ROOT / "results" / "saved_models" / "main_mlp_mnist.npz"
MODEL_JSON = PROJECT_ROOT / "docs" / "model.json"
SAMPLES_JSON = PROJECT_ROOT / "docs" / "samples.json"
CHECKER = PROJECT_ROOT / "scripts" / "check_web_model.mjs"

# Test digits offered as "try a sample" buttons: legible renderings and a
# confident model, nothing special about these four.
SAMPLE_DIGITS = (0, 3, 7, 9)

DECIMALS = 6
CHECK_SAMPLES = 200


def rounded(values: np.ndarray, decimals: int = DECIMALS) -> list[float]:
    """Flatten an array into a JSON-friendly list of rounded floats."""
    return [round(float(value), decimals) for value in np.ravel(values)]


def numpy_logits(weights: list[np.ndarray], biases: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    """Independent forward pass, used to give the JS checker something to match.

    Written against the arrays rather than :meth:`MLP._forward` so a fault in
    either implementation shows up as a mismatch instead of cancelling out.
    """
    activation = np.asarray(x, dtype=float)
    for layer, (weights_l, biases_l) in enumerate(zip(weights, biases)):
        activation = activation @ weights_l + biases_l
        if layer < len(weights) - 1:
            activation = np.maximum(activation, 0.0)
    return activation


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum(axis=-1, keepdims=True)


def export_model(npz_path: Path, accuracy: float | None) -> dict:
    model = MLP.load(str(npz_path))
    layers = []
    for index, (weights, biases) in enumerate(zip(model.weights, model.biases)):
        fan_in, fan_out = weights.shape
        layers.append(
            {
                "name": f"layer{index + 1}",
                "shape": [int(fan_in), int(fan_out)],
                "W": rounded(weights),  # row-major: W[i * fan_out + j]
                "b": rounded(biases),
            }
        )

    return {
        "source": (
            npz_path.relative_to(PROJECT_ROOT).as_posix()
            if npz_path.is_relative_to(PROJECT_ROOT)
            else npz_path.as_posix()
        ),
        "layer_sizes": model.layer_sizes,
        "parameter_count": int(
            sum(w.size + b.size for w, b in zip(model.weights, model.biases))
        ),
        "test_accuracy": None if accuracy is None else round(accuracy, 4),
        "layers": layers,
    }


def build_samples(
    images: np.ndarray,
    labels: np.ndarray,
    logits: np.ndarray,
) -> dict:
    """Pick one confidently-correct test image per requested digit.

    ``image`` holds the raw 0-255 pixels (the page divides by 255, as
    ``prepare_images`` does) and ``logits`` the network's output for that
    image. Logits are stored because they stay unsaturated: a page comparing
    probabilities alone cannot notice a wrong input scale.
    """
    probabilities = softmax(logits)
    predictions = probabilities.argmax(axis=1)
    samples = []
    for digit in SAMPLE_DIGITS:
        candidates = np.flatnonzero((labels == digit) & (predictions == digit))
        if candidates.size == 0:
            continue
        index = int(max(candidates, key=lambda i: probabilities[i, digit]))
        samples.append(
            {
                "digit": int(digit),
                "test_index": index,
                "image": rounded(np.ravel(images[index]), decimals=1),
                "logits": rounded(logits[index]),
            }
        )
    return {"source": "MNIST test set", "samples": samples}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
        handle.write("\n")
    shown = path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path
    print(f"wrote {shown} ({path.stat().st_size / 1024:.0f} KiB)")


def run_check(weights, biases, flat: np.ndarray, samples_payload: dict | None) -> bool:
    """Compare the JavaScript forward pass with NumPy on a spread of images."""
    if not CHECKER.is_file():
        print(f"checker missing: {CHECKER}")
        return False

    indices = np.linspace(0, flat.shape[0] - 1, CHECK_SAMPLES, dtype=int)
    cases = [
        {
            "index": int(index),
            "x": rounded(flat[index]),
            "logits": rounded(numpy_logits(weights, biases, flat[index : index + 1])[0]),
        }
        for index in indices
    ]

    # The four sample buttons are a separate code path in the page (the stored
    # image is divided by 255 there), so check those vectors explicitly.
    if samples_payload is not None:
        for sample in samples_payload["samples"]:
            vector = np.asarray([value / 255 for value in sample["image"]])
            cases.append(
                {
                    "index": sample["test_index"],
                    "x": rounded(vector),
                    "logits": rounded(numpy_logits(weights, biases, vector[None, :])[0]),
                }
            )
    with tempfile.TemporaryDirectory(prefix="web-model-check-") as scratch:
        cases_path = Path(scratch) / "cases.json"
        write_json(cases_path, {"cases": cases})
        try:
            completed = subprocess.run(
                ["node", str(CHECKER), str(MODEL_JSON), str(cases_path)],
                capture_output=True,
                text=True,
                cwd=PROJECT_ROOT,
            )
        except FileNotFoundError:
            print("node is not installed; skipping the JavaScript check.")
            return False

    if completed.stdout.strip():
        print(completed.stdout.strip())
    if completed.returncode != 0 and completed.stderr.strip():
        print(completed.stderr.strip())
    return completed.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, default=DEFAULT_NPZ, help="checkpoint to export")
    parser.add_argument(
        "--check",
        action="store_true",
        help="after exporting, compare docs/inference.js against NumPy with node",
    )
    args = parser.parse_args()

    if not args.npz.is_file():
        print(
            f"no checkpoint at {args.npz}.\n"
            "Run MLP_Handwritten_Digit_Classifier.ipynb once: its training cell "
            "writes results/saved_models/main_mlp_mnist.npz.",
            file=sys.stderr,
        )
        return 1

    model = MLP.load(str(args.npz))
    flat = labels = None
    accuracy = probabilities = None
    try:
        (_, _), (test_images, test_labels) = load_mnist(download=False, verbose=False)
    except FileNotFoundError:
        print("MNIST files not found; exporting weights without samples or accuracy.")
    else:
        flat = prepare_images(test_images, flatten=True, normalize=True)
        probabilities = model.predict_proba(flat)
        labels = test_labels
        accuracy = float((probabilities.argmax(axis=1) == labels).mean())

    logits = (
        numpy_logits(model.weights, model.biases, flat) if flat is not None else None
    )

    payload = export_model(args.npz, accuracy)
    write_json(MODEL_JSON, payload)
    print(
        f"  {payload['layer_sizes']} | {payload['parameter_count']:,} parameters"
        + (f" | test accuracy {accuracy:.4f}" if accuracy is not None else "")
    )

    samples_payload = None
    if flat is not None:
        samples_payload = build_samples(test_images, labels, logits)
        write_json(SAMPLES_JSON, samples_payload)
    else:
        print("skipping docs/samples.json: no test set on disk")

    if not args.check:
        return 0
    if flat is None:
        print("no test set available, nothing to check against")
        return 1

    ok = run_check(model.weights, model.biases, flat, samples_payload)
    print("check passed" if ok else "check FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
