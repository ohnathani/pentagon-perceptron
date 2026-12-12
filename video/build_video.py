"""Render every scene and concatenate the Pentagon explainer.

Usage (from the ``video`` directory):

    python build_video.py                  # final 1080p render
    python build_video.py --quality low    # fast 480p preview
    python build_video.py --skip-render    # only concatenate existing clips

The script requires Manim Community Edition, PyAV, and a LaTeX
distribution (MiKTeX on Windows).  It adds the default MiKTeX install
directory to PATH when LaTeX is not already available.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MEDIA = HERE / "media" / "videos"
DEFAULT_OUTPUT = HERE / "output" / "Pentagon_Perceptron_Explainer.mp4"

SCENES = [
    ("scene_01_foundations.py", "Foundations", "Linear algebra foundations"),
    ("scene_02_perceptron.py", "BinaryPerceptron", "The binary perceptron"),
    ("scene_03_learning.py", "PerceptronLearning", "Learning from mistakes"),
    ("scene_04_experiments.py", "ExperimentAND", "Experiment 1: AND gate"),
    ("scene_04_experiments.py", "ExperimentSynthetic", "Experiment 2: separable data"),
    ("scene_04_experiments.py", "ExperimentXOR", "Experiment 3: XOR"),
    ("scene_05_mlp.py", "MLPExtension", "Extension: MLP"),
    ("scene_06_conclusion.py", "Conclusion", "Conclusion"),
]

QUALITY_FLAGS = {"low": "-ql", "medium": "-qm", "high": "-qh"}
QUALITY_HEIGHT = {"low": 480, "medium": 720, "high": 1080}


def _add_miktex_to_path() -> None:
    """Make ``latex`` discoverable on a default MiKTeX for Windows install."""
    if shutil.which("latex"):
        return
    local = os.environ.get("LOCALAPPDATA")
    candidates = []
    if local:
        candidates.append(Path(local) / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64")
    candidates.append(Path("C:/Program Files/MiKTeX/miktex/bin/x64"))
    for candidate in candidates:
        if (candidate / "latex.exe").exists():
            os.environ["PATH"] = str(candidate) + os.pathsep + os.environ.get("PATH", "")
            print(f"Using MiKTeX at {candidate}")
            return
    print("WARNING: latex was not found. Install MiKTeX and reopen the terminal.")


def _render(scene_file: str, scene_class: str, quality: str) -> None:
    command = [
        sys.executable,
        "-m",
        "manim",
        QUALITY_FLAGS[quality],
    ]
    if quality != "low":
        command += ["--fps", "30"]
    command += [
        "--disable_caching",
        scene_file,
        scene_class,
    ]
    print("Rendering", scene_class, "...")
    subprocess.run(command, cwd=HERE, check=True)


def _find_clip(scene_file: str, scene_class: str, height: int) -> Path:
    """Pick the clip with the requested frame height (ignores stale previews)."""
    from tools_video import probe

    stem = Path(scene_file).stem
    candidates = sorted((MEDIA / stem).glob(f"*/{scene_class}.mp4"))
    if not candidates:
        raise FileNotFoundError(
            f"No rendered clip for {scene_class}; run without --skip-render."
        )
    scored = []
    for path in candidates:
        duration, _width, clip_height, _fps = probe(str(path))
        scored.append((abs(clip_height - height), duration, path))
    scored.sort(key=lambda item: (item[0], -item[1]))
    return scored[0][2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quality",
        choices=sorted(QUALITY_FLAGS),
        default="high",
        help="render quality (default: high, 1920x1080)",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--skip-render",
        action="store_true",
        help="concatenate the clips that are already on disk",
    )
    args = parser.parse_args()

    _add_miktex_to_path()
    if args.skip_render:
        height = QUALITY_HEIGHT[args.quality]
    else:
        height = QUALITY_HEIGHT[args.quality]
        for scene_file, scene_class, _title in SCENES:
            _render(scene_file, scene_class, args.quality)

    clips = [_find_clip(f, c, height) for f, c, _ in SCENES]

    from tools_video import concat, probe

    print("\nScene durations")
    print("-" * 46)
    durations = []
    dimensions = set()
    for (_f, scene_class, title), clip in zip(SCENES, clips):
        duration, width, clip_height, fps = probe(str(clip))
        durations.append(duration)
        dimensions.add((width, clip_height, round(fps, 2)))
        print(f"{scene_class:22s} {duration:7.2f}s  {title}")
    total = sum(durations)
    print("-" * 46)
    print(f"Total before concatenation: {total:.2f}s ({total / 60:.2f} min)")

    if len(dimensions) != 1:
        raise RuntimeError(f"Clips have inconsistent formats: {sorted(dimensions)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nWriting {args.output}")
    concat([str(clip) for clip in clips], str(args.output))

    duration, width, out_height, fps = probe(str(args.output))
    print(
        f"Final video: {duration:.2f}s ({int(duration // 60)}:{duration % 60:05.2f}), "
        f"{width}x{out_height} at {fps:.2f} fps"
    )
    if duration < 300:
        raise SystemExit(
            f"Final video is {duration:.1f}s, below the required 300s minimum."
        )
    if duration < 360:
        print("NOTE: the video is above 5 minutes but below the 6-minute target.")
    print("Duration requirement met (>= 300s).")


if __name__ == "__main__":
    main()
