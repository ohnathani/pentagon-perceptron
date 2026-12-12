"""Small PyAV helpers used to inspect and join rendered scenes.

Manim writes MP4 files with PyAV, so no external ffmpeg binary is needed
for this project.  Run with the video virtual environment's Python.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import av
from PIL import Image


def probe(path: str) -> tuple[float, int, int, float]:
    with av.open(path) as container:
        stream = container.streams.video[0]
        duration = float(stream.duration * stream.time_base) if stream.duration else 0.0
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        return duration, stream.width, stream.height, fps


def frame_at(path: str, seconds: float) -> Image.Image:
    with av.open(path) as container:
        stream = container.streams.video[0]
        offset = int(seconds / float(stream.time_base))
        container.seek(offset, stream=stream, backward=True)
        for frame in container.decode(stream):
            return frame.to_image()
    raise RuntimeError(f"Could not read a frame at {seconds}s from {path}")


def extract(path: str, out_dir: str, times: list[float]) -> list[Path]:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    saved = []
    for seconds in times:
        image = frame_at(path, seconds)
        target = directory / f"frame_{seconds:07.2f}.png"
        image.save(target)
        saved.append(target)
    return saved


def contact_sheet(path: str, out_path: str, count: int = 9, thumb_width: int = 640) -> Path:
    duration, _, _, _ = probe(path)
    times = [duration * (i + 0.5) / count for i in range(count)]
    images = [frame_at(path, t) for t in times]
    height = int(images[0].height * thumb_width / images[0].width)
    thumbs = [image.resize((thumb_width, height), Image.LANCZOS) for image in images]
    columns = 3
    rows = (count + columns - 1) // columns
    sheet = Image.new("RGB", (columns * thumb_width, rows * height), "black")
    for index, image in enumerate(thumbs):
        sheet.paste(image, ((index % columns) * thumb_width, (index // columns) * height))
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target, quality=92)
    return target


def concat(paths: list[str], out_path: str) -> Path:
    """Decode each clip and re-encode the frames in order."""
    if not paths:
        raise ValueError("No input videos")
    first = av.open(paths[0])
    first_stream = first.streams.video[0]
    width, height = first_stream.width, first_stream.height
    rate = first_stream.average_rate or 30
    first.close()

    output = av.open(out_path, mode="w")
    stream = output.add_stream("libx264", rate=rate)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "20", "preset": "medium"}
    time_base = Fraction(1, rate)
    stream.codec_context.time_base = time_base
    stream.codec_context.framerate = rate

    frame_index = 0
    for path in paths:
        with av.open(path) as container:
            video_stream = container.streams.video[0]
            for frame in container.decode(video_stream):
                # The encoder needs an explicit, monotonic timestamp; leaving
                # pts unset makes every packet share the same time and the MP4
                # muxer rejects the stream.
                frame.pts = frame_index
                frame.time_base = time_base
                frame_index += 1
                for packet in stream.encode(frame):
                    output.mux(packet)
    for packet in stream.encode():
        output.mux(packet)
    output.close()
    return Path(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["probe", "extract", "sheet", "concat"])
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--out", default="")
    parser.add_argument("--times", default="")
    parser.add_argument("--count", type=int, default=9)
    args = parser.parse_args()

    if args.command == "probe":
        for path in args.paths:
            print(path, probe(path))
    elif args.command == "extract":
        times = [float(value) for value in args.times.split(",") if value.strip()]
        print(extract(args.paths[0], args.out, times))
    elif args.command == "sheet":
        print(contact_sheet(args.paths[0], args.out, count=args.count))
    elif args.command == "concat":
        print(concat(args.paths, args.out))


if __name__ == "__main__":
    main()
