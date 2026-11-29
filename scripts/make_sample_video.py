"""Make a short slideshow video from the sample for pipeline smoke testing only."""

import argparse
import json
import logging
from pathlib import Path

import cv2

from cv_object_detection.visualization.opencv_renderer import read_image

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=ROOT / "data/samples/voc2007")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/sample_slideshow.avi")
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    entries = json.loads((args.sample / "manifest.json").read_text(encoding="utf-8"))["images"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"MJPG"), 5, (640, 480))
    try:
        if not writer.isOpened():
            raise OSError(f"Cannot create video: {args.output}")
        for entry in entries[: args.limit]:
            image = read_image(args.sample / entry["image"])
            # This slideshow is only an input fixture, not an annotated evaluation video.
            writer.write(cv2.resize(image, (640, 480)))
    finally:
        writer.release()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.info("Saved sample slideshow (5 FPS, 640x480): %s", args.output)


if __name__ == "__main__":
    main()
