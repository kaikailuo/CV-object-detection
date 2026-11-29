"""Render Ground Truth only. These boxes are annotations, not predictions."""

import argparse
import json
import logging
from pathlib import Path

import cv2

from cv_object_detection.datasets.voc import load_voc_xml
from cv_object_detection.visualization.opencv_renderer import draw_box, read_image, write_image

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=ROOT / "data/samples/voc2007")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/voc2007_ground_truth")
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    manifest = json.loads((args.sample / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["images"][: args.limit]:
        gt = load_voc_xml(args.sample / entry["annotation"])
        image = read_image(args.sample / entry["image"])
        if image.shape[:2] != (gt.height, gt.width):
            raise ValueError(f"Image/XML dimensions disagree: {gt.image_id}")
        for obj in gt.objects:
            flags = (" difficult" if obj.difficult else "") + (
                " truncated" if obj.truncated else ""
            )
            draw_box(image, obj.bbox, f"GT {obj.class_name}{flags}")
        cv2.putText(
            image,
            "GROUND TRUTH (not prediction)",
            (5, image.shape[0] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )
        path = args.output / f"{gt.image_id}_gt.jpg"
        write_image(path, image)
        logging.info("Saved Ground Truth preview: %s", path)


if __name__ == "__main__":
    main()
