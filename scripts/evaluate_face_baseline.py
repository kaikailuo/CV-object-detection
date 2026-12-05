"""Evaluate a fixed face detector configuration; provisional boxes require opt-in."""

import argparse
import json
import logging
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from cv_object_detection.core.models import BoundingBox
from cv_object_detection.datasets.face_evaluation import match_boxes
from cv_object_detection.datasets.mit_cmu import BOX_PROTOCOL, sha256
from cv_object_detection.detection.third_party.ipol_face import IPOLFaceDetector
from cv_object_detection.detection.third_party.opencv_haar import HaarConfig, OpenCVHaarFaceDetector
from cv_object_detection.visualization.opencv_renderer import draw_box, read_image, write_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/mit_cmu"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detector", choices=("opencv", "ipol"), default="opencv")
    parser.add_argument("--allow-derived-boxes", action="store_true")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--preview-count", type=int, default=6)
    parser.add_argument("--scale-factor", type=float, default=1.1)
    parser.add_argument("--min-neighbors", type=int, default=3)
    parser.add_argument("--min-size", type=int, default=24)
    parser.add_argument("--equalize-hist", action="store_true")
    parser.add_argument("--ipol-executable", type=Path)
    parser.add_argument("--runtime-dir", type=Path)
    parser.add_argument("--ipol-mode", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if (
        args.output.exists()
        or args.repeats < 1
        or args.warmup < 0
        or args.preview_count < 0
        or (args.limit is not None and args.limit < 1)
        or not 0 < args.iou <= 1
    ):
        parser.error("Invalid count/IoU, or output directory already exists")
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["box_protocol"] != BOX_PROTOCOL or not args.allow_derived_boxes:
        parser.error("Only provisional landmark boxes supported; pass --allow-derived-boxes")
    entries = manifest["images"][: args.limit]
    if not entries:
        parser.error("Empty dataset")
    if args.detector == "opencv":
        detector = OpenCVHaarFaceDetector(
            HaarConfig(
                args.scale_factor, args.min_neighbors, (args.min_size,) * 2, args.equalize_hist
            )
        )
    else:
        if args.ipol_executable is None:
            parser.error("IPOL requires --ipol-executable")
        detector = IPOLFaceDetector(
            args.ipol_executable, mode=args.ipol_mode, runtime_dir=args.runtime_dir
        )
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True)
    durations, totals = [], {"tp": 0, "fp": 0, "fn": 0}
    started = perf_counter()
    try:
        detector.load()
        load_seconds = perf_counter() - started
        for _ in range(args.warmup):
            detector.detect(read_image(args.dataset / entries[0]["image"]))
        with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            for index, entry in enumerate(entries):
                path = args.dataset / entry["image"]
                if sha256(path) != entry["image_sha256"]:
                    raise ValueError(f"Image hash mismatch: {path}")
                image = read_image(path)
                if image.shape[:2] != (entry["height"], entry["width"]):
                    raise ValueError(f"Image dimensions mismatch: {path}")
                samples = []
                for _ in range(args.repeats):
                    started = perf_counter()
                    predictions = detector.detect(image)
                    samples.append(perf_counter() - started)
                durations.extend(samples)
                truth = [BoundingBox(*face["bbox"]) for face in entry["faces"]]
                matches = match_boxes([d.bbox for d in predictions], truth, args.iou)
                for key in totals:
                    totals[key] += matches[key]
                record = {
                    "image_id": entry["image_id"],
                    "seconds": samples,
                    "predictions": [asdict(d) for d in predictions],
                    **matches,
                }
                stream.write(json.dumps(record) + "\n")
                if index < args.preview_count:
                    for box in truth:
                        draw_box(image, box, "GT-derived UNREVIEWED")
                    for prediction in predictions:
                        draw_box(image, prediction.bbox, args.detector)
                    write_image(args.output / "previews" / f"{index:03d}.png", image)
                logging.info(
                    "%d/%d %s TP=%d FP=%d FN=%d",
                    index + 1,
                    len(entries),
                    entry["image_id"],
                    matches["tp"],
                    matches["fp"],
                    matches["fn"],
                )
    finally:
        detector.release()
    tp, fp, fn = (totals[key] for key in ("tp", "fp", "fn"))
    # Source-only course exports have no Git metadata; hashes remain authoritative.
    from run_haar_prototype import git_identity

    revision = git_identity("rev-parse", "HEAD")
    dirty = git_identity("status", "--porcelain")
    report = {
        "status": "exploratory_unreviewed_boxes_not_paper_reproduction",
        "dataset_manifest_sha256": sha256(manifest_path),
        "box_protocol": BOX_PROTOCOL,
        "image_ids": [e["image_id"] for e in entries],
        "image_count": len(entries),
        "iou_threshold": args.iou,
        "matching": "maximum_cardinality_one_to_one",
        "metrics": {
            **totals,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "fppi": fp / len(entries),
        },
        "timing": {
            "load_seconds": load_seconds,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "sample_count": len(durations),
            "mean_ms": float(np.mean(durations) * 1000),
            "p95_ms": float(np.percentile(durations, 95) * 1000),
            "throughput_fps": len(durations) / sum(durations),
            "scope": "detector.detect only; IPOL includes subprocess/PNG/model load/all modes",
            "excludes": "dataset decoding/hash, matching, previews, warmup, outer load",
        },
        "environment": {
            "python": sys.version,
            "os": platform.platform(),
            "cpu": platform.processor(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "opencv_threads": cv2.getNumThreads(),
        },
        "git_revision": revision,
        "git_dirty": bool(dirty) if dirty is not None else None,
        "detector": detector.metadata(),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
