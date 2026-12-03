"""Frozen V0/V1/V2 reproduction; never loads or trains V3/V4/V5 weights."""

from __future__ import annotations

# ruff: noqa: E402 -- Set library thread limits before importing numeric runtimes.
import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import cv2
import numpy as np

from cv_object_detection.core.models import BoundingBox, Detection
from cv_object_detection.datasets.inria_person import load_inria_full_image_split, read_inria_image
from cv_object_detection.detection.third_party.hog_svm_pedestrian import (
    HogSvmPedestrianConfig,
    HogSvmPedestrianDetector,
    create_opencv_daimler_baseline_config,
    create_opencv_default_baseline_config,
)
from cv_object_detection.evaluation.pedestrian_metrics import evaluate_full_image_detections
from cv_object_detection.postprocessing.nms import compute_iou_matrix, greedy_nms

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/algorithm_validation/20261203_validation_01/pedestrian_inria"
HISTORICAL = (0.2095, 0.2095, 0.0797, 0.1252)
CALIB = ROOT / "data/processed/pedestrian_models/train_box_calibration.npz"


def clean(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=clean), encoding="utf-8"
    )


def calibration():
    with np.load(CALIB, allow_pickle=False) as z:
        return tuple(
            float(z[k]) for k in ("shrink_left", "shrink_right", "shrink_top", "shrink_bottom")
        )


def frozen_configs():
    """Internal NMS is part of detector; downstream pipeline must use validating pass-through."""
    v1a = HogSvmPedestrianConfig(
        detector_id="V1a",
        hit_threshold=-0.8,
        final_threshold=0,
        nms_method="greedy",
        nms_iou_threshold=0.45,
    )
    margins = dict(
        zip(
            ("shrink_left", "shrink_right", "shrink_top", "shrink_bottom"),
            calibration(),
            strict=True,
        )
    )
    v1b = replace(v1a, detector_id="V1b", **margins)
    v1c = replace(
        v1b, detector_id="V1c", scale=1.03, border_pad_ratio=0.06, nms_method="weighted_cluster"
    )
    return {
        "V0": create_opencv_default_baseline_config(detector_id="V0"),
        "V0_Daimler": create_opencv_daimler_baseline_config(detector_id="V0_Daimler"),
        "V0_official_gamma_true": replace(
            create_opencv_default_baseline_config(),
            detector_id="V0_official_gamma_true",
            gamma_correction=True,
        ),
        "V1a": v1a,
        "V1b": v1b,
        "V1c": v1c,
        "V2b": replace(v1c, detector_id="V2b", preprocess_mode="gamma"),
        "V2c": replace(v1c, detector_id="V2c", preprocess_mode="clahe_lab"),
        "V2d": replace(v1c, detector_id="V2d", preprocess_mode="gaussian"),
    }


class CapturingDetector(HogSvmPedestrianDetector):
    """Observe restored raw proposals without replacing OpenCV's sliding-window algorithm."""

    def detect(self, image):
        self.raw_boxes = []
        return super().detect(image)

    def _calibrate_and_clamp_box(self, x1, y1, x2, y2, w, h):
        box = super()._calibrate_and_clamp_box(x1, y1, x2, y2, w, h)
        if box is not None:
            self.raw_boxes.append([x1, y1, x2, y2])
        return box


def serialized(preds):
    return [{"bbox": list(vars(d.bbox).values()), "score": d.score} for d in preds]


def reconstruct(items, name):
    return [
        Detection("person", BoundingBox(*d["bbox"]), d["score"], "svm_decision", name)
        for d in items
    ]


def transform(items, margins, w, h, name, *, raw=False):
    result = []
    for d in items:
        x1, y1, x2, y2 = d.get("raw_bbox", d["bbox"]) if raw else d["bbox"]
        bw, bh = x2 - x1, y2 - y1
        box = [
            max(0.0, x1 + bw * margins[0]),
            max(0.0, y1 + bh * margins[2]),
            min(float(w), x2 - bw * margins[1]),
            min(float(h), y2 - bh * margins[3]),
        ]
        if box[2] - box[0] >= 1 and box[3] - box[1] >= 1:
            result.append(Detection("person", BoundingBox(*box), d["score"], "svm_decision", name))
    return result


def raw_pass(samples, dataset_root):
    path = OUT / "predictions/raw_v1a.jsonl"
    if path.exists():
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if len(records) == len(samples) and all(
            r["image_id"] == s.image_id for r, s in zip(records, samples, strict=True)
        ):
            return records
    detector = CapturingDetector(
        replace(frozen_configs()["V1a"], nms_method="none", detector_id="raw_v1a")
    )
    detector.load()
    records = []
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("w", encoding="utf-8") as f:
            for i, s in enumerate(samples):
                image = read_inria_image(s.image_path)
                t = time.perf_counter()
                preds = detector.detect(image)
                ms = (time.perf_counter() - t) * 1000
                ds = serialized(preds)
                assert len(ds) == len(detector.raw_boxes)
                for d, b in zip(ds, detector.raw_boxes, strict=True):
                    d["raw_bbox"] = b
                record = {
                    "image_id": s.image_id,
                    "width": image.shape[1],
                    "height": image.shape[0],
                    "latency_ms": ms,
                    "detections": ds,
                }
                f.write(json.dumps(record) + "\n")
                f.flush()
                records.append(record)
                if i % 100 == 0:
                    logging.info("raw_v1a %d/%d", i + 1, len(samples))
    finally:
        detector.release()
    return records


def evaluate(name, samples, preds, latencies, threshold):
    result = evaluate_full_image_detections(
        name,
        [s.ground_truth for s in samples],
        preds,
        latencies,
        default_score_threshold=threshold,
        warmup_frames=5,
    )
    save(OUT / "results" / f"{name}.json", asdict(result))
    per_gt = []
    for s, ds in zip(samples, preds, strict=True):
        g = np.array([list(vars(o.bbox).values()) for o in s.ground_truth.objects]).reshape(-1, 4)
        p = np.array([list(vars(d.bbox).values()) for d in ds if (d.score or 0) >= 0]).reshape(
            -1, 4
        )
        ious = compute_iou_matrix(p, g)
        best = ious.max(axis=0) if len(p) else np.zeros(len(g))
        for j, v in enumerate(best):
            record = {"image_id": s.image_id, "gt_index": j, "best_output_iou_at_score0": float(v)}
            if len(p):
                b = p[np.argmax(ious[:, j])]
                gt = g[j]
                record.update(
                    center_error_relative_height=float(
                        np.linalg.norm((b[:2] + b[2:] - gt[:2] - gt[2:]) / 2) / (gt[3] - gt[1])
                    ),
                    width_ratio=float((b[2] - b[0]) / (gt[2] - gt[0])),
                    height_ratio=float((b[3] - b[1]) / (gt[3] - gt[1])),
                )
            per_gt.append(record)
    save(OUT / "results" / f"{name}_localization.json", per_gt)
    logging.info(
        "%s AP=%.4f MR=%.4f recall0=%.4f",
        name,
        result.ap_50,
        result.log_avg_miss_rate,
        result.default_point.recall,
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=OUT / "dataset/INRIAPerson")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.FileHandler(OUT / "experiments.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    samples = load_inria_full_image_split(args.dataset_root, "Test", include_negatives=True)
    if len(samples) != 741:
        raise ValueError("This frozen reproduction requires the complete 741-image Test split")
    save(
        OUT / "IMAGE_INDEX.json",
        [
            {
                "image_id": s.image_id,
                "image_path": s.image_path.relative_to(ROOT).as_posix(),
                "positive": s.is_positive,
                "width": s.ground_truth.width,
                "height": s.ground_truth.height,
                "gt_boxes": [list(vars(o.bbox).values()) for o in s.ground_truth.objects],
            }
            for s in samples
        ],
    )
    configs = frozen_configs()
    save(OUT / "FROZEN_CONFIGS.json", {k: asdict(v) for k, v in configs.items()})
    save(
        OUT / "environment.json",
        {
            "python": sys.version,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "opencv_threads": cv2.getNumThreads(),
            "blas_threads": 1,
            "timing": "exploratory, concurrent experiments; not final performance",
            "command": sys.argv,
            "dataset_root": args.dataset_root,
            "images": len(samples),
            "positive_images": sum(s.is_positive for s in samples),
            "GT": sum(len(s.ground_truth.objects) for s in samples),
        },
    )
    save(
        OUT / "calibration_provenance.json",
        {
            "path": CALIB.relative_to(ROOT),
            "sha256": hashlib.sha256(CALIB.read_bytes()).hexdigest(),
            "values": calibration(),
            "historical_document_values": HISTORICAL,
            "npz_fields": {k: v.tolist() for k, v in np.load(CALIB, allow_pickle=False).items()},
            "scope": (
                "Existing historical Train calibration, not newly recomputed; code and md "
                "state 614 Train images/989 matches. Source images and original execution "
                "log not locally available; provenance only partially verified."
            ),
        },
    )
    results = []
    raw = raw_pass(samples, args.dataset_root)
    variants = {
        k: []
        for k in (
            "V1a",
            "geometry_after_nms_historical",
            "geometry_after_nms_existing_npz",
            "V1b_historical",
            "V1b",
        )
    }
    for r in raw:
        base = greedy_nms(reconstruct(r["detections"], "V1a"), iou_threshold=0.45)
        variants["V1a"].append(base)
        for name, margins in [("historical", HISTORICAL), ("existing_npz", calibration())]:
            variants["geometry_after_nms_" + name].append(
                transform(serialized(base), margins, r["width"], r["height"], name)
            )
            full = greedy_nms(
                transform(r["detections"], margins, r["width"], r["height"], name, raw=True),
                iou_threshold=0.45,
            )
            variants["V1b_historical" if name == "historical" else "V1b"].append(full)
    for name, preds in variants.items():
        with (OUT / "predictions" / f"{name}.jsonl").open("w") as f:
            for s, ds in zip(samples, preds, strict=True):
                f.write(json.dumps({"image_id": s.image_id, "detections": serialized(ds)}) + "\n")
        results.append(evaluate(name, samples, preds, [r["latency_ms"] for r in raw], 0.0))
    for name, config in configs.items():
        if name in ("V1a", "V1b"):
            continue
        path = OUT / "predictions" / f"{name}.jsonl"
        existing = (
            [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            if path.exists()
            else []
        )
        if len(existing) == len(samples) and all(
            r["image_id"] == sample.image_id for r, sample in zip(existing, samples, strict=True)
        ):
            preds = [reconstruct(r["detections"], name) for r in existing]
            lat = [r["latency_ms"] for r in existing]
        else:
            detector = HogSvmPedestrianDetector(config)
            detector.load()
            if name == "V0_official_gamma_true":
                detector._hog = cv2.HOGDescriptor()
                detector._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            preds = []
            lat = []
            try:
                with path.open("w") as f:
                    for i, s in enumerate(samples):
                        image = read_inria_image(s.image_path)
                        t = time.perf_counter()
                        ds = detector.detect(image)
                        ms = (time.perf_counter() - t) * 1000
                        preds.append(ds)
                        lat.append(ms)
                        f.write(
                            json.dumps(
                                {
                                    "image_id": s.image_id,
                                    "latency_ms": ms,
                                    "detections": serialized(ds),
                                }
                            )
                            + "\n"
                        )
                        f.flush()
                        if i % 100 == 0:
                            logging.info("%s %d/%d", name, i + 1, len(samples))
            finally:
                detector.release()
        results.append(evaluate(name, samples, preds, lat, None if name.startswith("V0") else 0.0))
    rows = []
    for r in results:
        d = r.default_point
        rows.append(
            {
                "name": r.experiment_name,
                "images": r.num_images,
                "gt": r.total_ground_truths,
                "ap50": r.ap_50,
                "mr_minus2": r.log_avg_miss_rate,
                "tp0": d.tp,
                "fp0": d.fp,
                "fn0": d.fn,
                "precision0": d.precision,
                "recall0": d.recall,
                "f10": d.f1_score,
                "fppi0": d.fppi_all,
                "fppi_negative0": d.fppi_neg_only,
                "best_f1": r.best_f1_point.f1_score,
                "best_f1_test_threshold": r.best_f1_point.score_threshold,
                "exploratory_detection_ms": r.mean_latency_ms,
            }
        )
    with (OUT / "experiment_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    save(OUT / "DONE.json", {"configurations": len(rows), "images": len(samples)})


if __name__ == "__main__":
    main()
