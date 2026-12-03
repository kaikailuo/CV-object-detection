"""Observe native OpenCV ungrouped windows and audit localization/evaluation offline."""

# ruff: noqa: E501 -- Keep recorded protocol prose intact.
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from validation_ped_diag_core import dump, hogs, image_write, sha

# isort: split

import cv2
import numpy as np

from cv_object_detection.core.models import BoundingBox, Detection
from cv_object_detection.datasets.inria_person import load_inria_full_image_split, read_inria_image
from cv_object_detection.detection.third_party.hog_svm_pedestrian import (
    HogSvmPedestrianConfig,
    HogSvmPedestrianDetector,
)
from cv_object_detection.evaluation.pedestrian_metrics import evaluate_full_image_detections
from cv_object_detection.postprocessing.nms import compute_iou_matrix, greedy_nms


def boxes(dets):
    return np.array([[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in dets]).reshape(-1, 4)


def summarize_matrix(matrix, scores, threshold):
    if not len(matrix):
        return np.zeros(matrix.shape[1]), np.full(matrix.shape[1], -1e6)
    chosen = matrix[np.array(scores) >= threshold]
    if not len(chosen):
        return np.zeros(matrix.shape[1]), np.full(matrix.shape[1], -1e6)
    max_iou = chosen.max(axis=0)
    chosen_scores = np.array(scores)[np.array(scores) >= threshold]
    compatible_scores = np.where(chosen >= 0.5, chosen_scores[:, None], -1e6).max(axis=0)
    return max_iou, compatible_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    samples = load_inria_full_image_split(args.dataset, include_negatives=False)
    # Selection uses annotations only, before any score is observed.
    groups = {"edge": [], "small": [], "multiple": [], "normal": []}
    for sample in samples:
        gt = sample.ground_truth
        objs = gt.objects
        edge = any(
            min(o.bbox.x1, o.bbox.y1, gt.width - o.bbox.x2, gt.height - o.bbox.y2) < 16
            for o in objs
        )
        small = any(o.bbox.y2 - o.bbox.y1 < 128 for o in objs)
        groups[
            "edge" if edge else "small" if small else "multiple" if len(objs) > 1 else "normal"
        ].append(sample)
    selected = []
    for group in groups.values():
        group.sort(
            key=lambda s: __import__("hashlib")
            .sha256(("20261203:" + s.image_id).encode())
            .hexdigest()
        )
        selected.extend(group[:25])
    remaining = [s for s in samples if s not in selected]
    remaining.sort(
        key=lambda s: __import__("hashlib").sha256(("20261203:" + s.image_id).encode()).hexdigest()
    )
    selected.extend(remaining[: 100 - len(selected)])
    selected.sort(key=lambda s: s.image_id)
    with np.load(args.calibration) as data:
        margins = {
            k: float(data[k])
            for k in ("shrink_left", "shrink_right", "shrink_top", "shrink_bottom")
        }
    cal = HogSvmPedestrianDetector(HogSvmPedestrianConfig(**margins))
    hog = hogs()[0]
    frozen = {
        "sample_count": len(selected),
        "selection": "annotation strata edge<16px, small<128px, multiple, normal, each25 capped; fill hash(seed20261203:id)",
        "hit_threshold": -0.8,
        "evaluation_threshold": 0,
        "padding": [8, 8],
        "win_stride": [8, 8],
        "scale": 1.05,
        "native_all_threshold": -1e6,
        "native_group_threshold": 0,
        "nms_iou": 0.45,
        "calibration": str(args.calibration),
        "calibration_sha256": sha(args.calibration),
        "margins": margins,
        "samples": [s.image_id for s in selected],
    }
    dump(out / "stages_frozen_config.json", frozen)
    all_records = []
    gt_records = []
    pred_sets = {
        k: [] for k in ["raw_ge_minus08", "cal_ge_minus08", "nms_raw", "nms_cal", "opencv_group2"]
    }
    for i, sample in enumerate(selected):
        image = read_inria_image(sample.image_path)
        gt = sample.ground_truth
        rects, weights = hog.detectMultiScale(
            image, hitThreshold=-1e6, winStride=(8, 8), padding=(8, 8), scale=1.05, groupThreshold=0
        )
        weights = np.asarray(weights).ravel()
        raw = []
        calibrated = []
        filtered_weights = []
        for (x, y, w, h), score in zip(rects, weights, strict=True):
            raw_box = cal._calibrate_and_clamp_box(
                float(x), float(y), float(x + w), float(y + h), gt.width, gt.height
            )
            # Above uses actual calibration; raw separately matches production clamp.
            raw_coord = BoundingBox(
                max(0, float(x)),
                max(0, float(y)),
                min(gt.width, float(x + w)),
                min(gt.height, float(y + h)),
            )
            if raw_box is not None:
                raw.append(Detection("person", raw_coord, float(score), "svm_decision", "stages"))
                calibrated.append(
                    Detection("person", raw_box, float(score), "svm_decision", "stages")
                )
                filtered_weights.append(float(score))
        raw_array, cal_array = boxes(raw), boxes(calibrated)
        gt_array = np.array([[o.bbox.x1, o.bbox.y1, o.bbox.x2, o.bbox.y2] for o in gt.objects])
        mat_raw = compute_iou_matrix(raw_array, gt_array)
        mat_cal = compute_iou_matrix(cal_array, gt_array)
        score_array = np.array(filtered_weights)
        accepted_raw = [d for d in raw if d.score >= -0.8]
        accepted_cal = [d for d in calibrated if d.score >= -0.8]
        nms_raw = greedy_nms(accepted_raw, iou_threshold=0.45)
        nms_cal = greedy_nms(accepted_cal, iou_threshold=0.45)
        rect2, w2 = hog.detectMultiScale(
            image, hitThreshold=0, winStride=(8, 8), padding=(8, 8), scale=1.05, groupThreshold=2
        )
        grouped = [
            Detection(
                "person",
                BoundingBox(float(x), float(y), float(x + w), float(y + h)),
                float(s),
                "svm_decision",
                "stages",
            )
            for (x, y, w, h), s in zip(rect2, np.asarray(w2).ravel(), strict=True)
        ]
        stages = {
            "raw_ge_minus08": accepted_raw,
            "cal_ge_minus08": accepted_cal,
            "nms_raw": nms_raw,
            "nms_cal": nms_cal,
            "opencv_group2": grouped,
        }
        for key, dets in stages.items():
            pred_sets[key].append(dets)
        matrices = {"all_raw": mat_raw, "all_cal": mat_cal}
        for key, dets in stages.items():
            matrices[key] = compute_iou_matrix(boxes(dets), gt_array)
        for j, obj in enumerate(gt.objects):
            rec = {
                "image_id": sample.image_id,
                "gt_index": j,
                "gt_box": gt_array[j].tolist(),
                "height": obj.bbox.y2 - obj.bbox.y1,
                "width": obj.bbox.x2 - obj.bbox.x1,
                "edge": min(
                    obj.bbox.x1, obj.bbox.y1, gt.width - obj.bbox.x2, gt.height - obj.bbox.y2
                )
                < 16,
                "people_in_image": len(gt.objects),
                "stages": {},
            }
            for key, mat in matrices.items():
                rec["stages"][key] = {
                    "best_iou": float(mat[:, j].max()) if len(mat) else 0,
                    "covering_candidates": int(np.sum(mat[:, j] >= 0.5)),
                }
            for key, mat in [("all_raw", mat_raw), ("all_cal", mat_cal)]:
                for thr in [-1e6, -0.8, 0]:
                    max_iou, score = summarize_matrix(mat, score_array, thr)
                    rec["stages"][key + f"_score_ge_{thr}"] = {
                        "best_iou": float(max_iou[j]),
                        "max_compatible_score": float(score[j]),
                    }
            if rec["stages"]["all_cal"]["best_iou"] < 0.5:
                reason = "native_returned_window_geometry_no_calibrated_iou50"
            elif rec["stages"]["all_cal_score_ge_-0.8"]["best_iou"] < 0.5:
                reason = "svm_below_candidate_minus08"
            elif rec["stages"]["nms_cal"]["best_iou"] < 0.5:
                reason = "nms_removes_covering_candidate"
            elif rec["stages"]["all_cal_score_ge_0"]["best_iou"] < 0.5:
                reason = "default_score_zero_rejects_all_covering_candidates"
            else:
                reason = "covered_after_calibrated_nms_candidate_threshold"
            rec["primary_observed_stage"] = reason
            gt_records.append(rec)
        all_records.append(
            {
                "image_id": sample.image_id,
                "source": str(sample.image_path),
                "sha256": sha(sample.image_path),
                "annotation": str(sample.annotation_path),
                "annotation_sha256": sha(sample.annotation_path),
                "native_returned_windows": len(raw),
                "score_ge_minus08": len(accepted_raw),
                "nms_raw": len(nms_raw),
                "nms_cal": len(nms_cal),
                "grouped": len(grouped),
            }
        )
        if i < 16:
            # Matched score-ranked examples show the same candidate geometry before/after calibration.
            canvas = image.copy()
            for o in gt.objects:
                b = o.bbox
                cv2.rectangle(
                    canvas,
                    (round(b.x1), round(b.y1)),
                    (round(b.x2) - 1, round(b.y2) - 1),
                    (0, 255, 0),
                    2,
                )
            for d in nms_raw[:8]:
                b = d.bbox
                cv2.rectangle(
                    canvas,
                    (round(b.x1), round(b.y1)),
                    (round(b.x2) - 1, round(b.y2) - 1),
                    (255, 80, 20),
                    1,
                )
            for d in nms_cal[:8]:
                b = d.bbox
                cv2.rectangle(
                    canvas,
                    (round(b.x1), round(b.y1)),
                    (round(b.x2) - 1, round(b.y2) - 1),
                    (0, 50, 255),
                    2,
                )
            image_write(out / "cases" / (sample.image_path.stem + "_gt_raw_cal.jpg"), canvas)
        if i % 10 == 0:
            print(f"stages {i + 1}/{len(selected)} all windows={len(raw)}", flush=True)
    results = {}
    for key, preds in pred_sets.items():
        result = evaluate_full_image_detections(
            key, [s.ground_truth for s in selected], preds, [], default_score_threshold=0
        )
        results[key] = {k: v for k, v in asdict(result).items() if not isinstance(v, np.ndarray)}
    aggregate = {
        "images": len(selected),
        "gt": len(gt_records),
        "stage_counts": {},
        "primary_reasons": {},
        "full_image_metrics_positive_subset": results,
        "limitations": [
            "Native detectMultiScale(groupThreshold=0, hitThreshold=-1e6) returns rounded/clipped output windows; internal preclip grid or exact pyramid context is not separately exposed.",
            "Coverage counts are per-GT oracle coverage, not one-to-one detections; final TP separately evaluated.",
            "No explicit occlusion labels exist in this adapter; no fabricated occlusion stratum.",
            "This100-positive diagnostic subset is not the full741-image benchmark; FPPI uses100 positive images only.",
        ],
    }
    for r in gt_records:
        reason = r["primary_observed_stage"]
        aggregate["primary_reasons"][reason] = aggregate["primary_reasons"].get(reason, 0) + 1
        for key, val in r["stages"].items():
            aggregate["stage_counts"][key] = aggregate["stage_counts"].get(key, 0) + int(
                val["best_iou"] >= 0.5
            )
    dump(out / "stage_image_records.json", all_records)
    dump(out / "stage_gt_records.json", gt_records)
    dump(out / "stage_summary.json", aggregate)
    print(json.dumps(aggregate, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
