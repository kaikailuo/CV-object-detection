"""Frozen, independent V0 diagnostic experiments; never trains or loads V3/V4/V5."""

# ruff: noqa: E402, E501 -- Thread limits precede numerical imports; protocol prose is retained.
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import cv2
import numpy as np

from cv_object_detection.core.models import BoundingBox, Detection, GroundTruth, GroundTruthObject
from cv_object_detection.datasets.inria_person import (
    extract_center_64x128,
    load_inria_cropped_positive_windows,
    parse_inria_annotation,
    read_inria_image,
)
from cv_object_detection.detection.third_party.hog_svm_pedestrian import (
    HogSvmPedestrianConfig,
    HogSvmPedestrianDetector,
)
from cv_object_detection.evaluation.pedestrian_metrics import (
    evaluate_full_image_detections,
    evaluate_per_window_fppw,
)
from cv_object_detection.postprocessing.nms import compute_box_iou

cv2.setNumThreads(2)
SEED = 20261203


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_write(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(path)
    path.write_bytes(encoded.tobytes())


def hogs():
    detector = HogSvmPedestrianDetector(HogSvmPedestrianConfig(gamma_correction=False))
    detector.load()
    false = detector._hog
    official = cv2.HOGDescriptor()
    official.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    assert false is not None and not false.gammaCorrection and official.gammaCorrection
    return [false, official]


def audit(out):
    """Hand-computable cases test implementation, without modifying production evaluation."""
    from diagnosis_eval import match_image

    box = BoundingBox(0, 0, 10, 10)
    touching = BoundingBox(10, 0, 20, 10)
    assert compute_box_iou(box, touching) == 0
    assert compute_box_iou(box, BoundingBox(5, 0, 15, 10)) == 1 / 3
    text = """Image filename : "test.png"
Image size (X x Y x C) : 20 x 20 x 3
Bounding box for object 1 "PASperson" (Xmin, Ymin) - (Xmax, Ymax) : (1, 1) - (10, 10)
"""
    assert parse_inria_annotation(text).objects[0].bbox == box
    gt = GroundTruth("p", "p.png", 30, 30, (GroundTruthObject("person", box),))
    neg = GroundTruth("n", "n.png", 30, 30, ())

    def d(b, s):
        return Detection("person", b, s, "svm_decision", "audit")

    result = evaluate_full_image_detections(
        "audit",
        [gt, neg],
        [[d(box, 0.8), d(box, 0.7)], [d(touching, 0.9)]],
        [0, 0],
        default_score_threshold=0.75,
    )
    # Global order: FP .9, TP .8, duplicate FP .7 => AP=1/2, threshold .75=>1TP 1FP.
    assert result.ap_50 == 0.5
    assert (result.default_point.tp, result.default_point.fp, result.default_point.fn) == (1, 1, 0)
    assert result.default_point.fppi_all == 0.5 and result.default_point.fppi_neg_only == 1
    # At <=.1 FPPI no operating point reaches TP => MR=1 at 8 of the 9 refs, final ref MR=0.
    expected_mr = math.exp(math.log(1e-6) * 2 / 9)
    # Here FPPI=.5 is accepted at reference .5623 and 1.0, both with zero MR.
    assert abs(result.log_avg_miss_rate - expected_mr) < 1e-12
    tied = evaluate_per_window_fppw("ties", [1, 0.8, 0.7], [0.9, 0.9, 0.1], 10000)
    actual_fp = int(np.sum(np.array([0.9, 0.9, 0.1]) >= tied.threshold_at_1e4))
    assert actual_fp == 2  # target allows only 1: ties make historical method exceed budget.
    # Crowded case: second detection overlaps already-matched A more than unmatched B.
    a, b = box, BoundingBox(4, 0, 14, 10)
    second = BoundingBox(1, 0, 11, 10)
    crowded_gt = GroundTruth(
        "crowd", "c.png", 30, 30, (GroundTruthObject("person", a), GroundTruthObject("person", b))
    )
    crowded = evaluate_full_image_detections(
        "crowded", [crowded_gt], [[d(a, 2), d(second, 1)]], [0]
    )
    voc = match_image(
        {"objects": [{"bbox": [0, 0, 10, 10]}, {"bbox": [4, 0, 14, 10]}]},
        [{"bbox": [0, 0, 10, 10], "score": 2}, {"bbox": [1, 0, 11, 10], "score": 1}],
    )
    assert crowded.default_point.tp == 2 and voc["tp"] == 1
    # VOC helper consumes supplied order. Low score first can turn highest-score exact box into FP.
    ordered = match_image(
        {"objects": [{"bbox": [0, 0, 10, 10]}]},
        [{"bbox": [0, 0, 10, 10], "score": 0.1}, {"bbox": [0, 0, 10, 10], "score": 0.9}],
    )
    assert ordered["flags"] == ["tp", "fp"]
    record = {
        "status": "PASS: hand calculations and protocol differences confirmed",
        "half_open_touching_iou": 0,
        "half_overlap_iou": 1 / 3,
        "one_based_conversion": [0, 0, 10, 10],
        "global_sort_duplicate_ap": result.ap_50,
        "default_point": asdict(result.default_point),
        "mr2_measured": result.log_avg_miss_rate,
        "mr2_hand_expected": expected_mr,
        "mr2_reference_points": np.logspace(-2, 0, 9).tolist(),
        "fppw_tie_counterexample": {
            "target": 1e-4,
            "negative_windows": 10000,
            "threshold": tied.threshold_at_1e4,
            "actual_fp": actual_fp,
            "actual_fppw": 0.0002,
        },
        "crowded_protocol_difference": {"inria_unmatched_max_tp": 2, "voc_all_max_tp": 1},
        "voc_input_order_required": ordered["flags"],
        "production_files_modified": False,
    }
    dump(out / "evaluation_audit.json", record)
    print(json.dumps(record), flush=True)


def score_locations(hog, image, locations):
    features = hog.compute(image, winStride=(8, 8), padding=(0, 0), locations=locations)
    features = np.asarray(features, np.float32).reshape(len(locations), -1)
    weights = cv2.HOGDescriptor_getDefaultPeopleDetector().ravel().astype(np.float64)
    assert features.shape[1] == len(weights) - 1 == 3780
    return features.astype(np.float64) @ weights[:-1] + weights[-1]


def stats(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    values = np.r_[pos, neg]
    order = np.argsort(-values, kind="stable")
    labels = np.r_[np.ones(len(pos)), np.zeros(len(neg))][order]
    sorted_scores = values[order]
    keep = np.r_[sorted_scores[:-1] != sorted_scores[1:], True]
    tpr = np.r_[0, np.cumsum(labels)[keep] / len(pos)]
    fpr = np.r_[0, np.cumsum(1 - labels)[keep] / len(neg)]
    auc = float(np.trapezoid(tpr, fpr))
    points = []
    for budget in [1e-4, 1e-3, 1e-2, 0.1]:
        allowed = int(np.floor(budget * len(neg)))
        unique = np.unique(neg)[::-1]
        counts = len(neg) - np.searchsorted(np.sort(neg), unique[: allowed + 2], side="left")
        valid = np.where(counts <= allowed)[0]
        threshold = (
            float(unique[valid[-1]]) if len(valid) else float(np.nextafter(neg.max(), np.inf))
        )
        fp = int(np.sum(neg >= threshold))
        tp = int(np.sum(pos >= threshold))
        points.append(
            {
                "target_fppw": budget,
                "threshold": threshold,
                "tp": tp,
                "fp": fp,
                "fn": len(pos) - tp,
                "actual_fppw": fp / len(neg),
                "detection_rate": tp / len(pos),
                "false_positive_budget": allowed,
            }
        )
    tp, fp = int(np.sum(pos >= 0)), int(np.sum(neg >= 0))
    summary = {
        "positive_windows": len(pos),
        "negative_windows": len(neg),
        "roc_auc": auc,
        "at_threshold_zero": {
            "tp": tp,
            "fp": fp,
            "fn": len(pos) - tp,
            "detection_rate": tp / len(pos),
            "fppw": fp / len(neg),
        },
        "fppw_points": points,
        "score_quantiles": {
            "positive": np.percentile(pos, [0, 1, 5, 25, 50, 75, 95, 99, 100]).tolist(),
            "negative": np.percentile(neg, [0, 1, 5, 25, 50, 75, 95, 99, 100]).tolist(),
        },
    }
    return summary, {"fpr": fpr, "tpr": tpr}


def windows(dataset, out, count):
    crop_paths = load_inria_cropped_positive_windows(dataset)
    neg_paths = sorted((dataset / "Test" / "neg").iterdir())
    neg_paths = [p for p in neg_paths if p.suffix.lower() in {".jpg", ".png", ".ppm", ".jpeg"}]
    rng = np.random.default_rng(SEED)
    detectors = hogs()
    positive = [[], []]
    negative = [[], []]
    crosschecks = []
    source_records = []
    error_candidates = [[], []]
    locations_record = []
    t0 = time.time()
    for i, path in enumerate(crop_paths):
        window = extract_center_64x128(read_inria_image(path))
        for g, hog in enumerate(detectors):
            score = float(score_locations(hog, window, [(0, 0)])[0])
            positive[g].append(score)
            if i < 32:
                loc, val = hog.detect(
                    window,
                    hitThreshold=-1e6,
                    winStride=(8, 8),
                    padding=(0, 0),
                    searchLocations=[(0, 0)],
                )
                diff = abs(score - float(np.asarray(val).ravel()[0]))
                assert diff < 2e-5 and tuple(loc[0]) == (0, 0)
                crosschecks.append(
                    {
                        "kind": "positive",
                        "file": str(path),
                        "gamma": bool(g),
                        "dot_score": score,
                        "detect_score": float(np.asarray(val).ravel()[0]),
                        "abs_diff": diff,
                    }
                )
        source_records.append({"kind": "positive", "path": str(path), "sha256": sha(path)})
    print(f"Positive windows {len(crop_paths)} scored", flush=True)
    for i, path in enumerate(neg_paths):
        original = read_inria_image(path)
        h, w = original.shape[:2]
        scales = []
        for level in range(64):
            factor = 1.05**level
            ww, hh = round(w / factor), round(h / factor)
            if ww < 64 or hh < 128:
                break
            nx, ny = (ww - 64) // 8 + 1, (hh - 128) // 8 + 1
            scales.append((ww, hh, nx, ny, nx * ny))
        if not scales:
            continue
        desired = count // len(neg_paths) + int(i < count % len(neg_paths))
        total = sum(s[-1] for s in scales)
        selected = rng.choice(total, size=min(desired, total), replace=False)
        cumulative = np.cumsum([s[-1] for s in scales])
        for level, dims in enumerate(scales):
            lower = int(cumulative[level - 1]) if level else 0
            ids = selected[(selected >= lower) & (selected < cumulative[level])] - lower
            if not len(ids):
                continue
            ww, hh, nx, ny, _ = dims
            image = (
                original
                if level == 0
                else cv2.resize(original, (ww, hh), interpolation=cv2.INTER_LINEAR_EXACT)
            )
            locations = [(int(k % nx) * 8, int(k // nx) * 8) for k in ids]
            offset = len(negative[0])
            for x, y in locations:
                locations_record.append((i, level, ww, hh, x, y))
            for g, hog in enumerate(detectors):
                scores = score_locations(hog, image, locations)
                negative[g].extend(scores.tolist())
                if i < 4:
                    locs, vals = hog.detect(
                        image,
                        hitThreshold=-1e6,
                        winStride=(8, 8),
                        padding=(0, 0),
                        searchLocations=locations,
                    )
                    vals = np.asarray(vals).ravel()
                    assert len(locs) == len(locations)
                    diffs = np.abs(scores - vals)
                    assert diffs.max() < 2e-5
                    crosschecks.append(
                        {
                            "kind": "negative_batch",
                            "image": str(path),
                            "gamma": bool(g),
                            "level": level,
                            "windows": len(locations),
                            "max_abs_diff": float(diffs.max()),
                        }
                    )
                for k in np.argsort(-scores)[:2]:
                    x, y = locations[int(k)]
                    error_candidates[g].append(
                        (
                            float(scores[k]),
                            i,
                            level,
                            x,
                            y,
                            image[y : y + 128, x : x + 64].copy(),
                            offset + int(k),
                        )
                    )
                error_candidates[g] = sorted(error_candidates[g], key=lambda r: -r[0])[:30]
        source_records.append(
            {
                "kind": "negative",
                "path": str(path),
                "sha256": sha(path),
                "image_size": [w, h],
                "geometric_windows": total,
                "sampled": len(selected),
            }
        )
        if i % 25 == 0:
            print(
                f"Negative images {i + 1}/{len(neg_paths)} windows={len(negative[0])} seconds={time.time() - t0:.1f}",
                flush=True,
            )
    summary = {
        "seed": SEED,
        "count_requested": count,
        "opencv_version": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "gamma_order": [False, True],
        "protocol": "Per-image equal allocation; uniform without replacement over geometric windows of scale=1.05, <=64 levels, stride8 padding0. HOG computed in full resized image context. Same locations for both gamma settings. Positive center64x128 as historical code.",
        "negative_source_images": len(neg_paths),
        "positive_source_windows": len(crop_paths),
        "independent_window_assumption": False,
        "statistical_limit": (
            f"{len(negative[0])} correlated windows from{len(neg_paths)} images give a budget of"
            f"{int(len(negative[0]) * 1e-4)} FP at1e-4. Windows are not IID; no precise population"
            " inference or direct comparison to6.67million-window exhaustive historical test."
        ),
        "hard_negative_definition": "Top1% of the same natural sample by each model score, a conditional diagnostic subset; no independent FPPW or new generalization metric.",
        "crosscheck_max_abs_diff": max(
            r.get("abs_diff", r.get("max_abs_diff", 0)) for r in crosschecks
        ),
        "elapsed_seconds_exploratory": time.time() - t0,
        "models": {},
    }
    arrays = {"locations": np.array(locations_record, np.int32)}
    case_manifest = []
    for g in [0, 1]:
        name = f"gamma_{bool(g)}"
        model_summary, roc = stats(positive[g], negative[g])
        hard = np.sort(negative[g])[-max(1, len(negative[g]) // 100) :]
        model_summary["conditional_top1percent_hard_background"] = {
            "count": len(hard),
            "min_score": float(hard.min()),
            "mean_score": float(hard.mean()),
            "fraction_score_ge_zero": float(np.mean(hard >= 0)),
        }
        summary["models"][name] = model_summary
        arrays[name + "_positive"] = np.array(positive[g])
        arrays[name + "_negative"] = np.array(negative[g])
        arrays[name + "_roc_fpr"] = roc["fpr"]
        arrays[name + "_roc_tpr"] = roc["tpr"]
        tiles = []
        for rank, row in enumerate(error_candidates[g][:20]):
            score, image_index, level, x, y, patch, sample_index = row
            tile = cv2.copyMakeBorder(
                patch, 23, 7, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
            cv2.putText(
                tile,
                f"{score:.2f} #{sample_index}",
                (2, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                (0, 0, 0),
                1,
            )
            tiles.append(tile)
            case_manifest.append(
                {
                    "gamma": bool(g),
                    "kind": "hard_background",
                    "rank": rank,
                    "source": str(neg_paths[image_index]),
                    "level": level,
                    "location": [x, y],
                    "score": score,
                    "sample_index": sample_index,
                }
            )
        image_write(
            out / "cases" / (name + "_hard_background.jpg"),
            np.vstack([np.hstack(tiles[k : k + 5]) for k in range(0, 20, 5)]),
        )
        indices = np.argsort(positive[g])[:20]
        tiles = []
        for index in indices:
            patch = extract_center_64x128(read_inria_image(crop_paths[index]))
            tile = cv2.copyMakeBorder(
                patch, 23, 7, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
            cv2.putText(
                tile,
                f"{positive[g][index]:.2f} #{index}",
                (2, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                (0, 0, 0),
                1,
            )
            tiles.append(tile)
            case_manifest.append(
                {
                    "gamma": bool(g),
                    "kind": "lowest_positive",
                    "source": str(crop_paths[index]),
                    "score": positive[g][index],
                }
            )
        image_write(
            out / "cases" / (name + "_lowest_positive.jpg"),
            np.vstack([np.hstack(tiles[k : k + 5]) for k in range(0, 20, 5)]),
        )
    np.savez_compressed(out / "window_scores_and_locations.npz", **arrays)
    dump(out / "window_summary.json", summary)
    dump(out / "window_crosschecks.json", crosschecks)
    dump(out / "window_sources.json", source_records)
    dump(out / "window_cases.json", case_manifest)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["audit", "windows"])
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--negative-count", type=int, default=100000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "commands.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"argv": sys.argv, "timestamp": time.time()}) + "\n")
    if args.mode == "audit":
        audit(args.out)
    else:
        windows(args.dataset, args.out, args.negative_count)


if __name__ == "__main__":
    main()
