"""Independent, frozen pedestrian model checks; never train or change production defaults."""

import argparse
import csv
import hashlib
import json
import logging
import platform
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from diagnosis_eval import match_image, overlap_matrix, serialize, summarize
from validate_pedestrian_resources import sha256, write_json

from cv_object_detection.core.models import BoundingBox, FramePacket
from cv_object_detection.datasets.inria_person import (
    extract_center_64x128,
    load_inria_cropped_positive_windows,
    load_inria_full_image_split,
    read_inria_image,
)
from cv_object_detection.detection.pedestrian_presets import build_preset_detector_and_postprocessor
from cv_object_detection.detection.third_party.hog_svm_pedestrian import HogSvmPedestrianDetector
from cv_object_detection.postprocessing.nms import greedy_nms, weighted_box_cluster_nms
from cv_object_detection.postprocessing.results import ValidateResults

PREVIOUS = Path("data/processed/algorithm_diagnosis/20261202_diagnosis_01")
MODELS = Path("data/processed/pedestrian_models")
PRESETS = {
    "V0": "baseline",
    "V3": "hnm_single_stage",
    "V4": "two_stage_best",
    "V5": "realtime_fast",
}


class ScoreGateOnly:
    """Diagnostic control: retain the external zero-score gate without a second NMS."""

    def process(self, detections, frame):
        ValidateResults().process(detections, frame)
        return [d for d in detections if d.score is None or d.score >= 0]


def make_detector(name: str):
    if name in PRESETS:
        return build_preset_detector_and_postprocessor(PRESETS[name], MODELS)
    base = "V0" if name == "official_gamma_true" else name.split("_")[0]
    detector, policy = make_detector(base)
    cfg = detector.config
    overrides = {
        "official_gamma_true": {"gamma_correction": True},
        "V3_builtin": {"model_source": "opencv_default", "weights_path": None},
        "V3_builtin_gamma_true": {
            "model_source": "opencv_default",
            "weights_path": None,
            "gamma_correction": True,
        },
        "V3_no_calibration": {
            k: 0.0 for k in ("shrink_left", "shrink_right", "shrink_top", "shrink_bottom")
        },
        "V3_raw": {"nms_method": "none"},
        "V3_raw_no_calibration": {
            "nms_method": "none",
            "shrink_left": 0.0,
            "shrink_right": 0.0,
            "shrink_top": 0.0,
            "shrink_bottom": 0.0,
        },
        "V3_greedy": {"nms_method": "greedy"},
        "V3_grouped": {"final_threshold": 2.0, "nms_method": "none"},
        "V3_no_preprocess": {"preprocess_mode": "none"},
        "V3_upsample640": {"upsample_min_height": 640},
        "V3_historical": {"hit_threshold": -0.8},
        "V4_s1_only": {"stage2_verifier_path": None},
        "V4_no_preprocess": {"preprocess_mode": "none"},
        "V4_no_gate": {"stage2_min_score": None},
        "V4_alpha1": {"stage2_alpha": 1.0},
        "V4_historical": {"hit_threshold": -0.5, "stage2_min_score": None},
        "V5_full_width": {"max_image_width": None},
        "V5_fine_scale": {"scale": 1.03},
        "V5_stride16": {"win_stride": (16, 16)},
        "V5_historical": {"hit_threshold": -0.4},
        "V3_no_external": {},
        "V3_gate_only": {},
        "V4_no_external": {},
        "V5_no_external": {},
    }
    if name not in overrides:
        raise ValueError(name)
    if name.endswith("no_external") or name in {"V4_no_gate", "V3_raw", "V3_raw_no_calibration"}:
        policy = ValidateResults()
    if name == "V3_greedy":
        from cv_object_detection.postprocessing.nms import ClassAwareNMSPostprocessor

        policy = ClassAwareNMSPostprocessor(
            method="greedy", iou_threshold=0.45, score_threshold=0.0
        )
    if name == "V3_gate_only":
        policy = ScoreGateOnly()
    return HogSvmPedestrianDetector(replace(cfg, **overrides[name])), policy


class Probe:
    """Observe actual stage-two calls without replacing the detector computation."""

    def __init__(self, detector):
        self.trace = {}
        if detector._stage2_verifier is None:
            return
        refine = detector._refine_with_stage2
        score = detector._stage2_verifier.score_batch

        def observed_refine(image, detections, proposals, **kwargs):
            if kwargs.get("skip_nms"):
                candidates = detections
            else:
                nms = weighted_box_cluster_nms if kwargs.get("use_weighted_cluster") else greedy_nms
                candidates = nms(detections, iou_threshold=kwargs["iou_threshold"])
            self.trace["stage1_raw"] = serialize(detections)
            self.trace["stage1_dedup"] = serialize(candidates)
            return refine(image, detections, proposals, **kwargs)

        def observed_score(rois):
            started = perf_counter()
            scores = score(rois)
            self.trace["stage2_ms"] = (perf_counter() - started) * 1000
            self.trace["stage2_scores"] = scores.tolist()
            return scores

        detector._refine_with_stage2 = observed_refine
        detector._stage2_verifier.score_batch = observed_score


def entries_for(run: Path, dataset: str) -> list[dict]:
    if dataset == "voc":
        manifest = json.loads((PREVIOUS / "DATA_MANIFEST.json").read_text("utf-8"))
        return [
            {**e, "path": str(PREVIOUS / e["image"])}
            for e in manifest["entries"]
            if e["task"] == "pedestrian" and e["stage"] == "B" and e["source"] == "VOC2007"
        ]
    root = run / "inria_subset/INRIAPerson"
    samples = load_inria_full_image_split(root, "Test", include_negatives=True)
    return [
        {
            "id": s.image_id,
            "image": str(s.image_path),
            "path": str(s.image_path),
            "sha256": sha256(s.image_path),
            "task": "pedestrian",
            "source": "INRIA",
            "source_split": "Test",
            "stage": "recheck",
            "width": s.ground_truth.width,
            "height": s.ground_truth.height,
            "annotation_status": "original_voc_boxes",
            "annotation_protocol": "INRIA PAS 1-based inclusive converted by existing adapter",
            "annotation_path": str(s.annotation_path) if s.annotation_path else None,
            "annotation_sha256": sha256(s.annotation_path) if s.annotation_path else None,
            "objects": [
                {"bbox": list(asdict(o.bbox).values()), "ignore": False}
                for o in s.ground_truth.objects
            ],
        }
        for s in samples
    ]


def coverage(entry, predictions):
    matrix = overlap_matrix(entry, predictions)
    valid = [j for j, obj in enumerate(entry["objects"]) if not obj.get("ignore", False)]
    maxima = matrix.max(axis=0) if len(predictions) else np.zeros(len(entry["objects"]))
    return {
        str(t): [int(sum(maxima[j] >= t for j in valid)), len(valid)] for t in (0.1, 0.3, 0.5, 0.7)
    }


def evaluation(
    run: Path, dataset: str, names: list[str], *, ablation=False, tolerance=False
) -> None:
    entries = entries_for(run, dataset)
    for entry in entries:
        if sha256(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"Frozen image hash changed: {entry['id']}")
        if dataset == "voc":
            annotation = PREVIOUS / "annotations/voc" / (entry["id"].split("/")[-1] + ".xml")
            if sha256(annotation) != entry["annotation_sha256"]:
                raise ValueError(f"Frozen VOC annotation hash changed: {entry['id']}")
    if ablation:
        # Fixed before any result inspection: 30 positive + 20 negative full images.
        positives = [e for e in entries if e["objects"]]
        negatives = [e for e in entries if not e["objects"]]

        def order(e):
            return hashlib.sha256(e["id"].encode()).hexdigest()

        entries = sorted(positives, key=order)[:30] + sorted(negatives, key=order)[:20]
    tag = dataset + ("_ablation" if ablation else "") + ("_tolerance" if tolerance else "")
    write_json(run / f"datasets/{tag}.json", entries)
    images = {e["id"]: read_inria_image(Path(e["path"])) for e in entries}
    for name in names:
        output = run / f"predictions/{tag}_{name}.jsonl"
        if output.exists() and (run / f"results/{tag}_{name}.json").exists():
            continue
        detector, policy = make_detector(name)
        detector.load()
        probe = Probe(detector)
        config = {
            "config": asdict(detector.config),
            "effective_gamma": detector._hog.gammaCorrection,
            "policy": type(policy).__name__,
            "opencv_threads": cv2.getNumThreads(),
        }
        write_json(run / f"configs/{tag}_{name}.json", config)
        # Excluded warm-up, same for all variants.
        detector.detect(next(iter(images.values())))
        records = []
        errors = []
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            with output.open("w", encoding="utf-8") as stream:
                for index, entry in enumerate(entries):
                    image = images[entry["id"]]
                    probe.trace = {}
                    started = perf_counter()
                    detections = detector.detect(image)
                    internal = serialize(detections)
                    if tolerance:
                        # Explicit diagnostic-only experiment; never used by the production CLI.
                        # Preserve an exact record and only accept overshoot <= 1e-9 pixel.
                        corrected = []
                        for d in detections:
                            b = d.bbox
                            if b.x2 > image.shape[1] or b.y2 > image.shape[0]:
                                if b.x2 - image.shape[1] > 1e-9 or b.y2 - image.shape[0] > 1e-9:
                                    raise ValueError("Overshoot exceeds diagnostic tolerance")
                                errors.append(
                                    {"id": entry["id"], "box": asdict(b), "phase": "internal"}
                                )
                                d = replace(
                                    d,
                                    bbox=BoundingBox(
                                        b.x1,
                                        b.y1,
                                        min(b.x2, image.shape[1]),
                                        min(b.y2, image.shape[0]),
                                    ),
                                )
                            corrected.append(d)
                        detections = corrected
                    try:
                        detections = policy.process(detections, FramePacket(index, 0, image, tag))
                    except ValueError as error:
                        errors.append(
                            {
                                "id": entry["id"],
                                "error": str(error),
                                "internal_predictions": internal,
                                "width": image.shape[1],
                                "height": image.shape[0],
                            }
                        )
                        records.append(
                            {
                                "id": entry["id"],
                                "error": str(error),
                                "predictions": [],
                                "ms": (perf_counter() - started) * 1000,
                                "trace": {},
                            }
                        )
                        stream.write(json.dumps(records[-1]) + "\n")
                        continue
                    ms = (perf_counter() - started) * 1000
                    if tolerance:
                        corrected = []
                        for d in detections:
                            b = d.bbox
                            if b.x2 > image.shape[1] or b.y2 > image.shape[0]:
                                if b.x2 - image.shape[1] > 1e-9 or b.y2 - image.shape[0] > 1e-9:
                                    raise ValueError(
                                        "External overshoot exceeds diagnostic tolerance"
                                    )
                                errors.append(
                                    {"id": entry["id"], "box": asdict(b), "phase": "external"}
                                )
                                d = replace(
                                    d,
                                    bbox=BoundingBox(
                                        b.x1,
                                        b.y1,
                                        min(b.x2, image.shape[1]),
                                        min(b.y2, image.shape[0]),
                                    ),
                                )
                            corrected.append(d)
                        detections = corrected
                    bounds_error = None
                    for d in detections:
                        try:
                            d.bbox.validate_bounds(image.shape[1], image.shape[0])
                        except ValueError as error:
                            bounds_error = str(error)
                    if bounds_error:
                        errors.append(
                            {
                                "id": entry["id"],
                                "error": bounds_error,
                                "external_predictions": serialize(detections),
                                "width": image.shape[1],
                                "height": image.shape[0],
                            }
                        )
                        records.append(
                            {
                                "id": entry["id"],
                                "error": bounds_error,
                                "predictions": [],
                                "ms": ms,
                                "trace": {},
                            }
                        )
                        stream.write(json.dumps(records[-1]) + "\n")
                        continue
                    predictions = sorted(
                        serialize(detections), key=lambda d: (-d["score"], d["bbox"])
                    )
                    record = {
                        "id": entry["id"],
                        "predictions": predictions,
                        "ms": ms,
                        "internal_count": len(internal),
                        "trace": probe.trace,
                        "coverage": coverage(entry, predictions),
                    }
                    for phase in ("stage1_raw", "stage1_dedup"):
                        if detector.config.stage2_verifier_path is not None:
                            record[phase + "_coverage"] = coverage(
                                entry, probe.trace.get(phase, [])
                            )
                    stream.write(json.dumps(record) + "\n")
                    records.append(record)
                    if index % 50 == 0:
                        logging.info("%s %s %s/%s", tag, name, index, len(entries))
        finally:
            detector.release()
        successful = [r for r in records if "error" not in r]
        successful_ids = {r["id"] for r in successful}
        result = summarize([e for e in entries if e["id"] in successful_ids], successful)
        result.update(
            dataset=tag,
            variant=name,
            timing_scope="detector+postprocessing; preloaded images; probe overhead included",
        )
        result.update(
            requested_images=len(entries),
            failed_images=len(records) - len(successful),
            diagnostic_tolerance=tolerance,
            coordinate_events=len(errors),
        )
        write_json(run / f"errors/{tag}_{name}.json", errors)
        for phase in ("coverage", "stage1_raw_coverage", "stage1_dedup_coverage"):
            result[phase] = {
                str(t): [
                    sum(r.get(phase, {}).get(str(t), [0, 0])[j] for r in records) for j in (0, 1)
                ]
                for t in (0.1, 0.3, 0.5, 0.7)
            }
        result["stage2_calls"] = sum("stage2_scores" in r["trace"] for r in records)
        result["stage2_total_ms"] = sum(r["trace"].get("stage2_ms", 0) for r in records)
        result["stage1_raw_count"] = sum(len(r["trace"].get("stage1_raw", [])) for r in records)
        result["stage1_dedup_count"] = sum(len(r["trace"].get("stage1_dedup", [])) for r in records)
        # Condition slices are per-GT recall on the same frozen broad-person set.
        slices = {}
        for field in ("truncated", "occluded"):
            for value in (True, False):
                hit = total = 0
                for e, r in zip(entries, records, strict=True):
                    matched = set(match_image(e, r["predictions"])["matched_gt"])
                    for j, obj in enumerate(e["objects"]):
                        if not obj.get("ignore", False) and obj.get(field, False) == value:
                            total += 1
                            hit += j in matched
                slices[f"{field}_{value}"] = [hit, total]
        result["condition_recall_counts"] = slices
        write_json(run / f"results/{tag}_{name}.json", result)
        logging.info(
            "%s %s TP=%s FP=%s FN=%s AP=%.4f",
            tag,
            name,
            result["tp"],
            result["fp"],
            result["fn"],
            result["ap50"],
        )
        make_cases(run, tag, name, entries, records, images)
    collect_csv(run)


def make_cases(run, tag, name, entries, records, images):
    seen = set()
    manifest = []
    for entry, record in zip(entries, records, strict=True):
        if "error" in record:
            continue
        matched = match_image(entry, record["predictions"])
        kinds = (["success"] if matched["tp"] else []) + (
            ["false_positive"] if matched["fp"] else []
        )
        if matched["fn"]:
            kinds.append("miss")
        for kind in kinds:
            if kind in seen:
                continue
            seen.add(kind)
            image = images[entry["id"]].copy()
            for obj in entry["objects"]:
                x1, y1, x2, y2 = map(round, obj["bbox"])
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            for pred in record["predictions"]:
                x1, y1, x2, y2 = map(round, pred["bbox"])
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 1)
            path = run / f"cases/{tag}_{name}_{kind}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), image)
            manifest.append({"kind": kind, "id": entry["id"], "file": str(path), "match": matched})
    write_json(run / f"cases/{tag}_{name}.json", manifest)


def collect_csv(run):
    rows = [json.loads(p.read_text("utf-8")) for p in sorted((run / "results").glob("*.json"))]
    if not rows:
        return
    with (run / "experiment_results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fieldnames = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()}
            for row in rows
        )


def windows(run):
    root = run / "inria_subset/INRIAPerson"
    positives = [
        extract_center_64x128(read_inria_image(p))
        for p in load_inria_cropped_positive_windows(root, "Test")
    ]
    negatives = []
    coordinates = []
    rng = np.random.default_rng(20261202)
    for path in sorted((root / "Test/neg").glob("*")):
        image = read_inria_image(path)
        h, w = image.shape[:2]
        if h < 128 or w < 64:
            continue
        for _ in range(10):
            x, y = int(rng.integers(w - 63)), int(rng.integers(h - 127))
            negatives.append(image[y : y + 128, x : x + 64].copy())
            coordinates.append({"image": str(path), "x": x, "y": y, "w": 64, "h": 128})
    write_json(run / "datasets/window_negatives.json", coordinates)
    result = {}
    for name in [
        "V0",
        "official_gamma_true",
        "V3",
        "V4",
        "V4_no_preprocess",
        "V5",
        "V3_builtin",
        "V3_builtin_gamma_true",
        "V3_no_preprocess",
    ]:
        detector, _ = make_detector(name)
        detector.load()
        try:
            pos = np.array([detector.score_window(p) for p in positives])
            neg = np.array([detector.score_window(p) for p in negatives])
            thresholds = np.unique(np.r_[pos, neg])[::-1]
            tpr = np.array([(pos >= t).mean() for t in thresholds])
            fpr = np.array([(neg >= t).mean() for t in thresholds])
            # Pairwise rank AUC, including tied scores as one half.
            auc = float(
                ((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum())
                / (len(pos) * len(neg))
            )
            result[name] = {
                "positive_scores": pos.tolist(),
                "negative_scores": neg.tolist(),
                "auc": auc,
                "tpr_at_zero": float((pos >= 0).mean()),
                "fpr_at_zero": float((neg >= 0).mean()),
                "best_tpr_at_fpr_0.01": float(tpr[fpr <= 0.01].max(initial=0)),
                "positive_quantiles": np.quantile(pos, [0, 0.25, 0.5, 0.75, 1]).tolist(),
                "negative_quantiles": np.quantile(neg, [0, 0.25, 0.5, 0.75, 1]).tolist(),
                "positive_n": len(pos),
                "negative_n": len(neg),
            }
        finally:
            detector.release()
        logging.info("windows %s AUC %.4f", name, auc)
    write_json(run / "window_results.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--phase", choices=["voc", "inria", "ablation", "windows"], required=True)
    parser.add_argument("--threads", type=int, help="Defaults: four for ablations, one otherwise")
    parser.add_argument(
        "--diagnostic-tolerance",
        action="store_true",
        help="Explicit <=1e-9 pixel bound correction only in diagnostic experiments",
    )
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(
        args.threads if args.threads is not None else (4 if args.phase == "ablation" else 1)
    )
    cv2.ocl.setUseOpenCL(False)
    write_json(
        args.run
        / ("environment_ablation.json" if args.phase == "ablation" else "environment.json"),
        {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "processor": platform.processor(),
            "platform": platform.platform(),
            "opencv_threads": cv2.getNumThreads(),
            "opencl": cv2.ocl.useOpenCL(),
        },
    )
    if args.phase in ("voc", "inria"):
        evaluation(
            args.run,
            args.phase,
            ["V0", "official_gamma_true", "V3", "V4", "V5"],
            tolerance=args.diagnostic_tolerance,
        )
    elif args.phase == "windows":
        windows(args.run)
    else:
        names = [
            "V3",
            "V3_builtin",
            "V3_builtin_gamma_true",
            "V3_no_calibration",
            "V3_raw",
            "V3_raw_no_calibration",
            "V3_greedy",
            "V3_grouped",
            "V3_no_preprocess",
            "V3_upsample640",
            "V3_historical",
            "V3_no_external",
            "V3_gate_only",
            "V4",
            "V4_s1_only",
            "V4_no_gate",
            "V4_alpha1",
            "V4_historical",
            "V4_no_external",
            "V5",
            "V5_full_width",
            "V5_fine_scale",
            "V5_stride16",
            "V5_historical",
            "V5_no_external",
        ]
        for dataset in ("inria", "voc"):
            evaluation(args.run, dataset, names, ablation=True, tolerance=args.diagnostic_tolerance)


if __name__ == "__main__":
    main()
