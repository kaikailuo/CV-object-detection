"""Offline diagnosis adapters and frozen evaluation protocol, separate from production."""

from dataclasses import asdict, replace
from time import perf_counter

import cv2
import numpy as np

from cv_object_detection.core.models import Detection
from cv_object_detection.detection.score_filter import filter_by_score
from cv_object_detection.detection.third_party.hog_svm_pedestrian import (
    HogSvmPedestrianConfig,
    HogSvmPedestrianDetector,
)
from cv_object_detection.detection.third_party.opencv_haar import HaarConfig, OpenCVHaarFaceDetector
from cv_object_detection.postprocessing.nms import compute_iou_matrix


def serialize(detections: list[Detection]) -> list[dict]:
    return [{"bbox": list(vars(d.bbox).values()), "score": d.score} for d in detections]


class ExperimentDetector:
    """Use existing adapters; only experimental Haar pixel operations/score gates here."""

    def __init__(self, task: str, config: dict):
        self.task, self.config = task, config
        if task == "face":
            from pathlib import Path

            self.detector = OpenCVHaarFaceDetector(
                HaarConfig(
                    scale_factor=config.get("scale_factor", 1.1),
                    min_neighbors=config.get("min_neighbors", 3),
                    min_size=tuple(config.get("min_size", [24, 24])),
                ),
                model_path=Path(cv2.data.haarcascades)
                / config.get("model", "haarcascade_frontalface_default.xml"),
                apply_model_score_threshold=False,
            )
        else:
            allowed = HogSvmPedestrianConfig.__dataclass_fields__
            values = {k: v for k, v in config.items() if k in allowed}
            for key in ("win_stride", "padding"):
                if key in values:
                    values[key] = tuple(values[key])
            self.detector = HogSvmPedestrianDetector(HogSvmPedestrianConfig(**values))
        self.detector.load()

    def detect(self, image: np.ndarray) -> list[Detection]:
        cfg = self.config
        work = image
        if self.task == "face" and cfg.get("preprocess", "none") != "none":
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            mode = cfg["preprocess"]
            if mode == "equalize":
                gray = cv2.equalizeHist(gray)
            elif mode == "clahe":
                gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
            elif mode.startswith("gamma"):
                exponent = float(mode.split(":")[1])
                lut = np.round(255 * (np.arange(256) / 255) ** exponent).astype(np.uint8)
                gray = cv2.LUT(gray, lut)
            elif mode.startswith("gaussian"):
                k = int(mode.split(":")[1])
                gray = cv2.GaussianBlur(gray, (k, k), 0)
            elif mode == "median:3":
                gray = cv2.medianBlur(gray, 3)
            else:
                raise ValueError(mode)
            work = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if cfg.get("work_width"):
            width = cfg["work_width"]
            height = max(1, round(work.shape[0] * width / work.shape[1]))
            work = cv2.resize(
                work,
                (width, height),
                interpolation=cv2.INTER_AREA if width < image.shape[1] else cv2.INTER_LINEAR,
            )
        detections = self.detector.detect(work)
        if work.shape[:2] != image.shape[:2]:
            sx, sy = image.shape[1] / work.shape[1], image.shape[0] / work.shape[0]
            detections = [replace(d, bbox=d.bbox.rescaled(sx, sy)) for d in detections]
        if cfg.get("score_threshold") is not None:
            detections = filter_by_score(detections, cfg["score_threshold"])
        return detections

    def release(self) -> None:
        self.detector.release()


def ellipse_mask(ellipse: list[float], width: int, height: int) -> np.ndarray:
    """Rasterize ORIGINAL FDDB ellipse at pixel centers, not a derived bounding box."""
    major, minor, angle, cx, cy = ellipse
    if major <= 0 or minor <= 0:
        raise ValueError("Degenerate original ellipse")
    yy, xx = np.mgrid[:height, :width]
    dx, dy = xx + 0.5 - cx, yy + 0.5 - cy
    u = dx * np.cos(angle) + dy * np.sin(angle)
    v = -dx * np.sin(angle) + dy * np.cos(angle)
    return ((u / major) ** 2 + (v / minor) ** 2 <= 1).astype(np.uint8)


def overlap_matrix(entry: dict, predictions: list[dict]) -> np.ndarray:
    objects = entry["objects"]
    boxes = np.asarray([p["bbox"] for p in predictions], dtype=float).reshape(-1, 4)
    if not objects or not predictions:
        return np.zeros((len(predictions), len(objects)))
    if "bbox" in objects[0]:
        return compute_iou_matrix(boxes, np.array([o["bbox"] for o in objects]))
    matrix = np.zeros((len(boxes), len(objects)))
    width, height = entry["width"], entry["height"]
    indices = np.ceil(boxes - 0.5).astype(int)
    indices[:, (0, 2)] = np.clip(indices[:, (0, 2)], 0, width)
    indices[:, (1, 3)] = np.clip(indices[:, (1, 3)], 0, height)
    x1, y1, x2, y2 = indices.T
    rect_area = (x2 - x1) * (y2 - y1)
    for j, obj in enumerate(objects):
        mask = ellipse_mask(obj["ellipse"], width, height)
        integral = cv2.integral(mask)
        intersection = integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]
        matrix[:, j] = intersection / np.maximum(rect_area + int(mask.sum()) - intersection, 1)
    return matrix


def match_image(entry: dict, predictions: list[dict]) -> dict:
    matrix = overlap_matrix(entry, predictions)
    used, flags, ious = set(), [], []
    for i, _pred in enumerate(predictions):
        overlaps = matrix[i]
        if len(overlaps) and float(overlaps.max()) >= 0.5:
            j = int(np.argmax(overlaps))
            if entry["objects"][j].get("ignore", False):
                flags.append("ignored")
            elif j not in used:
                used.add(j)
                flags.append("tp")
                ious.append(float(overlaps[j]))
            else:
                flags.append("fp")
        else:
            flags.append("fp")
    total = sum(not o.get("ignore", False) for o in entry["objects"])
    return {
        "flags": flags,
        "ious": ious,
        "matched_gt": sorted(used),
        "tp": len(used),
        "fp": flags.count("fp"),
        "fn": total - len(used),
        "gt": total,
    }


def summarize(entries: list[dict], records: list[dict]) -> dict:
    valid = {
        e["id"]: e
        for e in entries
        if e["annotation_status"]
        in {"original_voc_boxes", "original_ellipses", "visual_reviewed_negative"}
    }
    tp = fp = total_gt = neg_fp = neg_hit = neg_n = ignored = 0
    scored, ious = [], []
    slice_counts = {"small": [0, 0], "medium": [0, 0], "large": [0, 0]}
    for record in records:
        if record["id"] not in valid:
            continue
        entry = valid[record["id"]]
        result = match_image(entry, record["predictions"])
        tp += result["tp"]
        fp += result["fp"]
        total_gt += result["gt"]
        ious.extend(result["ious"])
        for p, flag in zip(record["predictions"], result["flags"], strict=True):
            if flag != "ignored":
                scored.append((p["score"], int(flag == "tp")))
            else:
                ignored += 1
        if not entry["objects"]:
            neg_n += 1
            neg_fp += result["fp"]
            neg_hit += int(result["fp"] > 0)
        for j, obj in enumerate(entry["objects"]):
            if obj.get("ignore", False):
                continue
            size = obj["bbox"][3] - obj["bbox"][1] if "bbox" in obj else 2 * obj["ellipse"][0]
            if entry["task"] == "face":
                key = "small" if size < 32 else "medium" if size < 96 else "large"
            else:
                key = "small" if size < 128 else "medium" if size < 256 else "large"
            slice_counts[key][0] += int(j in result["matched_gt"])
            slice_counts[key][1] += 1
    scored.sort(key=lambda x: -x[0])
    if scored and total_gt:
        # Score ties are evaluated as one threshold to avoid tie-order AP inflation.
        scores = np.array([s for s, _ in scored])
        cum_tp = np.cumsum([flag for _, flag in scored])
        cum_fp = np.cumsum([1 - flag for _, flag in scored])
        keep = np.r_[scores[:-1] != scores[1:], True]
        recall = cum_tp[keep] / total_gt
        precision = cum_tp[keep] / (cum_tp[keep] + cum_fp[keep])
        mr = np.r_[0.0, recall, 1.0]
        mp = np.r_[0.0, precision, 0.0]
        mp = np.maximum.accumulate(mp[::-1])[::-1]
        ap = float(np.sum(np.diff(mr) * mp[1:]))
    else:
        ap = 0.0 if total_gt else None
    times = np.array([r["ms"] for r in records])
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / total_gt if total_gt else None
    return {
        "n_images": len(entries),
        "n_evaluated": len(valid),
        "gt": total_gt,
        "tp": tp,
        "fp": fp,
        "fn": total_gt - tp,
        "ignored_predictions": ignored,
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / (total_gt + tp + fp) if total_gt + tp + fp else None,
        "ap50": ap,
        "fppi": fp / len(valid) if valid else None,
        "matched_iou": float(np.mean(ious)) if ious else None,
        "negative_n": neg_n,
        "negative_fppi": neg_fp / neg_n if neg_n else None,
        "negative_hit_ratio": neg_hit / neg_n if neg_n else None,
        "mean_ms": float(times.mean()),
        "p50_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "fps": 1000 / float(times.mean()),
        "output_count": sum(len(r["predictions"]) for r in records),
        "size_recall_counts": slice_counts,
    }


def timed_detection(detector: ExperimentDetector, image: np.ndarray) -> tuple[list[dict], float]:
    start = perf_counter()
    detections = detector.detect(image)
    ms = (perf_counter() - start) * 1000
    return sorted(serialize(detections), key=lambda p: (-p["score"], p["bbox"])), ms


def config_baseline(task: str) -> dict:
    if task == "face":
        return {
            **asdict(HaarConfig()),
            "model": "haarcascade_frontalface_default.xml",
            "preprocess": "none",
        }
    return asdict(HogSvmPedestrianConfig())
