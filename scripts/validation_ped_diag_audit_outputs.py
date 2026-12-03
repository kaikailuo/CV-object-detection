"""Offline audit of saved predictions; no model inference and no metric replacement."""

# ruff: noqa: E501 -- Keep recorded protocol prose intact.
from __future__ import annotations

import argparse
import json
from pathlib import Path

from validation_ped_diag_core import dump, sha

# isort: split

import numpy as np

from cv_object_detection.postprocessing.nms import compute_iou_matrix


def metric(flags, scores, gt_count, image_count):
    scores = np.array(scores)
    tp = np.cumsum(flags)
    fp = np.cumsum(1 - np.array(flags))
    keep = np.r_[scores[:-1] != scores[1:], True] if len(scores) else np.array([], bool)
    tp, fp, scores = tp[keep], fp[keep], scores[keep]
    rec = tp / gt_count
    prec = tp / np.maximum(tp + fp, 1)
    mr = np.r_[0, rec, 1]
    mp = np.r_[0, prec, 0]
    mp = np.maximum.accumulate(mp[::-1])[::-1]
    ap = float(np.sum(np.diff(mr) * mp[1:]))
    refs = np.logspace(-2, 0, 9)
    sampled = []
    for target in refs:
        ok = np.where(fp / image_count <= target)[0]
        sampled.append(float(1 - rec[ok[-1]]) if len(ok) else 1)
    mr2 = float(np.exp(np.mean(np.log(np.maximum(sampled, 1e-6)))))
    active = np.where(scores >= 0)[0]
    tp0 = int(tp[active[-1]]) if len(active) else 0
    fp0 = int(fp[active[-1]]) if len(active) else 0
    return {
        "ap50": ap,
        "mr_minus2": mr2,
        "threshold0_tp": tp0,
        "threshold0_fp": fp0,
        "threshold0_fn": gt_count - tp0,
    }


def compare(index, predictions):
    indexed = {r["image_id"]: r for r in index}
    flat = []
    bounds = []
    for record in predictions:
        gt = indexed[record["image_id"]]
        for j, p in enumerate(record["detections"]):
            flat.append((p["score"], record["image_id"], j, p["bbox"]))
            b = p["bbox"]
            over = max(b[2] - gt["width"], b[3] - gt["height"], -b[0], -b[1], 0)
            if over:
                bounds.append({"image_id": record["image_id"], "bbox": b, "overshoot_pixels": over})
    flat.sort(key=lambda r: -r[0])
    images = [r["image_id"] for r in predictions]
    used_a = {name: set() for name in images}
    used_b = {name: set() for name in images}
    flags_a = []
    flags_b = []
    diffs = []
    for score, name, j, b in flat:
        gt_boxes = np.array(indexed[name]["gt_boxes"]).reshape(-1, 4)
        ious = compute_iou_matrix(np.array([b]), gt_boxes)[0]
        available = [k for k in range(len(gt_boxes)) if k not in used_a[name] and ious[k] >= 0.5]
        hit_a = max(available, key=lambda k: ious[k]) if available else -1
        hit_b = int(np.argmax(ious)) if len(ious) and ious.max() >= 0.5 else -1
        flag_a = int(hit_a >= 0)
        flag_b = int(hit_b >= 0 and hit_b not in used_b[name])
        if flag_a:
            used_a[name].add(hit_a)
        if flag_b:
            used_b[name].add(hit_b)
        flags_a.append(flag_a)
        flags_b.append(flag_b)
        if flag_a != flag_b:
            diffs.append(
                {
                    "image_id": name,
                    "prediction_index": j,
                    "score": score,
                    "bbox": b,
                    "project_tp_flag": flag_a,
                    "voc_tp_flag": flag_b,
                    "ious": ious.tolist(),
                }
            )
    total = sum(len(indexed[name]["gt_boxes"]) for name in images)
    return {
        "images": len(images),
        "gt": total,
        "predictions": len(flat),
        "project_unmatched_gt_max": metric(flags_a, [r[0] for r in flat], total, len(images)),
        "reference_all_gt_max_then_duplicate": metric(
            flags_b, [r[0] for r in flat], total, len(images)
        ),
        "flag_differences": diffs,
        "bounds_violations": bounds,
        "reference_scope": "VOC-style max over all GT then duplicate, INRIA no ignore; still not strict published Dollár protocol.",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    index = json.loads((args.input / "IMAGE_INDEX.json").read_text(encoding="utf-8"))
    if isinstance(index, dict):
        index = index.get("images", index.get("samples", index))
    rows = {}
    for name in ["V0", "V1a", "V1b", "V2d"]:
        path = args.input / "predictions" / (name + ".jsonl")
        if not path.exists():
            continue
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if len(records) != 741:
            continue
        rows[name] = compare(index, records)
        rows[name]["prediction_sha256"] = sha(path)
    dump(args.out / "full_test_evaluation_protocol_audit.json", rows)
    print(
        json.dumps(
            {
                name: {
                    k: v for k, v in r.items() if k not in {"bounds_violations", "flag_differences"}
                }
                for name, r in rows.items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
