"""Analyze frozen face predictions without parameter selection or retuning."""

import argparse
import json
from dataclasses import asdict

import cv2
import numpy as np
from validation_face_e2e import ROOT, montage, write_json

from cv_object_detection.detection.third_party.opencv_haar import HaarConfig, OpenCVHaarFaceDetector
from cv_object_detection.postprocessing.nms import compute_iou_matrix


def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def bbox(d):
    return [d["bbox"][k] for k in ("x1", "y1", "x2", "y2")]


def negative_images():
    entries = load_json(ROOT / "negative_image_manifest.json")["entries"]
    summary = []
    for mode, filename in [
        ("A0", "haarcascade_frontalface_default.xml"),
        ("A1", "haarcascade_frontalface_alt.xml"),
    ]:
        detector = OpenCVHaarFaceDetector(
            HaarConfig(), model_path=__import__("pathlib").Path(cv2.data.haarcascades) / filename
        )
        detector.load()
        records = []
        cases = []
        try:
            for e in entries:
                image = cv2.imread(e["path"])
                ds = detector.detect(image)
                records.append(
                    dict(id=e["id"], status=e["status"], detections=[asdict(d) for d in ds])
                )
                if ds and e["status"] == "visual_reviewed_negative":
                    for d in ds:
                        b = d.bbox
                        cv2.rectangle(
                            image,
                            (int(b.x1), int(b.y1)),
                            (int(b.x2) - 1, int(b.y2) - 1),
                            (0, 0, 255),
                            2,
                        )
                    cases.append((mode + ":" + e["id"], image))
        finally:
            detector.release()
        with (ROOT / f"negative_image_predictions_{mode}.jsonl").open("w", encoding="utf8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        valid = [r for r in records if r["status"] == "visual_reviewed_negative"]
        row = dict(
            mode=mode,
            n=len(valid),
            false_positives=sum(len(r["detections"]) for r in valid),
            images_with_fp=sum(bool(r["detections"]) for r in valid),
            hit_fraction=sum(bool(r["detections"]) for r in valid) / len(valid),
        )
        row["fp_per_image"] = row["false_positives"] / row["n"]
        summary.append(row)
        if cases:
            montage(
                cases, ROOT / "cases" / f"negative_image_fp_{mode}.jpg", cols=4, size=(360, 280)
            )
    write_json(ROOT / "negative_image_results.json", summary)


def match(entry, predictions):
    objects = entry["objects"]
    p = sorted(predictions, key=lambda d: -d["score"])
    boxes = np.array([bbox(d) for d in p]).reshape(-1, 4)
    gt = np.array([o["bbox"] for o in objects]).reshape(-1, 4)
    matrix = (
        compute_iou_matrix(boxes, gt)
        if len(p) and len(objects)
        else np.zeros((len(p), len(objects)))
    )
    used = set()
    tp = fp = 0
    ious = []
    flags = []
    for i, _d in enumerate(p):
        valid = [j for j, o in enumerate(objects) if not o["ignore"]]
        best = max(valid, key=lambda j: matrix[i, j]) if valid else None
        if best is not None and matrix[i, best] >= 0.5:
            if best not in used:
                tp += 1
                used.add(best)
                ious.append(float(matrix[i, best]))
                flags.append("tp")
            else:
                fp += 1
                flags.append("fp_duplicate")
        elif any(o["ignore"] and matrix[i, j] >= 0.5 for j, o in enumerate(objects)):
            flags.append("ignored")
        else:
            fp += 1
            flags.append("fp")
    n = sum(not o["ignore"] for o in objects)
    return dict(tp=tp, fp=fp, fn=n - tp, gt=n, ious=ious, matched_gt=sorted(used), flags=flags)


def stats(rows):
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    ious = [v for r in rows for v in r["ious"]]
    return dict(
        frames=len(rows),
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        matched_iou_mean=float(np.mean(ious)) if ious else None,
        matched_iou_p50=float(np.median(ious)) if ious else None,
    )


def accuracy():
    entries = load_json(ROOT / "positive_annotations.json")["entries"]
    out = []
    rows = []
    for mode in ("A0", "A1"):
        for video in sorted({e["video"] for e in entries}):
            path = ROOT / "runs" / video / mode / "frames.jsonl"
            if not path.exists():
                continue
            predictions = {
                r["frame"]: r for r in [json.loads(s) for s in path.read_text().splitlines()]
            }
            for e in entries:
                if e["video"] != video:
                    continue
                result = match(e, predictions[e["frame"]]["detections"])
                rows.append(dict(id=e["id"], video=video, frame=e["frame"], mode=mode, **result))
        for scope, videos in [
            (
                "primary_local_labelled_100_frames",
                [
                    "single_face_640",
                    "single_face_later_640",
                    "interview_new2_640",
                    "building_negative_640",
                ],
            ),
            ("all_local_diagnostic", sorted({e["video"] for e in entries})),
            ("single_person_more_reliable", ["single_face_640", "single_face_later_640"]),
            ("new_sources_primary_local", ["interview_new2_640", "building_negative_640"]),
            ("new_crowd_incomplete_diagnostic", ["interview_new_640"]),
        ]:
            out.append(
                dict(
                    mode=mode,
                    scope=scope,
                    **stats([r for r in rows if r["mode"] == mode and r["video"] in videos]),
                )
            )
        for video in sorted({e["video"] for e in entries}):
            out.append(
                dict(
                    mode=mode,
                    scope=video,
                    annotation_scope=next(
                        e["annotation_scope"] for e in entries if e["video"] == video
                    ),
                    **stats([r for r in rows if r["mode"] == mode and r["video"] == video]),
                )
            )
    write_json(ROOT / "positive_frame_results.json", rows)
    write_json(ROOT / "accuracy_results.json", out)
    slices = []
    for mode in ("A0", "A1"):
        for name, lo, hi in [("small", 0, 32), ("medium", 32, 96), ("large", 96, float("inf"))]:
            gt = tp = 0
            for r in rows:
                if r["mode"] != mode:
                    continue
                e = next(e for e in entries if e["id"] == r["id"])
                if e["annotation_scope"] != "exhaustive_visible_foreground_local":
                    continue
                for j, o in enumerate(e["objects"]):
                    size = o["bbox"][3] - o["bbox"][1]
                    if not o["ignore"] and lo <= size < hi:
                        gt += 1
                        tp += j in r["matched_gt"]
            slices.append(dict(mode=mode, scale=name, gt=gt, tp=tp, recall=tp / gt if gt else None))
    write_json(ROOT / "scale_results.json", slices)


def intervals(flags, fps):
    groups = []
    start = None
    for i, flag in enumerate([*flags, False]):
        if flag and start is None:
            start = i
        if not flag and start is not None:
            groups.append(
                dict(
                    start_frame=start,
                    end_frame_exclusive=i,
                    frames=i - start,
                    seconds=(i - start) / fps,
                )
            )
            start = None
    return groups


def video_negatives():
    reviews = load_json(ROOT / "negative_video_review.json")["videos"]
    results = []
    clips = {r["id"]: r for r in load_json(ROOT / "video_inputs.json")}
    for review in reviews:
        if review["status"] != "visual_reviewed_negative":
            continue
        for mode in ("A0", "A1"):
            records = [
                json.loads(s)
                for s in (ROOT / "runs" / review["id"] / mode / "frames.jsonl")
                .read_text()
                .splitlines()
            ]
            fps = clips[review["id"]]["fps"]
            flags = [bool(r["detections"]) for r in records]
            bouts = intervals(flags, fps)
            results.append(
                dict(
                    id=review["id"],
                    mode=mode,
                    frames=len(records),
                    false_positives=sum(len(r["detections"]) for r in records),
                    frames_with_fp=sum(flags),
                    hit_fraction=sum(flags) / len(flags),
                    fp_per_frame=sum(len(r["detections"]) for r in records) / len(records),
                    union_fp_seconds=sum(flags) / fps,
                    longest_fp_bout_seconds=max([b["seconds"] for b in bouts], default=0),
                    bouts=bouts,
                    note=(
                        "Duration is union of frames containing any false positive; no target "
                        "identity/tracking claim"
                    ),
                )
            )
    write_json(ROOT / "negative_video_results.json", results)


def temporal():
    clips = load_json(ROOT / "video_inputs.json")
    rows = []
    for item in clips:
        for mode in ("A0", "A1"):
            path = ROOT / "runs" / item["id"] / mode / "frames.jsonl"
            if not path.exists():
                continue
            records = [json.loads(s) for s in path.read_text().splitlines()]
            counts = [len(r["detections"]) for r in records]
            empty = intervals([n == 0 for n in counts], item["fps"])
            rows.append(
                dict(
                    id=item["id"],
                    mode=mode,
                    frames=len(counts),
                    frames_without_any_detection=sum(n == 0 for n in counts),
                    longest_no_output_seconds=max([b["seconds"] for b in empty], default=0),
                    no_output_bouts=empty,
                    note=(
                        "Output-level statistics only; zero output may reflect "
                        "absence/occlusion/small face; any output may include false positives; "
                        "not target-level continuous detection rate"
                    ),
                )
            )
    write_json(ROOT / "temporal_output_statistics.json", rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage", choices=["negative_images", "accuracy", "video_negatives", "temporal", "all"]
    )
    a = p.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if a.stage == "all":
        for f in [accuracy, video_negatives, temporal]:
            f()
    else:
        globals()[a.stage]()


if __name__ == "__main__":
    main()
