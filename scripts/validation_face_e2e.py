"""Frozen two-cascade face-only experiments through the production pipeline.

All changes are confined to independent experiment outputs. No detector defaults change.
"""

import argparse
import hashlib
import json
import logging
import os
import tarfile
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from cv_object_detection.detection.manager import DetectionManager
from cv_object_detection.detection.third_party.opencv_haar import HaarConfig, OpenCVHaarFaceDetector
from cv_object_detection.pipeline.runner import PipelineRunner
from cv_object_detection.sources.opencv_source import OpenCVVideoSource
from cv_object_detection.visualization.opencv_renderer import OpenCVRenderer, write_image
from cv_object_detection.visualization.video_writer import OpenCVVideoWriter

ROOT = Path("data/processed/algorithm_validation/20261203_validation_01/face_e2e")
OLD = Path("data/processed/e2e_validation/20261202_1745")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def montage(items, path, cols=5, size=(256, 180)):
    w, h = size
    canvas = np.full(((len(items) + cols - 1) // cols * h, cols * w, 3), 245, np.uint8)
    for n, (label, image) in enumerate(items):
        ih, iw = image.shape[:2]
        scale = min(w / iw, (h - 20) / ih)
        small = cv2.resize(
            image, (round(iw * scale), round(ih * scale)), interpolation=cv2.INTER_AREA
        )
        y, x = divmod(n, cols)
        x *= w
        y *= h
        canvas[y + 20 : y + 20 + small.shape[0], x : x + small.shape[1]] = small
        cv2.putText(
            canvas, str(label), (x + 3, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1
        )
    write_image(path, canvas)


def prepare():
    clips = []
    specs = [
        ("single_face", 5, 10, False),
        ("interview", 35, 10, False),
        ("shibuya", 10, 10, False),
        ("shibuya_close", 30, 10, False),
        ("negative", 0, 10, True),
        ("interview_new", 0, 10, False),
        ("interview_new2", 10, 10, False),
        ("water_negative", 0, 10, True),
        ("building_negative", 0, 10, True),
        ("lifts_negative", 0, 10, True),
        ("single_face_long", 0, 65, False),
    ]
    old_sources = {
        x["id"]: x for x in json.loads((OLD / "sources_verified.json").read_text(encoding="utf8"))
    }
    new_sources = {
        x["id"]: x for x in json.loads((ROOT / "sources.json").read_text(encoding="utf8"))
    }
    for name, start, seconds, negative in specs:
        base = (
            "shibuya"
            if name == "shibuya_close"
            else "single_face"
            if name == "single_face_long"
            else name
        )
        original = (
            OLD / "inputs" / f"{base}_original.webm"
            if base in old_sources
            else Path(new_sources[base]["path"])
        )
        for width in [640, 1280, 1920] if name in ("single_face", "shibuya") else [640]:
            if (ROOT / "inputs" / f"{name}_{width}.mp4").exists():
                raise FileExistsError(name)
            cap = cv2.VideoCapture(str(original))
            if not cap.isOpened():
                raise OSError(original)
            fps = cap.get(cv2.CAP_PROP_FPS)
            ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            # Portrait sources retain the same 640-pixel long dimension as landscapes.
            factor = width / max(ow, oh) if oh > ow else width / ow
            w = round(ow * factor / 2) * 2
            h = round(oh * factor / 2) * 2
            first = round(start * fps)
            n = round(seconds * fps)
            target = ROOT / "inputs" / f"{name}_{width}.mp4"
            writer = OpenCVVideoWriter(target, fps)
            frames = 0
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, first)
                for _ in range(n):
                    ok, image = cap.read()
                    if not ok:
                        break
                    writer.write(
                        cv2.resize(
                            image,
                            (w, h),
                            interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR,
                        )
                    )
                    frames += 1
            finally:
                cap.release()
                writer.close()
            record = dict(
                id=f"{name}_{width}",
                source=base,
                original=str(original),
                original_sha256=sha(original),
                start_frame=first,
                start_seconds=start,
                requested_seconds=seconds,
                frames=frames,
                fps=fps,
                seconds=frames / fps,
                width=w,
                height=h,
                original_width=ow,
                original_height=oh,
                scale=[w / ow, h / oh],
                padding=[0, 0, 0, 0],
                negative_review_pending=negative,
                path=str(target),
                sha256=sha(target),
                new_source=base in new_sources,
            )
            clips.append(record)
            print("PREPARED", record["id"], frames, flush=True)
    write_json(ROOT / "video_inputs.json", clips)
    # Fixed rules established before prediction or manual annotation.
    labels = []
    for item in clips:
        if item["id"] not in (
            "single_face_640",
            "interview_640",
            "interview_new_640",
            "interview_new2_640",
        ):
            continue
        cap = cv2.VideoCapture(item["path"])
        tiles = []
        for k, index in enumerate(np.linspace(0, item["frames"] - 1, 25, dtype=int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, image = cap.read()
            if not ok:
                raise OSError(item["id"])
            image_path = ROOT / "annotation_inputs" / f"{item['id']}_{k:02}.png"
            write_image(image_path, image)
            labels.append(
                dict(
                    id=f"{item['id']}_{k:02}",
                    video=item["id"],
                    frame=int(index),
                    image=str(image_path),
                    width=item["width"],
                    height=item["height"],
                    status="pending_manual_annotation",
                )
            )
            tiles.append((f"{k:02} f={index}", image))
        cap.release()
        montage(
            tiles,
            ROOT / "review" / f"annotate_{item['id']}.jpg",
            cols=5,
            size=(384, 280 if item["width"] > item["height"] else 700),
        )
    write_json(
        ROOT / "positive_annotation_manifest.json",
        dict(
            rule=(
                "25 linearly spaced frames including endpoints from each of four "
                "preselected positive clips; 100 total; selected before inference"
            ),
            entries=labels,
        ),
    )
    # Extract 160 original VOC non-person images, deterministically, without looking at predictions.
    archive = Path("data/raw/VOCtrainval_06-Nov-2007.tar")
    negatives = []
    with tarfile.open(archive) as t:
        prefix = "VOCdevkit/VOC2007"
        split = t.extractfile(prefix + "/ImageSets/Main/person_val.txt").read().decode()
        ids = [line.split()[0] for line in split.splitlines() if line.split()[1] == "-1"]
        ids.sort(key=lambda x: hashlib.sha256(("20261203:face-negative:" + x).encode()).hexdigest())
        for image_id in ids[:160]:
            payload = t.extractfile(f"{prefix}/JPEGImages/{image_id}.jpg").read()
            path = ROOT / "negative_images" / f"{image_id}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            negatives.append(
                dict(
                    id=image_id,
                    path=str(path),
                    sha256=sha(path),
                    width=image.shape[1],
                    height=image.shape[0],
                    status="pending_visual_review",
                    source=(
                        "VOC2007 val; original nonperson label is only candidate selection, not "
                        "face ground truth"
                    ),
                )
            )
    write_json(ROOT / "negative_image_manifest.json", dict(seed=20261203, entries=negatives))
    for start in range(0, len(negatives), 40):
        montage(
            [
                (str(start + i) + ":" + e["id"], cv2.imread(e["path"]))
                for i, e in enumerate(negatives[start : start + 40])
            ],
            ROOT / "review" / f"negative_images_{start:03}.jpg",
            cols=5,
            size=(300, 250),
        )
    # Full-frame audit sheets of each negative video, every frame represented, at 320px long side.
    for item in clips:
        if not item["negative_review_pending"]:
            continue
        cap = cv2.VideoCapture(item["path"])
        batch = []
        index = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            batch.append((str(index), image))
            index += 1
            if len(batch) == 60:
                montage(
                    batch,
                    ROOT / "review" / f"negative_video_{item['id']}_{index - 60:04}.jpg",
                    cols=6,
                    size=(240, 200),
                )
                batch = []
        cap.release()
        if batch:
            montage(
                batch,
                ROOT / "review" / f"negative_video_{item['id']}_{index - len(batch):04}.jpg",
                cols=6,
                size=(240, 200),
            )


def run():
    clips = json.loads((ROOT / "video_inputs.json").read_text(encoding="utf8"))
    rows = []
    for item in clips:
        for mode, filename in [
            ("A0", "haarcascade_frontalface_default.xml"),
            ("A1", "haarcascade_frontalface_alt.xml"),
        ]:
            if item["id"] == "single_face_long_640" and mode == "A0":
                continue
            destination = ROOT / "runs" / item["id"] / mode
            if (destination / "run.json").exists():
                rows.append(json.loads((destination / "run.json").read_text(encoding="utf8")))
                continue
            destination.mkdir(parents=True, exist_ok=True)
            detector = OpenCVHaarFaceDetector(
                HaarConfig(), model_path=Path(cv2.data.haarcascades) / filename
            )
            manager = DetectionManager()
            manager.register(detector)
            renderer = OpenCVRenderer(
                video_path=destination / "detections.mp4", video_fps=item["fps"]
            )
            records = []
            with (destination / "frames.jsonl").open("w", encoding="utf8") as stream:

                def on_result(result, records=records, stream=stream):
                    rec = dict(
                        frame=result.frame.frame_index,
                        timestamp=result.frame.timestamp,
                        timings=result.timings,
                        detections=[asdict(d) for d in result.detections],
                    )
                    records.append(rec)
                    stream.write(json.dumps(rec) + "\n")

                summary = PipelineRunner(
                    OpenCVVideoSource(item["path"]), manager, renderer=renderer
                ).run(on_result=on_result)
            times = np.array([r["timings"]["processing"] * 1000 for r in records])
            det = np.array([r["timings"]["detection"] * 1000 for r in records])
            row = dict(
                id=item["id"],
                mode=mode,
                input=item,
                model=detector.metadata(),
                frames=summary.frames_processed,
                expected_frames=item["frames"],
                elapsed_seconds=summary.elapsed_seconds,
                throughput_fps=summary.throughput_fps,
                processing_mean_ms=float(times.mean()),
                processing_p50_ms=float(np.median(times)),
                processing_p95_ms=float(np.percentile(times, 95)),
                detection_mean_ms=float(det.mean()),
                processing_fps=1000 / float(times.mean()),
                detection_count=sum(len(r["detections"]) for r in records),
                frames_with_detection=sum(bool(r["detections"]) for r in records),
                opencv_threads=cv2.getNumThreads(),
                performance_status=(
                    "exploratory; concurrent experiments; not independent formal performance"
                ),
            )
            write_json(destination / "run.json", row)
            rows.append(row)
            write_json(ROOT / "video_results.json", rows)
            print(
                "RUN",
                item["id"],
                mode,
                summary.frames_processed,
                round(summary.throughput_fps, 2),
                flush=True,
            )
    # One camera acquisition attempt only, including when resuming completed jobs.
    if (ROOT / "camera_probe.json").exists():
        return
    if (ROOT / "camera_probe.json").exists():
        return
    source = OpenCVVideoSource(0)
    try:
        source.open()
        sample = source.read()
        camera = dict(
            status="OPENED" if sample else "BLOCKED",
            note="Camera acquisition probe only; no claim of full camera validation",
        )
    except OSError as e:
        camera = dict(status="BLOCKED", error=repr(e))
    finally:
        source.close()
    write_json(ROOT / "camera_probe.json", camera)


def compare():
    clips = json.loads((ROOT / "video_inputs.json").read_text(encoding="utf8"))
    checks = []
    for item in clips:
        modes = ["A1"] if item["id"] == "single_face_long_640" else ["A0", "A1"]
        caps = [
            cv2.VideoCapture(str(ROOT / "runs" / item["id"] / m / "detections.mp4")) for m in modes
        ]
        out = ROOT / "comparisons" / f"{item['id']}_A0_A1.mp4"
        writer = (
            OpenCVVideoWriter(out, item["fps"]) if len(modes) == 2 and not out.exists() else None
        )
        count = 0
        try:
            while True:
                frames = [c.read() for c in caps]
                if not any(ok for ok, _ in frames):
                    break
                if not all(ok for ok, _ in frames):
                    raise ValueError("Unequal output lengths")
                images = [image for _, image in frames]
                if writer:
                    for mode, image in zip(modes, images, strict=True):
                        cv2.putText(
                            image, mode, (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
                        )
                    joined = np.hstack(images)
                    writer.write(joined)
                    if count in set(np.linspace(0, item["frames"] - 1, 6, dtype=int)):
                        write_image(ROOT / "cases" / f"{item['id']}_f{count:04}.jpg", joined)
                count += 1
        finally:
            for c in caps:
                c.release()
            if writer:
                writer.close()
        records = [
            sum(1 for _ in (ROOT / "runs" / item["id"] / m / "frames.jsonl").open()) for m in modes
        ]
        checks.append(
            dict(
                id=item["id"],
                decoded_outputs=count,
                input_frames=item["frames"],
                jsonl_lines=records,
                passed=count == item["frames"] and all(n == count for n in records),
            )
        )
        write_json(ROOT / "output_validation.json", checks)
        print("COMPARE", item["id"], count, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "run", "compare"])
    args = parser.parse_args()
    cv2.setNumThreads(2)
    cv2.ocl.setUseOpenCL(False)
    ROOT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO)
    write_json(
        ROOT / f"environment_{args.stage}.json",
        dict(
            opencv=cv2.__version__,
            threads=cv2.getNumThreads(),
            blas={
                k: os.environ.get(k)
                for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            },
        ),
    )
    globals()[args.stage]()


if __name__ == "__main__":
    main()
