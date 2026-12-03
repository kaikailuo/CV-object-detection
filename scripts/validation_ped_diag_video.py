"""Run three real walking clips through the existing complete single-detector pipeline."""

# ruff: noqa: E501 -- Keep recorded protocol prose intact.
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from validation_ped_diag_core import dump, image_write, sha

# isort: split

import cv2
import numpy as np

from cv_object_detection.core.models import BoundingBox
from cv_object_detection.detection.manager import DetectionManager
from cv_object_detection.detection.third_party.hog_svm_pedestrian import (
    HogSvmPedestrianConfig,
    HogSvmPedestrianDetector,
    create_opencv_default_baseline_config,
)
from cv_object_detection.pipeline.runner import PipelineRunner
from cv_object_detection.postprocessing.results import ValidateResults
from cv_object_detection.sources.opencv_source import OpenCVVideoSource
from cv_object_detection.visualization.opencv_renderer import OpenCVRenderer
from cv_object_detection.visualization.video_writer import OpenCVVideoWriter

BASE = Path("data/processed/e2e_validation/20261202_1745/inputs")


class ExperimentalOutputPolicy:
    """Clamp numerical overshoot only; keep candidate and display thresholds separate."""

    def __init__(self):
        self.corrections = []

    def process(self, detections, frame):
        h, w = frame.image.shape[:2]
        outputs = []
        for det in detections:
            b = det.bbox
            over = max(b.x2 - w, b.y2 - h, 0)
            if over > 1e-6:
                raise ValueError(f"Non-numerical box overshoot {over}")
            if over:
                self.corrections.append(
                    {
                        "frame": frame.frame_index,
                        "original_bbox": asdict(b),
                        "overshoot_pixels": over,
                    }
                )
                det = replace(det, bbox=BoundingBox(b.x1, b.y1, min(b.x2, w), min(b.y2, h)))
            if det.score is not None and det.score >= 0:
                outputs.append(det)
        return ValidateResults().process(outputs, frame)


def review(out):
    tiles = []
    sources = [
        ("shibuya", 10),
        ("shibuya", 20),
        ("shibuya", 30),
        ("shibuya", 40),
        ("walking", 40),
        ("walking", 60),
    ]
    for name, t in sources:
        cap = cv2.VideoCapture(str(BASE / (name + "_original.webm")))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, im = cap.read()
            assert ok
            im = cv2.resize(im, (640, 360))
            cv2.putText(
                im, f"{name} {t}s", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
            )
            tiles.append(im)
        finally:
            cap.release()
    image_write(
        out / "video_source_review.jpg",
        np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, 6, 2)]),
    )


def prepare(out):
    records = []
    # Frozen after inspecting original-source contact sheet, before detector outputs.
    for clip, name, start in [
        ("shibuya_approach", "shibuya", 25),
        ("shibuya_crossing", "shibuya", 35),
        ("shibuya_departure", "shibuya", 45),
    ]:
        source = BASE / (name + "_original.webm")
        dest = out / "inputs" / (clip + ".mp4")
        cap = cv2.VideoCapture(str(source))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = round(10 * fps)
        writer = OpenCVVideoWriter(dest, fps)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, round(start * fps))
            for i in range(frame_count):
                ok, im = cap.read()
                if not ok:
                    raise OSError(f"Early end {source} frame{i}")
                # Native16:9 content without black bars. Width960 keeps near full people above128px.
                im = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
                writer.write(im)
        finally:
            cap.release()
            writer.close()
        records.append(
            {
                "clip": clip,
                "source": str(source),
                "source_sha256": sha(source),
                "start_seconds": start,
                "start_frame": round(start * fps),
                "duration_seconds": 10,
                "frames": frame_count,
                "fps": fps,
                "size": [960, 540],
                "input": str(dest),
                "sha256": sha(dest),
                "resize": "aspect preserving INTER_AREA,no padding,audio omitted,mp4v lossy",
                "source_metadata": str(BASE / (name + "_source_metadata.json")),
                "generalization": "Previously observed source; new intervals for diagnostic application only; no ground-truth boxes.",
            }
        )
    dump(out / "video_inputs.json", records)
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["review", "run"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--calibration", type=Path)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "review":
        review(out)
        return
    manifest = out / "video_inputs.json"
    inputs = json.loads(manifest.read_text()) if manifest.exists() else prepare(out)
    with np.load(args.calibration) as data:
        margins = {
            key: float(data[key])
            for key in ["shrink_left", "shrink_right", "shrink_top", "shrink_bottom"]
        }
    common = dict(
        win_stride=(8, 8),
        padding=(8, 8),
        hit_threshold=-0.8,
        final_threshold=0,
        gamma_correction=False,
        nms_iou_threshold=0.45,
        **margins,
    )
    configs = {
        "V0": create_opencv_default_baseline_config(),
        "V1b": HogSvmPedestrianConfig(scale=1.05, nms_method="greedy", **common),
        "V2d": HogSvmPedestrianConfig(
            scale=1.03,
            border_pad_ratio=0.06,
            nms_method="weighted_cluster",
            preprocess_mode="gaussian",
            **common,
        ),
    }
    results = []
    for item in inputs:
        for name, cfg in configs.items():
            dest = out / "videos_workpoint0" / item["clip"] / name
            dest.mkdir(parents=True, exist_ok=True)
            if (dest / "run.json").exists():
                results.append(json.loads((dest / "run.json").read_text()))
                continue
            manager = DetectionManager()
            manager.register(HogSvmPedestrianDetector(cfg))
            renderer = OpenCVRenderer(video_path=dest / "detections.mp4", video_fps=item["fps"])
            policy = ExperimentalOutputPolicy()
            n_dets = 0
            pred_frames = 0
            all_times = []
            with (dest / "frames.jsonl").open("w", encoding="utf-8") as stream:

                def on_result(result, all_times=all_times):
                    nonlocal n_dets, pred_frames
                    n_dets += len(result.detections)
                    pred_frames += int(bool(result.detections))
                    row = {
                        "frame": result.frame.frame_index,
                        "timings": result.timings,
                        "detections": [asdict(d) for d in result.detections],
                    }
                    stream.write(json.dumps(row) + "\n")
                    all_times.append(result.timings["detection"] * 1000)

                run = PipelineRunner(
                    OpenCVVideoSource(Path(item["input"])),
                    manager,
                    postprocessor=policy,
                    renderer=renderer,
                ).run(on_result=on_result)
            assert run.frames_processed == item["frames"]
            row = {
                "clip": item["clip"],
                "model": name,
                "config": asdict(cfg),
                "frames": run.frames_processed,
                "source_fps": item["fps"],
                "total_detections": n_dets,
                "frames_with_detection": pred_frames,
                "loop_throughput_fps_exploratory": run.throughput_fps,
                "detection_mean_ms_exploratory": float(np.mean(all_times)),
                "performance_status": "INTERFERED exploratory concurrent accuracy work; not formal performance",
                "opencv_threads": cv2.getNumThreads(),
                "resource_cleanup": "PipelineRunner ExitStack source.close manager.release renderer.close invoked on return",
                "display_score_threshold": 0,
                "candidate_threshold": cfg.hit_threshold,
                "numerical_bounds_corrections": policy.corrections,
                "video_sha256": sha(dest / "detections.mp4"),
                "frames_sha256": sha(dest / "frames.jsonl"),
            }
            dump(dest / "run.json", row)
            results.append(row)
            dump(out / "video_results_workpoint0.json", results)
            print(
                f"{item['clip']} {name}: {run.frames_processed} frames {n_dets} detections",
                flush=True,
            )
        captures = [
            cv2.VideoCapture(
                str(out / "videos_workpoint0" / item["clip"] / name / "detections.mp4")
            )
            for name in configs
        ]
        writer = OpenCVVideoWriter(
            out / "videos_workpoint0" / (item["clip"] + "_comparison.mp4"), item["fps"]
        )
        case_frames = []
        try:
            for frame_index in range(item["frames"]):
                images = []
                for name, cap in zip(configs, captures, strict=True):
                    ok, image = cap.read()
                    assert ok
                    image = cv2.resize(image, (640, 360))
                    cv2.putText(
                        image, name, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
                    )
                    images.append(image)
                combined = np.hstack(images)
                writer.write(combined)
                if frame_index in [
                    0,
                    round(item["fps"] * 3),
                    round(item["fps"] * 6),
                    round(item["fps"] * 9),
                ]:
                    case_frames.append(combined)
        finally:
            for cap in captures:
                cap.release()
            writer.close()
        image_write(out / "cases" / (item["clip"] + "_video_review.jpg"), np.vstack(case_frames))
    dump(out / "video_results_workpoint0.json", results)


if __name__ == "__main__":
    main()
