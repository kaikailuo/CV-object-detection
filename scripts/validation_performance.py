"""Three-round frozen detector/image/video timing, with host interference evidence."""
# ruff: noqa: E402

import argparse
import csv
import hashlib
import json
import os
import sys
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

# Set before importing numerical libraries, including when invoked from a fresh shell.
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"

import cv2
import numpy as np
from validation_resources import compare, environment, snapshot

from cv_object_detection.core.models import BoundingBox
from cv_object_detection.detection.manager import DetectionManager
from cv_object_detection.detection.third_party.hog_svm_pedestrian import (
    HogSvmPedestrianConfig,
    HogSvmPedestrianDetector,
)
from cv_object_detection.detection.third_party.opencv_haar import HaarConfig, OpenCVHaarFaceDetector
from cv_object_detection.pipeline.runner import PipelineRunner
from cv_object_detection.postprocessing.results import ValidateResults
from cv_object_detection.sources.opencv_source import OpenCVVideoSource
from cv_object_detection.visualization.opencv_renderer import OpenCVRenderer


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_detector(job):
    cfg = dict(job["config"])
    if job["kind"] == "face":
        model = cfg.pop("model")
        cfg["min_size"] = tuple(cfg.get("min_size", [24, 24]))
        return OpenCVHaarFaceDetector(
            HaarConfig(**cfg), model_path=Path(cv2.data.haarcascades) / model
        )
    if cfg.get("model_source", "opencv_default") not in {"opencv_default", "opencv_daimler"}:
        raise ValueError("Only fixed OpenCV built-in models are authorized in this experiment")
    if cfg.get("weights_path") or cfg.get("stage2_verifier_path"):
        raise ValueError("Custom SVM/stage-two artifacts are excluded")
    for key in ("win_stride", "padding"):
        if key in cfg:
            cfg[key] = tuple(cfg[key])
    return HogSvmPedestrianDetector(HogSvmPedestrianConfig(**cfg))


class WorkingPoint:
    """Use existing geometry validation, then apply the frozen evaluation working point."""

    def __init__(self, threshold):
        self.threshold = threshold
        self.roundoff_clamps = []

    def process(self, detections, frame):
        # WBC can overshoot a frame edge by floating-point roundoff. Record and
        # repair only <=1e-6 px in this experiment; larger defects still fail.
        h, w = frame.image.shape[:2]
        adapted = []
        for d in detections:
            overrun = max(d.bbox.x2 - w, d.bbox.y2 - h, 0)
            if 0 < overrun <= 1e-6:
                self.roundoff_clamps.append(
                    {"frame": frame.frame_index, "overrun_px": overrun, "raw_bbox": asdict(d.bbox)}
                )
                d = replace(
                    d, bbox=BoundingBox(d.bbox.x1, d.bbox.y1, min(d.bbox.x2, w), min(d.bbox.y2, h))
                )
            adapted.append(d)
        checked = ValidateResults().process(adapted, frame)
        if self.threshold is None:
            return checked
        return [d for d in checked if d.score is not None and d.score >= self.threshold]


def describe(values):
    x = np.asarray(values, dtype=float)
    return {
        "n": len(x),
        "mean_ms": float(x.mean()),
        "p50_ms": float(np.median(x)),
        "p95_ms": float(np.percentile(x, 95)),
        "min_ms": float(x.min()),
        "max_ms": float(x.max()),
        "std_ms": float(x.std()),
        "fps": 1000 / float(x.mean()),
    }


def extract_images(path, count=16):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Cannot open {path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, n - 1, count, dtype=int).tolist()
    images = []
    try:
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise OSError(f"Cannot read {path} frame {index}")
            images.append(frame)
    finally:
        cap.release()
    return images, indices


def interference(samples):
    active = []
    total = []
    for a, b in zip(samples[:-1], samples[1:], strict=True):
        delta = compare(a, b)
        total.append(delta["system_cpu_percent"])
        active.extend(
            p
            for p in delta["active_processes"]
            if p["pid"] != os.getpid()
            and (p["name"].lower().startswith("python") or "ffmpeg" in p["name"].lower())
            and p["cpu_one_core_percent"] > 25
        )
    visible = max(len(s["processes"]) for s in samples)
    return {
        "status": "INTERFERED"
        if active
        else "HOST_VISIBILITY_BLOCKED"
        if visible < 15
        else "NO_BUSY_EXPERIMENT_OBSERVED",
        "host_process_visibility_count": visible,
        "busy_other_compute_samples": active,
        "system_cpu_mean_percent": float(np.mean([v for v in total if v is not None]))
        if any(v is not None for v in total)
        else None,
        "scope": "One-second host snapshots; ordinary background apps remain active. "
        "No claim of physical host exclusivity or fixed CPU clocks.",
    }


def timed_job(job, output, repeat, video_frames):
    output.mkdir(parents=True, exist_ok=False)
    images, indices = extract_images(job["video"])
    detector = make_detector(job)
    samples, stop = [snapshot()], threading.Event()

    def monitor():
        while not stop.wait(1):
            samples.append(snapshot())

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    latencies, predictions = [], []
    cpu_start, started = time.process_time(), time.perf_counter()
    try:
        detector.load()
        try:
            for image in images[:3]:
                detector.detect(image)
            for index, image in zip(indices, images, strict=True):
                t0 = time.perf_counter()
                dets = detector.detect(image)
                latencies.append(1000 * (time.perf_counter() - t0))
                predictions.append({"source_frame": index, "detections": [asdict(d) for d in dets]})
        finally:
            detector.release()
        manager = DetectionManager()
        manager.register(make_detector(job))
        frames = []
        source = OpenCVVideoSource(Path(job["video"]))
        cap = cv2.VideoCapture(job["video"])
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        policy = WorkingPoint(job.get("score_threshold"))
        with (output / "frames.jsonl").open("w", encoding="utf-8") as stream:

            def record(result):
                row = {
                    "frame": result.frame.frame_index,
                    "timings": result.timings,
                    "detections": [asdict(d) for d in result.detections],
                }
                stream.write(json.dumps(row) + "\n")
                frames.append(row)

            run = PipelineRunner(
                source,
                manager,
                postprocessor=policy,
                renderer=OpenCVRenderer(video_path=output / "output.mp4", video_fps=source_fps),
            ).run(max_frames=video_frames, on_result=record)
        if run.frames_processed != video_frames:
            raise ValueError(f"Incomplete source: {run.frames_processed}/{video_frames}")
        elapsed = time.perf_counter() - started
        process_cpu = time.process_time() - cpu_start
    finally:
        stop.set()
        watcher.join()
        samples.append(snapshot())
        write_json(output / "resources.json", samples)
    verify = cv2.VideoCapture(str(output / "output.mp4"))
    decoded = 0
    try:
        while verify.read()[0]:
            decoded += 1
    finally:
        verify.release()
    if decoded != video_frames:
        raise ValueError(f"Output incomplete {decoded}/{video_frames}")
    own = samples[-1]["processes"].get(str(os.getpid()), {})
    row = {
        "id": job["id"],
        "repeat": repeat,
        "config": job["config"],
        "video": job["video"],
        "input_sha256": sha256(job["video"]),
        "source_fps": source_fps,
        "image_indices": indices,
        "image_latencies_ms": latencies,
        "experiment_roundoff_clamps": policy.roundoff_clamps,
        "size": [images[0].shape[1], images[0].shape[0]],
        "image_count": len(images),
        "warmup_images": 3,
        "detection": describe(latencies),
        "pipeline_detection": describe([r["timings"]["detection"] * 1000 for r in frames]),
        "pipeline_frame_total": describe([r["timings"]["total"] * 1000 for r in frames]),
        "pipeline_processing": describe([r["timings"]["processing"] * 1000 for r in frames]),
        "loop_fps": run.throughput_fps,
        "loop_seconds": run.elapsed_seconds,
        "loop_frames": run.frames_processed,
        "decoded_output_frames": decoded,
        "encoded_playback_fps": source_fps,
        "cpu_seconds": process_cpu,
        "observed_seconds": elapsed,
        "cpu_one_core_percent": 100 * process_cpu / elapsed,
        "cpu_machine_percent": 100 * process_cpu / elapsed / os.cpu_count(),
        "rss_bytes": own.get("rss_bytes"),
        "peak_rss_bytes": own.get("peak_rss_bytes"),
        "rss_observed_peak_bytes": max(
            s["processes"].get(str(os.getpid()), {}).get("rss_bytes", 0) for s in samples
        ),
        "opencv_threads": cv2.getNumThreads(),
        "os_threads": own.get("threads"),
        "os_threads_observed_peak": max(
            s["processes"].get(str(os.getpid()), {}).get("threads", 0) for s in samples
        ),
        "available_memory_min_bytes": min(
            s["memory"]["available_bytes"] for s in samples if s["memory"]
        ),
        "interference": interference(samples),
        "timing_scope": "Images: warm detector calls, no read/render; pipeline: capture, "
        "detection, frozen score gate, render, MP4, JSONL callback. "
        "Loop excludes model/source initialization and writer close.",
    }
    write_json(output / "run.json", row)
    write_json(output / "image_predictions.json", predictions)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--video-frames", type=int, default=100)
    p.add_argument("--allow-interference", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(args.threads)
    cv2.ocl.setUseOpenCL(False)
    args.output.mkdir(parents=True, exist_ok=True)
    plan = json.loads(args.plan.read_text("utf-8"))
    write_json(
        args.output / "environment.json",
        {
            **environment(),
            "argv": sys.argv,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "plan_sha256": sha256(args.plan),
            "thread_environment": {
                k: v for k, v in os.environ.items() if k.endswith("NUM_THREADS")
            },
        },
    )
    before = snapshot()
    time.sleep(3)
    after = snapshot()
    gate = interference([before, after])
    write_json(args.output / "preflight.json", {"before": before, "after": after, "gate": gate})
    if gate["status"] != "NO_BUSY_EXPERIMENT_OBSERVED" and not args.allow_interference:
        print(json.dumps(gate), flush=True)
        raise SystemExit(75)
    rows = []
    for repeat in range(1, 4):
        jobs = plan["jobs"]
        order = jobs[repeat - 1 :] + jobs[: repeat - 1]
        for job in order:
            target = args.output / f"{job['id']}_r{repeat}"
            if (target / "run.json").exists():
                row = json.loads((target / "run.json").read_text("utf-8"))
            else:
                row = timed_job(job, target, repeat, args.video_frames)
            rows.append(row)
            write_json(args.output / "results.json", rows)
            print(
                f"{job['id']} r{repeat}: detection={row['detection']['fps']:.2f} "
                f"loop={row['loop_fps']:.2f} FPS {row['interference']['status']}",
                flush=True,
            )
    summary = []
    for job in plan["jobs"]:
        selected = [r for r in rows if r["id"] == job["id"]]
        mean_times = [r["detection"]["mean_ms"] for r in selected]
        loops = [r["loop_fps"] for r in selected]
        summary.append(
            {
                "id": job["id"],
                "rounds": len(selected),
                "detection_mean_ms": float(np.mean(mean_times)),
                "detection_round_min_ms": min(mean_times),
                "detection_round_max_ms": max(mean_times),
                "detection_mean_p50_ms": float(
                    np.mean([r["detection"]["p50_ms"] for r in selected])
                ),
                "detection_mean_p95_ms": float(
                    np.mean([r["detection"]["p95_ms"] for r in selected])
                ),
                "detection_fps": 1000 / float(np.mean(mean_times)),
                "loop_fps_mean": float(np.mean(loops)),
                "loop_fps_min": min(loops),
                "loop_fps_max": max(loops),
                "source_fps": selected[0]["source_fps"],
                "status": "INTERFERED"
                if any(
                    r["interference"]["status"] != "NO_BUSY_EXPERIMENT_OBSERVED" for r in selected
                )
                else "NO_BUSY_EXPERIMENT_OBSERVED",
            }
        )
    write_json(args.output / "summary.json", summary)
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
