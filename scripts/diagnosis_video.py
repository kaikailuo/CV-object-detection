"""Review frozen candidate configs through the existing pipeline on five continuous clips."""

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from diagnosis_data import PREVIOUS
from diagnosis_eval import ExperimentDetector
from run_algorithm_diagnosis import write_json

from cv_object_detection.detection.manager import DetectionManager
from cv_object_detection.pipeline.runner import PipelineRunner
from cv_object_detection.sources.opencv_source import OpenCVVideoSource
from cv_object_detection.visualization.opencv_renderer import OpenCVRenderer
from cv_object_detection.visualization.video_writer import OpenCVVideoWriter


class PipelineExperimentDetector:
    def __init__(self, task: str, config: dict):
        self.task, self.config = task, config
        self.detector_id = "opencv_haar_face" if task == "face" else config["detector_id"]
        self.delegate = None

    def load(self):
        self.delegate = ExperimentDetector(self.task, self.config)

    def detect(self, image):
        if self.delegate is None:
            raise RuntimeError("Detector not loaded")
        return self.delegate.detect(image)

    def release(self):
        if self.delegate is not None:
            self.delegate.release()
            self.delegate = None


def clips(root: Path) -> list[dict]:
    manifest = root / "video_inputs.json"
    if manifest.exists():
        return json.loads(manifest.read_text())
    records = []
    for source, start_seconds in [
        ("single_face", 5),
        ("shibuya", 10),
        ("negative", 5),
        ("interview", 8),
        ("walking", 10),
    ]:
        original = PREVIOUS / "inputs" / f"{source}_20s_640.mp4"
        cap = cv2.VideoCapture(str(original))
        output = root / "videos" / "inputs" / f"{source}.mp4"
        fps = cap.get(cv2.CAP_PROP_FPS)
        start_frame = round(start_seconds * fps)
        n_frames = round(5 * fps)
        writer = OpenCVVideoWriter(output, fps)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            for _ in range(n_frames):
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f"Cannot decode {original}")
                writer.write(image)
        finally:
            cap.release()
            writer.close()
        records.append(
            {
                "source": source,
                "original": str(original),
                "start_frame": start_frame,
                "frames": n_frames,
                "fps": fps,
                "width": 640,
                "height": 480,
                "clip": output.relative_to(root).as_posix(),
                "seconds": n_frames / fps,
                "generalization_status": "previously observed source, diagnostic only",
            }
        )
    write_json(manifest, records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    root = args.output
    cv2.setNumThreads(args.threads)
    cv2.ocl.setUseOpenCL(False)
    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(root / "logs/video.log", encoding="utf-8"),
        ],
    )
    frozen = json.loads((root / "recommended_configs.json").read_text(encoding="utf-8"))
    inputs = clips(root)
    rows = []
    modes = []
    aliases = {}
    signatures = {}
    for mode in ("baseline", "balanced", "accuracy", "realtime"):
        signature = json.dumps(
            [frozen["tasks"][t][mode]["config"] for t in ("face", "pedestrian")], sort_keys=True
        )
        if signature in signatures:
            aliases[mode] = signatures[signature]
        else:
            modes.append(mode)
            signatures[signature] = mode
    write_json(root / "video_profile_aliases.json", aliases)
    # Identical config pairs do not need duplicate runs under another profile label.
    for repeat in range(3):
        order = modes[repeat % len(modes) :] + modes[: repeat % len(modes)]
        for mode in order:
            for item in inputs:
                destination = root / "videos" / f"{item['source']}_{mode}_r{repeat + 1}"
                destination.mkdir(parents=True, exist_ok=False)
                manager = DetectionManager()
                configs = {}
                for task in ("face", "pedestrian"):
                    selected = frozen["tasks"][task][mode]
                    configs[task] = selected
                    manager.register(PipelineExperimentDetector(task, selected["config"]))
                renderer = OpenCVRenderer(
                    video_path=destination / "detections.mp4", video_fps=item["fps"]
                )
                captured = []
                with (destination / "frames.jsonl").open("w", encoding="utf-8") as stream:

                    def on_result(result, captured=captured, stream=stream):
                        record = {
                            "frame": result.frame.frame_index,
                            "timings": result.timings,
                            "detections": [asdict(d) for d in result.detections],
                        }
                        captured.append(record)
                        stream.write(json.dumps(record) + "\n")

                    summary = PipelineRunner(
                        OpenCVVideoSource(root / item["clip"]), manager, renderer=renderer
                    ).run(on_result=on_result)
                if summary.frames_processed != item["frames"]:
                    raise ValueError("Frame count mismatch")
                times = np.array([r["timings"]["processing"] * 1000 for r in captured])
                row = {
                    "source": item["source"],
                    "mode": mode,
                    "repeat": repeat + 1,
                    "frames": summary.frames_processed,
                    "source_fps": item["fps"],
                    "processing_mean_ms": float(times.mean()),
                    "processing_p50_ms": float(np.median(times)),
                    "processing_p95_ms": float(np.percentile(times, 95)),
                    "processing_fps": 1000 / float(times.mean()),
                    "throughput_fps": summary.throughput_fps,
                    "elapsed_seconds": summary.elapsed_seconds,
                    "counts": {
                        cls: sum(d["class_name"] == cls for r in captured for d in r["detections"])
                        for cls in ("face", "person")
                    },
                    "configs": configs,
                    "opencv_threads": cv2.getNumThreads(),
                }
                write_json(destination / "run.json", row)
                rows.append(row)
                write_json(root / "video_results.json", rows)
                logging.info(
                    "%s %s r%d: %.2f FPS", item["source"], mode, repeat + 1, summary.throughput_fps
                )


if __name__ == "__main__":
    main()
