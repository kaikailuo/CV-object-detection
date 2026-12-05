"""Command-line assembly of real face/person detectors on the shared Pipeline."""

import argparse
import hashlib
import json
import logging
import platform
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from cv_object_detection.core.models import FrameResult
from cv_object_detection.detection.custom.haar.detector import ScanConfig
from cv_object_detection.detection.custom.python_haar import PythonHaarFaceDetector
from cv_object_detection.detection.manager import DetectionManager
from cv_object_detection.detection.pedestrian_presets import (
    PEDESTRIAN_PRESETS,
    build_preset_detector_and_postprocessor,
)
from cv_object_detection.detection.third_party.opencv_haar import HaarConfig, OpenCVHaarFaceDetector
from cv_object_detection.pipeline.runner import PipelineRunner
from cv_object_detection.postprocessing.nested_person import NestedPersonSuppression
from cv_object_detection.postprocessing.results import DetectorPostprocessor
from cv_object_detection.preprocessing.third_party.gaussian import GaussianBlur
from cv_object_detection.sources.opencv_source import OpenCVVideoSource
from cv_object_detection.visualization.opencv_renderer import OpenCVRenderer

logger = logging.getLogger(__name__)


def _file_metadata(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def build_detection_system(
    mode: str,
    *,
    pedestrian_preset: str = "baseline",
    models_dir: Path = Path("data/processed/pedestrian_models"),
    face_config: HaarConfig | None = None,
    face_model: Path | None = None,
    face_backend: str = "opencv",
    python_face_config: ScanConfig | None = None,
    use_public_preprocessing: bool = False,
    pedestrian_nested_suppression: bool = False,
) -> tuple[DetectionManager, DetectorPostprocessor, list[dict]]:
    """Construct adapters and report exact resources without opening video/hardware.

    baseline is an integration baseline only; callers explicitly choose the mode.
    Preset-specific internal and external postprocessing remain unchanged.
    """
    if mode not in {"face", "pedestrian", "both"}:
        raise ValueError(f"Unknown detection mode: {mode}")
    if face_backend not in {"opencv", "python"}:
        raise ValueError(f"Unknown face backend: {face_backend}")
    if pedestrian_nested_suppression and (mode == "face" or pedestrian_preset != "two_stage_best"):
        raise ValueError(
            "Nested person suppression requires pedestrian/both mode and two_stage_best"
        )
    manager = DetectionManager()
    policies = {}
    models = []
    if mode in {"face", "both"}:
        if face_backend == "python":
            if face_model is None:
                raise ValueError("Python face backend requires a project-trained JSON model")
            if face_config is not None:
                raise ValueError("Use python_face_config for the Python face backend")
            face = PythonHaarFaceDetector(face_model, python_face_config)
        else:
            face = OpenCVHaarFaceDetector(face_config, model_path=face_model)
        manager.register(face, use_public_preprocessing=use_public_preprocessing)
        models.append({**face.metadata(), "model_path": str(face.model_path.resolve())})
    if mode in {"pedestrian", "both"}:
        pedestrian, policy = build_preset_detector_and_postprocessor(pedestrian_preset, models_dir)
        manager.register(pedestrian, use_public_preprocessing=use_public_preprocessing)
        if pedestrian_nested_suppression:
            policy = NestedPersonSuppression(policy)
        policies[pedestrian.detector_id] = policy
        config = asdict(pedestrian.config)
        resources = {}
        effective_gamma = pedestrian.config.gamma_correction
        if pedestrian.config.model_source == "opencv_default":
            vector = np.asarray(cv2.HOGDescriptor_getDefaultPeopleDetector(), dtype=np.float32)
            resources["builtin_svm"] = {
                "source": "OpenCV HOGDescriptor_getDefaultPeopleDetector",
                "sha256_float32": hashlib.sha256(vector.tobytes()).hexdigest(),
            }
            if pedestrian_preset == "v1b":
                resources["calibration"] = _file_metadata(models_dir / "train_box_calibration.npz")
        else:
            for key in ("weights_path", "stage2_verifier_path"):
                path = config[key]
                if path is not None:
                    resources[key] = _file_metadata(path)
                    config[key] = str(path.resolve())
            resources["calibration"] = _file_metadata(models_dir / "train_box_calibration.npz")
            with np.load(pedestrian.config.weights_path) as data:
                if "gamma_correction" in data:
                    effective_gamma = bool(np.asarray(data["gamma_correction"]).item())
        models.append(
            {
                "detector_id": pedestrian.detector_id,
                "preset": pedestrian_preset,
                "config": config,
                "effective_gamma_correction": effective_gamma,
                "resources": resources,
                "external_postprocessor": (
                    {
                        "type": type(policy).__name__,
                        "config": asdict(policy.config),
                        "base": {"type": type(policy.base).__name__, **vars(policy.base)},
                    }
                    if isinstance(policy, NestedPersonSuppression)
                    else {"type": type(policy).__name__, **vars(policy)}
                ),
                "score_type": (
                    "hog_multifeature_svm_fusion"
                    if pedestrian.config.stage2_verifier_path is not None
                    else "svm_decision"
                ),
                "score_is_probability": False,
            }
        )
    return manager, DetectorPostprocessor(policies), models


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--video", type=Path)
    inputs.add_argument("--camera", type=int)
    parser.add_argument("--mode", choices=("face", "pedestrian", "both"), required=True)
    parser.add_argument("--pedestrian-preset", choices=PEDESTRIAN_PRESETS, default="v1b")
    parser.add_argument("--opencv-threads", type=int, default=4)
    parser.add_argument("--models-dir", type=Path, default=Path("data/processed/pedestrian_models"))
    parser.add_argument(
        "--pedestrian-nested-suppression",
        action="store_true",
        help="Opt-in lower-body duplicate heuristic for two_stage_best; off by default",
    )
    parser.add_argument("--face-model", type=Path)
    parser.add_argument("--face-backend", choices=("opencv", "python"), default="opencv")
    parser.add_argument("--python-face-stride", type=int, default=4)
    parser.add_argument("--python-face-min-support", type=int, default=1)
    parser.add_argument("--face-cascade", choices=("default", "alt"), default="default")
    parser.add_argument("--face-scale-factor", type=float, default=1.1)
    parser.add_argument("--face-min-neighbors", type=int, default=3)
    parser.add_argument("--face-min-size", type=int, default=24)
    parser.add_argument("--face-equalize-hist", action="store_true")
    parser.add_argument(
        "--blur-kernel", type=int, help="Optional public Gaussian blur; off by default"
    )
    parser.add_argument("--output", type=Path, default=Path("data/processed/system_demo"))
    parser.add_argument("--output-format", choices=("video", "frames", "both"), default="video")
    parser.add_argument("--video-fps", type=float, default=30.0, help="Output playback FPS only")
    parser.add_argument("--display", action="store_true", help="OpenCV window; q to stop")
    parser.add_argument(
        "--max-frames", type=int, help="Stop after N frames; default runs until EOF/q"
    )
    args = parser.parse_args(argv)
    if args.opencv_threads < 1:
        parser.error("--opencv-threads must be positive")
    cv2.setNumThreads(args.opencv_threads)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    source_input = args.video if args.video is not None else args.camera
    if args.video is not None and not args.video.is_file():
        parser.error(f"Video does not exist: {args.video}")
    try:
        preprocessing = () if args.blur_kernel is None else (GaussianBlur(args.blur_kernel),)
        manager, postprocessor, models = build_detection_system(
            args.mode,
            pedestrian_preset=args.pedestrian_preset,
            models_dir=args.models_dir,
            face_config=HaarConfig(
                args.face_scale_factor,
                args.face_min_neighbors,
                (args.face_min_size,) * 2,
                args.face_equalize_hist,
            )
            if args.face_backend == "opencv"
            else None,
            face_backend=args.face_backend,
            python_face_config=ScanConfig(
                scale_factor=args.face_scale_factor,
                stride=args.python_face_stride,
                min_support=args.python_face_min_support,
            )
            if args.face_backend == "python"
            else None,
            face_model=(
                args.face_model
                or Path(cv2.data.haarcascades) / f"haarcascade_frontalface_{args.face_cascade}.xml"
            )
            if args.face_backend == "opencv"
            else args.face_model,
            use_public_preprocessing=bool(preprocessing),
            pedestrian_nested_suppression=args.pedestrian_nested_suppression,
        )
        video_path = args.output / "detections.mp4" if args.output_format != "frames" else None
        renderer = OpenCVRenderer(
            args.output if args.output_format in {"frames", "both"} else None,
            display=args.display,
            video_path=video_path,
            video_fps=args.video_fps,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    for model in models:
        logger.info("Actual detector/model: %s", json.dumps(model, ensure_ascii=False))
    args.output.mkdir(parents=True)
    totals: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    resolutions: set[tuple[int, int]] = set()
    manifest = {
        "mode": args.mode,
        "source": str(source_input),
        "models": models,
        "public_blur_kernel": args.blur_kernel,
        "output_format": args.output_format,
        "playback_fps": args.video_fps if video_path is not None else None,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "opencv_threads": cv2.getNumThreads(),
        },
        "status": "started",
    }
    report_path = args.output / "run.json"

    def save_report() -> None:
        report_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", "utf-8")

    save_report()
    with (args.output / "frames.jsonl").open("w", encoding="utf-8") as records:

        def on_frame(result: FrameResult) -> None:
            totals.update(result.timings)
            counts.update(d.class_name for d in result.detections)
            height, width = result.frame.image.shape[:2]
            resolutions.add((width, height))
            records.write(
                json.dumps(
                    {
                        "frame_index": result.frame.frame_index,
                        "timestamp": result.frame.timestamp,
                        "width": width,
                        "height": height,
                        "timings_seconds": result.timings,
                        "detections": [asdict(d) for d in result.detections],
                    }
                )
                + "\n"
            )

        try:
            summary = PipelineRunner(
                OpenCVVideoSource(source_input),
                manager,
                preprocessors=preprocessing,
                postprocessor=postprocessor,
                renderer=renderer,
            ).run(max_frames=args.max_frames, on_result=on_frame)
        except BaseException as error:
            # Persist failure state and propagate; Runner already released its resources.
            manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
            save_report()
            raise
    frames = summary.frames_processed
    manifest.update(
        status="complete",
        frames_processed=frames,
        resolutions=sorted(resolutions),
        detections_by_class=dict(counts),
        elapsed_seconds=summary.elapsed_seconds,
        throughput_fps=summary.throughput_fps,
        mean_stage_ms={key: value * 1000 / frames for key, value in totals.items()}
        if frames
        else {},
        timing_scope=(
            "Loop throughput includes capture, processing, rendering/encoding and callback; "
            "excludes initialization/close. Stage timers are nested; not sensor-to-display latency."
        ),
    )
    save_report()
    logger.info("%d frames; loop %.2f FPS; report %s", frames, summary.throughput_fps, report_path)
    for stage, mean_ms in manifest["mean_stage_ms"].items():
        logger.info("%s mean %.3f ms/frame", stage, mean_ms)


if __name__ == "__main__":
    main()
