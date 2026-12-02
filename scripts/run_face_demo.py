"""Run the real OpenCV Haar baseline on an image, video or camera."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

from cv_object_detection.core.models import FramePacket, FrameResult
from cv_object_detection.detection.manager import DetectionManager
from cv_object_detection.detection.third_party.opencv_haar import HaarConfig, OpenCVHaarFaceDetector
from cv_object_detection.pipeline.runner import PipelineRunner
from cv_object_detection.sources.opencv_source import OpenCVVideoSource
from cv_object_detection.visualization.opencv_renderer import OpenCVRenderer, read_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--video", type=Path)
    inputs.add_argument("--camera", type=int)
    parser.add_argument("--output", type=Path, default=Path("data/processed/face_demo"))
    parser.add_argument(
        "--output-format",
        choices=("video", "frames", "both"),
        default="video",
        help="Video/camera output; single image input always saves a JPEG",
    )
    parser.add_argument(
        "--video-fps",
        type=float,
        default=30.0,
        help="Fixed playback FPS of output video, independent of measured processing FPS",
    )
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--scale-factor", type=float, default=1.1)
    parser.add_argument("--min-neighbors", type=int, default=3)
    parser.add_argument("--min-size", type=int, default=24)
    parser.add_argument("--equalize-hist", action="store_true")
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    detector = OpenCVHaarFaceDetector(
        HaarConfig(args.scale_factor, args.min_neighbors, (args.min_size,) * 2, args.equalize_hist),
        model_path=args.model,
    )
    save_frames = args.image is not None or args.output_format in {"frames", "both"}
    video_path = (
        args.output / "detections.mp4"
        if args.image is None and args.output_format in {"video", "both"}
        else None
    )
    renderer = OpenCVRenderer(
        args.output if save_frames else None,
        display=args.display,
        video_path=video_path,
        video_fps=args.video_fps,
    )
    if args.image is not None:
        try:
            detector.load()
            frame = FramePacket(0, 0, read_image(args.image), str(args.image))
            started = perf_counter()
            detections = detector.detect(frame.image)
            renderer.render(
                FrameResult(frame, detections, {"processing": perf_counter() - started})
            )
            logging.info("Detected %d faces", len(detections))
        finally:
            detector.release()
            renderer.close()
    else:
        manager = DetectionManager()
        manager.register(detector, use_public_preprocessing=False)
        source = args.video if args.video is not None else args.camera
        PipelineRunner(OpenCVVideoSource(source), manager, renderer=renderer).run(
            max_frames=args.max_frames
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "model.json").write_text(
        json.dumps(
            {
                **detector.metadata(),
                "output": {
                    "format": "frames" if args.image is not None else args.output_format,
                    "video_fps": args.video_fps if video_path is not None else None,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if video_path is not None and video_path.is_file():
        logging.info("Saved annotated video: %s (playback %.3f FPS)", video_path, args.video_fps)


if __name__ == "__main__":
    main()
