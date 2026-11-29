"""Minimal pipeline demonstration using TEST-ONLY synthetic detections."""

import argparse
import logging
from collections import Counter
from pathlib import Path

from cv_object_detection.core.models import FrameResult
from cv_object_detection.detection.dummy import DummyDetector
from cv_object_detection.detection.manager import DetectionManager
from cv_object_detection.pipeline.runner import PipelineRunner
from cv_object_detection.preprocessing.third_party.gaussian import GaussianBlur
from cv_object_detection.sources.opencv_source import OpenCVVideoSource
from cv_object_detection.visualization.opencv_renderer import OpenCVRenderer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--video", type=Path)
    inputs.add_argument("--camera", type=int)
    parser.add_argument("--output", type=Path, default=Path("data/processed/dummy_demo"))
    parser.add_argument("--display", action="store_true", help="OpenCV window; q exits")
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument(
        "--blur-kernel",
        type=int,
        default=None,
        help="Optional public Gaussian blur; positive odd integer",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.warning("TEST ONLY: DummyDetector emits synthetic boxes, not real predictions")
    manager = DetectionManager()
    manager.register(DummyDetector())
    preprocessing = () if args.blur_kernel is None else (GaussianBlur(args.blur_kernel),)
    runner = PipelineRunner(
        OpenCVVideoSource(args.video if args.video is not None else args.camera),
        manager,
        preprocessors=preprocessing,
        renderer=OpenCVRenderer(args.output, display=args.display),
    )
    totals: Counter[str] = Counter()

    def record_timings(result: FrameResult) -> None:
        totals.update(result.timings)

    summary = runner.run(max_frames=args.max_frames, on_result=record_timings)
    if summary.frames_processed:
        for stage, seconds in totals.items():
            logging.info("Mean %s: %.3f ms/frame", stage, seconds * 1000 / summary.frames_processed)


if __name__ == "__main__":
    main()
