import logging
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from time import perf_counter

from cv_object_detection.core.models import FrameResult, validate_image
from cv_object_detection.detection.manager import DetectionManager
from cv_object_detection.postprocessing.results import Postprocessor, ValidateResults
from cv_object_detection.preprocessing.base import Preprocessor
from cv_object_detection.sources.base import VideoSource
from cv_object_detection.sources.frame_capture import FrameCapture
from cv_object_detection.visualization.base import Renderer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunSummary:
    frames_processed: int
    elapsed_seconds: float

    @property
    def throughput_fps(self) -> float:
        return self.frames_processed / self.elapsed_seconds if self.elapsed_seconds > 0 else 0.0


class PipelineRunner:
    """Owns source, manager and renderer lifecycle for each synchronous run."""

    def __init__(
        self,
        source: VideoSource,
        manager: DetectionManager,
        *,
        preprocessors: Sequence[Preprocessor] = (),
        postprocessor: Postprocessor | None = None,
        renderer: Renderer | None = None,
    ) -> None:
        self.source = source
        self.manager = manager
        self.preprocessors = tuple(preprocessors)
        self.postprocessor = postprocessor if postprocessor is not None else ValidateResults()
        self.renderer = renderer

    def run(
        self,
        *,
        max_frames: int | None = None,
        on_result: Callable[[FrameResult], None] | None = None,
    ) -> RunSummary:
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be positive")
        with ExitStack() as resources:
            # Register cleanup before acquisition, including partially failed initialization.
            if self.renderer is not None:
                resources.callback(self.renderer.close)
            resources.callback(self.source.close)
            self.source.open()
            resources.callback(self.manager.release)
            self.manager.load()
            capture = FrameCapture(self.source)
            count = 0
            loop_started = perf_counter()
            while max_frames is None or count < max_frames:
                frame_started = perf_counter()
                frame = capture.read()
                if frame is None:
                    break
                timings = {"capture": perf_counter() - frame_started}
                started = perf_counter()
                image = frame.image.copy() if self.preprocessors else frame.image
                for preprocessor in self.preprocessors:
                    image = preprocessor.process(image)
                    validate_image(image)
                    if image.shape != frame.image.shape:
                        raise ValueError("Public preprocessing must preserve frame geometry")
                timings["preprocessing"] = perf_counter() - started
                started = perf_counter()
                detections, detector_timings = self.manager.detect(frame.image, image)
                timings["detection"] = perf_counter() - started
                timings.update(detector_timings)
                started = perf_counter()
                detections = self.postprocessor.process(detections, frame)
                timings["postprocessing"] = perf_counter() - started
                # processing excludes acquisition/rendering and includes dispatch/copy overhead.
                timings["processing"] = perf_counter() - frame_started - timings["capture"]
                result = FrameResult(frame, detections, timings)
                started = perf_counter()
                keep_running = self.renderer.render(result) if self.renderer is not None else True
                timings["rendering"] = perf_counter() - started
                timings["total"] = perf_counter() - frame_started
                count += 1
                if on_result is not None:
                    on_result(result)
                if not keep_running:
                    break
            summary = RunSummary(count, perf_counter() - loop_started)
            logger.info(
                "Processed %d frames; loop throughput %.2f FPS",
                summary.frames_processed,
                summary.throughput_fps,
            )
            return summary
