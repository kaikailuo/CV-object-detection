import cv2
import numpy as np
import pytest

from cv_object_detection.detection.dummy import DummyDetector
from cv_object_detection.detection.manager import DetectionManager
from cv_object_detection.pipeline.runner import PipelineRunner
from cv_object_detection.sources.opencv_source import OpenCVVideoSource
from cv_object_detection.visualization.opencv_renderer import OpenCVRenderer


def test_real_video_decode_dummy_render_and_timing(tmp_path):
    path = tmp_path / "input.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (64, 48))
    try:
        assert writer.isOpened(), "MJPG VideoWriter unavailable on this environment"
        for value in (0, 40, 80):
            writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
    finally:
        writer.release()
    source = OpenCVVideoSource(path)
    manager = DetectionManager()
    manager.register(DummyDetector())
    frames = []
    runner = PipelineRunner(source, manager, renderer=OpenCVRenderer(tmp_path / "rendered"))
    summary = runner.run(on_result=frames.append)
    assert summary.frames_processed == 3 and summary.throughput_fps > 0
    assert [r.frame.frame_index for r in frames] == [0, 1, 2]
    assert [r.frame.timestamp for r in frames] == pytest.approx([0, 0.2, 0.4])
    assert len(list((tmp_path / "rendered").glob("*.jpg"))) == 3
    for result in frames:
        assert len(result.detections) == 1
        assert {
            "capture",
            "preprocessing",
            "detection",
            "postprocessing",
            "rendering",
            "processing",
            "total",
            "detector:dummy",
        } <= result.timings.keys()
        assert all(t >= 0 for t in result.timings.values())
        assert result.timings["total"] >= result.timings["processing"]
        assert result.processing_fps > 0
    with pytest.raises(RuntimeError):
        source.read()
    assert runner.run(max_frames=1).frames_processed == 1  # Reopens/reset frame capture.


class MemorySource:
    source_id = "memory"

    def __init__(self, image, fail_open=False):
        self.image = image
        self.closed = False
        self.fail_open = fail_open

    def open(self):
        if self.fail_open:
            raise OSError("open failed")

    def read(self):
        return self.image, 0.0

    def close(self):
        self.closed = True


@pytest.mark.parametrize(
    "failure", ["source", "load", "preprocess", "detect", "postprocess", "render", "callback"]
)
def test_cleanup_on_exception_at_each_stage(image, failure):
    released = []

    class FailingDummy(DummyDetector):
        def load(self):
            if failure == "load":
                raise OSError("load failed")
            super().load()

        def detect(self, frame):
            if failure == "detect":
                raise OSError("detect failed")
            return super().detect(frame)

        def release(self):
            released.append(True)
            super().release()

    class FailingPreprocessor:
        def process(self, frame):
            if failure == "preprocess":
                raise OSError("preprocess failed")
            return frame

    class FailingRenderer:
        closed = False

        def render(self, result):
            if failure == "render":
                raise OSError("render failed")
            return True

        def close(self):
            self.closed = True

    class FailingPostprocessor:
        def process(self, detections, frame):
            if failure == "postprocess":
                raise OSError("postprocess failed")
            return detections

    def callback(result):
        if failure == "callback":
            raise OSError("callback failed")

    source = MemorySource(image, fail_open=failure == "source")
    manager = DetectionManager()
    manager.register(FailingDummy())
    renderer = FailingRenderer()
    runner = PipelineRunner(
        source,
        manager,
        preprocessors=[FailingPreprocessor()],
        postprocessor=FailingPostprocessor(),
        renderer=renderer,
    )
    with pytest.raises(OSError, match="failed"):
        runner.run(max_frames=1, on_result=callback)
    assert source.closed and renderer.closed
    assert released == ([] if failure == "source" else [True])


def test_renderer_can_request_stop(image):
    class StopRenderer:
        closed = False

        def render(self, result):
            return False

        def close(self):
            self.closed = True

    renderer = StopRenderer()
    source = MemorySource(image)
    summary = PipelineRunner(source, DetectionManager(), renderer=renderer).run()
    assert summary.frames_processed == 1 and source.closed and renderer.closed


def test_public_resize_is_rejected_and_original_preserved(image):
    class Resize:
        def process(self, frame):
            frame[:] = 100
            return frame[::2, ::2]

    source = MemorySource(image)
    runner = PipelineRunner(source, DetectionManager(), preprocessors=[Resize()])
    with pytest.raises(ValueError, match="geometry"):
        runner.run(max_frames=1)
    assert source.closed and not image.any()


def test_nonexistent_video():
    with pytest.raises(FileNotFoundError):
        OpenCVVideoSource("nonexistent-test-video.avi").open()
