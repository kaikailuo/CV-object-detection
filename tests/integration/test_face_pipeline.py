import cv2
import numpy as np
import pytest

from cv_object_detection.detection.manager import DetectionManager
from cv_object_detection.detection.third_party.opencv_haar import OpenCVHaarFaceDetector
from cv_object_detection.pipeline.runner import PipelineRunner
from cv_object_detection.sources.opencv_source import OpenCVVideoSource
from cv_object_detection.visualization.opencv_renderer import OpenCVRenderer


def test_haar_video_pipeline_and_resource_release(tmp_path):
    path = tmp_path / "blank.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (64, 48))
    try:
        assert writer.isOpened()
        for _ in range(2):
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    finally:
        writer.release()
    detector = OpenCVHaarFaceDetector()
    manager = DetectionManager()
    manager.register(detector, use_public_preprocessing=False)
    results = []
    summary = PipelineRunner(
        OpenCVVideoSource(path), manager, renderer=OpenCVRenderer(tmp_path / "output")
    ).run(on_result=results.append)
    assert summary.frames_processed == 2
    assert all(not result.detections for result in results)
    assert all("detector:opencv_haar_face" in result.timings for result in results)
    with pytest.raises(RuntimeError):
        detector.detect(np.zeros((48, 64, 3), np.uint8))
