import numpy as np
import pytest

from cv_object_detection.sources.opencv_source import OpenCVVideoSource


def test_camera_adapter_success_failure_and_release(monkeypatch, image):
    class FakeCapture:
        released = False
        reads = 0

        def isOpened(self):
            return True

        def read(self):
            self.reads += 1
            return (True, image) if self.reads == 1 else (False, None)

        def release(self):
            self.released = True

    capture = FakeCapture()
    monkeypatch.setattr(
        "cv_object_detection.sources.opencv_source.cv2.VideoCapture", lambda device: capture
    )
    source = OpenCVVideoSource(0)
    try:
        source.open()
        result, timestamp = source.read()
        assert source.source_id == "camera:0"
        assert np.array_equal(result, image) and timestamp >= 0
        with pytest.raises(OSError, match="Camera read failed"):
            source.read()
    finally:
        source.close()
    source.close()
    assert capture.released
