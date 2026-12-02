import numpy as np
import pytest

from cv_object_detection.visualization.video_writer import OpenCVVideoWriter


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf")])
def test_invalid_playback_fps(tmp_path, fps):
    with pytest.raises(ValueError, match="FPS"):
        OpenCVVideoWriter(tmp_path / "video.mp4", fps)


def test_encoding_failure_releases_partial_writer(tmp_path, monkeypatch, image):
    released = []

    class BrokenWriter:
        def isOpened(self):
            return False

        def release(self):
            released.append(True)

    monkeypatch.setattr("cv2.VideoWriter", lambda *args: BrokenWriter())
    writer = OpenCVVideoWriter(tmp_path / "failed.mp4")
    try:
        with pytest.raises(OSError, match="Cannot open"):
            writer.write(image)
    finally:
        writer.close()
    assert released == [True]


def test_rejects_geometry_change_and_unsupported_extension(tmp_path, image):
    with pytest.raises(ValueError, match="mp4"):
        OpenCVVideoWriter(tmp_path / "video.txt")
    writer = OpenCVVideoWriter(tmp_path / "geometry.mp4")
    try:
        writer.write(image)
        with pytest.raises(ValueError, match="dimensions"):
            writer.write(np.zeros((24, 32, 3), np.uint8))
    finally:
        writer.close()
