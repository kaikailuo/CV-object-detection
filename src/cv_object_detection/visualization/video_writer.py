"""Constant-frame-rate OpenCV encoding, shared by rendering and frame conversion."""

from math import isfinite
from pathlib import Path

import cv2

from cv_object_detection.core.models import Image, validate_image


class OpenCVVideoWriter:
    """Write every supplied BGR frame once; playback FPS is not capture throughput.

    Odd dimensions are padded on the right/bottom to avoid silent codec cropping.
    Refuse existing outputs and geometry changes; close even after partial failure.
    """

    def __init__(self, path: Path, fps: float = 30.0) -> None:
        self.path = Path(path)
        if not isfinite(fps) or fps <= 0:
            raise ValueError("Video FPS must be finite and positive")
        codecs = {".mp4": "mp4v", ".avi": "MJPG"}
        if self.path.suffix.lower() not in codecs:
            raise ValueError("Choose an .mp4 or .avi video output")
        if self.path.exists():
            raise FileExistsError(self.path)
        self.fps = fps
        self.codec = codecs[self.path.suffix.lower()]
        self.frame_count = 0
        self._size: tuple[int, int] | None = None
        self._writer = None
        self._closed = False

    def write(self, image: Image) -> None:
        if self._closed:
            raise RuntimeError("Video writer is closed")
        validate_image(image)
        height, width = image.shape[:2]
        size = (width, height)
        if self._size is not None and size != self._size:
            raise ValueError("Video frames must have identical dimensions")
        if self._writer is None:
            if self.path.exists():
                raise FileExistsError(self.path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(self.path),
                cv2.VideoWriter_fourcc(*self.codec),
                self.fps,
                (width + width % 2, height + height % 2),
            )
            if not writer.isOpened():
                writer.release()
                raise OSError(f"Cannot open {self.codec} video writer: {self.path}")
            self._writer, self._size = writer, size
        if width % 2 or height % 2:
            image = cv2.copyMakeBorder(image, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT)
        self._writer.write(image)
        self.frame_count += 1

    def close(self) -> None:
        writer, self._writer = self._writer, None
        self._closed = True
        if writer is not None:
            writer.release()
