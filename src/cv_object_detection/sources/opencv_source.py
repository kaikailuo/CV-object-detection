import logging
from pathlib import Path
from time import perf_counter

import cv2

from cv_object_detection.core.models import Image

logger = logging.getLogger(__name__)


class OpenCVVideoSource:
    """OpenCV decoding adapter. int selects camera; Path/str selects a local file."""

    def __init__(self, source: str | Path | int) -> None:
        self.source = source if isinstance(source, int) else str(source)
        self.source_id = f"camera:{source}" if isinstance(source, int) else str(source)
        self._capture = None
        self._frame_index = 0
        self._started = 0.0

    def open(self) -> None:
        if self._capture is not None:
            raise RuntimeError("Source already open")
        if isinstance(self.source, str) and not Path(self.source).is_file():
            raise FileNotFoundError(self.source)
        self._capture = cv2.VideoCapture(self.source)
        if not self._capture.isOpened():
            self.close()
            raise OSError(f"Cannot open video source: {self.source_id}")
        self._frame_index = 0
        self._started = perf_counter()
        logger.info("Opened source %s", self.source_id)

    def read(self) -> tuple[Image, float] | None:
        if self._capture is None:
            raise RuntimeError("Source is not open")
        ok, image = self._capture.read()
        if not ok:
            if isinstance(self.source, int):
                raise OSError(f"Camera read failed: {self.source_id}")
            # OpenCV does not reliably distinguish file decode failure from EOF.
            return None
        if isinstance(self.source, int):
            timestamp = perf_counter() - self._started
        else:
            timestamp = self._capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            fps = self._capture.get(cv2.CAP_PROP_FPS)
            if timestamp <= 0 and fps > 0:
                timestamp = self._frame_index / fps
        self._frame_index += 1
        return image, timestamp

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
            logger.info("Closed source %s", self.source_id)
