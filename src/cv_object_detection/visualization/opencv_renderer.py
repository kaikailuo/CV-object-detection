from math import ceil, floor
from pathlib import Path

import cv2
import numpy as np

from cv_object_detection.core.models import BoundingBox, FrameResult, Image
from cv_object_detection.visualization.presentation import draw_presentation
from cv_object_detection.visualization.video_writer import OpenCVVideoWriter


def draw_box(image: Image, bbox: BoundingBox, label: str) -> None:
    """Convert half-open geometry to OpenCV's inclusive drawing endpoints."""
    height, width = image.shape[:2]
    x1, y1 = floor(bbox.x1), floor(bbox.y1)
    x2, y2 = min(width - 1, ceil(bbox.x2) - 1), min(height - 1, ceil(bbox.y2) - 1)
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 0), 1)
    cv2.putText(image, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 220, 0), 1)


def read_image(path: Path) -> Image:
    # imdecode/tofile also support paths with non-ASCII characters on Windows.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Cannot decode image: {path}")
    return image


def write_image(path: Path, image: Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Cannot encode image: {path}")
    encoded.tofile(path)


class OpenCVRenderer:
    """Image/video output and optional OpenCV window, independent of any detector."""

    def __init__(
        self,
        output_dir: Path | None = None,
        *,
        display: bool = False,
        video_path: Path | None = None,
        video_fps: float = 30.0,
        presentation: bool = False,
    ) -> None:
        if output_dir is None and video_path is None and not display:
            raise ValueError("Choose output_dir, video_path or display")
        self.output_dir = output_dir
        self.display = display
        self.presentation = presentation
        self._fps_ema = None
        self._window_open = False
        self._window_name = "Course pipeline - q to stop"
        self._video = OpenCVVideoWriter(video_path, video_fps) if video_path is not None else None

    def render(self, result: FrameResult) -> bool:
        image = result.frame.image.copy()
        for detection in result.detections:
            score = (
                f" {detection.score_type} (unscored)"
                if detection.score is None
                else f" {detection.score_type}={detection.score:.3g}"
            )
            draw_box(
                image, detection.bbox, f"{detection.class_name} [{detection.detector_id}]{score}"
            )
        cv2.putText(
            image,
            f"frame={result.frame.frame_index} process FPS={result.processing_fps:.1f}",
            (5, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
        )
        if self.presentation:
            fps = result.processing_fps
            self._fps_ema = fps if self._fps_ema is None else 0.9 * self._fps_ema + 0.1 * fps
            from dataclasses import asdict

            image = draw_presentation(
                result.frame.image, [asdict(d) for d in result.detections], self._fps_ema
            )
        if self.output_dir is not None:
            write_image(self.output_dir / f"frame_{result.frame.frame_index:06d}.jpg", image)
        if self._video is not None:
            self._video.write(image)
        if self.display:
            self._window_open = True
            cv2.imshow(self._window_name, image)
            return cv2.waitKey(1) & 0xFF != ord("q")
        return True

    def close(self) -> None:
        try:
            if self._video is not None:
                self._video.close()
        finally:
            if self._window_open:
                self._window_open = False
                cv2.destroyWindow(self._window_name)
