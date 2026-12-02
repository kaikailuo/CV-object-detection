"""OpenCV Haar cascade adapter; no training or custom Viola-Jones implementation."""

import hashlib
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

from cv_object_detection.core.models import BoundingBox, Detection, Image, validate_image


@dataclass(frozen=True)
class HaarConfig:
    scale_factor: float = 1.1
    min_neighbors: int = 3
    min_size: tuple[int, int] = (24, 24)
    equalize_hist: bool = False

    def __post_init__(self) -> None:
        if not isfinite(self.scale_factor) or self.scale_factor <= 1:
            raise ValueError("scale_factor must be finite and greater than one")
        if not isinstance(self.min_neighbors, int) or self.min_neighbors < 0:
            raise ValueError("min_neighbors must be a nonnegative integer")
        if len(self.min_size) != 2 or any(not isinstance(v, int) or v < 1 for v in self.min_size):
            raise ValueError("min_size must contain two positive integers")


class OpenCVHaarFaceDetector:
    def __init__(
        self,
        config: HaarConfig | None = None,
        *,
        model_path: Path | None = None,
        detector_id: str = "opencv_haar_face",
    ) -> None:
        if not detector_id:
            raise ValueError("detector_id must not be empty")
        self.config = config if config is not None else HaarConfig()
        self.detector_id = detector_id
        self.model_path = (
            Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if model_path is None
            else Path(model_path)
        )
        self._classifier = None

    def load(self) -> None:
        if self._classifier is not None:
            raise RuntimeError("Detector already loaded")
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)
        # FileStorage memory mode avoids OpenCV's narrow Windows filename API.
        classifier = cv2.CascadeClassifier()
        storage = cv2.FileStorage(
            self.model_path.read_text(encoding="utf-8"),
            cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY,
        )
        try:
            classifier.read(storage.getFirstTopLevelNode())
        finally:
            storage.release()
        if classifier.empty():
            raise ValueError(f"Cannot load cascade: {self.model_path}")
        if classifier.getFeatureType() != 0:
            raise ValueError("Expected a Haar feature cascade")
        self._classifier = classifier

    def detect(self, image: Image) -> list[Detection]:
        if self._classifier is None:
            raise RuntimeError("Load detector before detection")
        validate_image(image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self.config.equalize_hist:
            gray = cv2.equalizeHist(gray)
        boxes, _, weights = self._classifier.detectMultiScale3(
            gray,
            scaleFactor=self.config.scale_factor,
            minNeighbors=self.config.min_neighbors,
            minSize=self.config.min_size,
            outputRejectLevels=True,
        )
        weights = np.asarray(weights).reshape(-1)
        if len(boxes) != len(weights):
            raise ValueError("OpenCV returned inconsistent boxes and scores")
        height, width = image.shape[:2]
        results = []
        for (x, y, w, h), weight in zip(boxes, weights, strict=True):
            # OpenCV documents that returned rectangles can extend outside the image.
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(width, int(x + w)), min(height, int(y + h))
            if x2 <= x1 or y2 <= y1:
                continue
            results.append(
                Detection(
                    "face",
                    BoundingBox(x1, y1, x2, y2),
                    float(weight),
                    "opencv_level_weight",
                    self.detector_id,
                )
            )
        return results

    def metadata(self) -> dict:
        return {
            "detector_id": self.detector_id,
            "opencv_version": cv2.__version__,
            "model_filename": self.model_path.name,
            "model_sha256": hashlib.sha256(self.model_path.read_bytes()).hexdigest(),
            "config": asdict(self.config),
            "score_type": "opencv_level_weight",
            "score_is_probability": False,
        }

    def release(self) -> None:
        self._classifier = None
