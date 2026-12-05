"""Optional bridge to the existing NumPy video pipeline, NOT the pure-Python entry.

The training/inference package .haar remains independently usable with python -S.
This adapter imports the existing application's third-party image contracts.
"""

import hashlib
from dataclasses import asdict
from pathlib import Path

from cv_object_detection.core.models import BoundingBox, Detection, Image, validate_image

from .haar.detector import ScanConfig, detect
from .haar.image import GrayImage
from .haar.model import load_model


class PythonHaarFaceDetector:
    def __init__(
        self,
        model_path: Path,
        config: ScanConfig | None = None,
        *,
        detector_id: str = "python_haar_face",
    ) -> None:
        if not detector_id:
            raise ValueError("Detector ID must not be empty")
        self.model_path = Path(model_path)
        self.config = config or ScanConfig()
        self.detector_id = detector_id
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            raise RuntimeError("Detector already loaded")
        self._model = load_model(self.model_path)

    def detect(self, image: Image) -> list[Detection]:
        if self._model is None:
            raise RuntimeError("Load detector before detection")
        validate_image(image)
        height, width = image.shape[:2]
        # Own the bytes; grayscale math is explicit and does not call cv2/NumPy ops.
        pixels = bytes(
            (29 * b + 150 * g + 77 * r + 128) >> 8 for row in image.tolist() for b, g, r in row
        )
        results = detect(GrayImage(width, height, pixels), self._model, self.config)
        return [
            Detection(
                "face",
                BoundingBox(*c.bbox),
                c.score,
                "python_haar_last_stage_margin",
                self.detector_id,
            )
            for c in results
        ]

    def release(self) -> None:
        self._model = None

    def metadata(self) -> dict:
        model = self._model if self._model is not None else load_model(self.model_path)
        return {
            "detector_id": self.detector_id,
            "model_filename": self.model_path.name,
            "model_sha256": hashlib.sha256(self.model_path.read_bytes()).hexdigest(),
            "model_origin": "project_trained_json_not_opencv_xml",
            "window_size": model.window_size,
            "stages": len(model.stages),
            "config": asdict(self.config),
            "score_type": "python_haar_last_stage_margin",
            "score_is_probability": False,
        }
