from cv_object_detection.core.models import BoundingBox, Detection, Image, validate_image


class DummyDetector:
    """TEST ONLY: emits fixed synthetic boxes, does not analyze image content."""

    def __init__(
        self, detector_id: str = "dummy", classes: tuple[str, ...] = ("dummy_object",)
    ) -> None:
        if not detector_id or not classes or any(not name for name in classes):
            raise ValueError("Dummy detector requires ID and nonempty classes")
        self.detector_id = detector_id
        self.classes = classes
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def detect(self, image: Image) -> list[Detection]:
        if not self._loaded:
            raise RuntimeError("DummyDetector must be loaded first")
        validate_image(image)
        height, width = image.shape[:2]
        bbox = BoundingBox(width * 0.25, height * 0.25, width * 0.75, height * 0.75)
        return [Detection(name, bbox, None, "synthetic", self.detector_id) for name in self.classes]

    def release(self) -> None:
        self._loaded = False
