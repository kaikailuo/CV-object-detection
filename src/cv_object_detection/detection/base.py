from typing import Protocol

from cv_object_detection.core.models import Detection, Image


class Detector(Protocol):
    detector_id: str

    def load(self) -> None:
        """Initialize resources. Configuration is supplied through constructors."""
        ...

    def detect(self, image: Image) -> list[Detection]:
        """Receive BGR uint8; return original-image boxes; never mutate input."""
        ...

    def release(self) -> None:
        """Idempotent, including after partial load failure."""
        ...
