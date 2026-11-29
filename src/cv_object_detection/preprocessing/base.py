from typing import Protocol

from cv_object_detection.core.models import Image


class Preprocessor(Protocol):
    def process(self, image: Image) -> Image:
        """Public stage: preserve BGR uint8 and geometry; do not mutate input.

        Detector-specific transforms belong inside its adapter. Such an adapter
        restores resized/cropped boxes to original coordinates before returning.
        """
        ...
