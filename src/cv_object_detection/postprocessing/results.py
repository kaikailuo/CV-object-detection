from collections import Counter
from collections.abc import Sequence
from typing import Protocol

from cv_object_detection.core.models import Detection, FramePacket


class Postprocessor(Protocol):
    def process(self, detections: Sequence[Detection], frame: FramePacket) -> list[Detection]: ...


class ValidateResults:
    """Validate original-image boxes; preserve order, overlapping boxes and score semantics.

    No cross-detector suppression: incomparable scores cannot justify dropping a box.
    Coordinate conversion is the responsibility of the corresponding detector adapter.
    """

    def process(self, detections: Sequence[Detection], frame: FramePacket) -> list[Detection]:
        height, width = frame.image.shape[:2]
        for detection in detections:
            detection.bbox.validate_bounds(width, height)
        return list(detections)


def count_classes(detections: Sequence[Detection]) -> dict[str, int]:
    return dict(Counter(detection.class_name for detection in detections))
