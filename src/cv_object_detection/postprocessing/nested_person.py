"""Opt-in lower-body duplicate heuristic; not a full-body/occlusion classifier.

Containment can reveal duplicates missed by IoU, but also occurs between people.
Require lower-edge alignment, a shared horizontal axis and a stronger large box.
This project-specific policy is not OpenCV groupRectangles or Adaptive NMS.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

from cv_object_detection.core.models import Detection, FramePacket
from cv_object_detection.postprocessing.results import Postprocessor, ValidateResults


@dataclass(frozen=True)
class NestedPersonConfig:
    min_containment: float = 0.9
    max_area_ratio: float = 0.5
    max_height_ratio: float = 0.7
    max_center_offset: float = 0.2  # Relative to the large box width.
    max_bottom_offset: float = 0.15  # Relative to the large box height.

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be finite and in (0, 1]")


def _area(detection: Detection) -> float:
    box = detection.bbox
    return (box.x2 - box.x1) * (box.y2 - box.y1)


def _is_lower_duplicate(small: Detection, large: Detection, config: NestedPersonConfig) -> bool:
    if (
        small.class_name != "person"
        or (small.class_name, small.detector_id, small.score_type)
        != (large.class_name, large.detector_id, large.score_type)
        or small.score is None
        or large.score is None
        or small.score > large.score
    ):
        return False
    a, b = small.bbox, large.bbox
    large_width, large_height = b.x2 - b.x1, b.y2 - b.y1
    if _area(small) / _area(large) > config.max_area_ratio:
        return False
    if (a.y2 - a.y1) / large_height > config.max_height_ratio:
        return False
    if abs((a.x1 + a.x2 - b.x1 - b.x2) / 2) > config.max_center_offset * large_width:
        return False
    if abs(a.y2 - b.y2) > config.max_bottom_offset * large_height:
        return False
    intersection = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(
        0.0, min(a.y2, b.y2) - max(a.y1, b.y1)
    )
    return intersection / _area(small) >= config.min_containment


class NestedPersonSuppression:
    """Run after the detector's existing policy, preserving scores and surviving boxes.

    Only retained large boxes may suppress a smaller box; removed boxes never
    become anchors. Unscored predictions and other classes pass through unchanged.
    """

    def __init__(self, base: Postprocessor, config: NestedPersonConfig | None = None) -> None:
        self.base = base
        self.config = config if config is not None else NestedPersonConfig()

    def process(self, detections: Sequence[Detection], frame: FramePacket) -> list[Detection]:
        detections = ValidateResults().process(self.base.process(detections, frame), frame)
        kept: list[int] = []
        for index in sorted(range(len(detections)), key=lambda i: -_area(detections[i])):
            if not any(
                _is_lower_duplicate(detections[index], detections[anchor], self.config)
                for anchor in kept
            ):
                kept.append(index)
        return [detections[index] for index in sorted(kept)]
