from collections import Counter
from collections.abc import Mapping, Sequence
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


class DetectorPostprocessor:
    """Route each detector's results to its own policy; unmatched results pass through.

    A score threshold in one policy must never filter another detector's output.
    Preserve detector group order and validate before and after policy execution.
    """

    def __init__(self, policies: Mapping[str, Postprocessor]) -> None:
        self.policies = dict(policies)

    def process(self, detections: Sequence[Detection], frame: FramePacket) -> list[Detection]:
        ValidateResults().process(detections, frame)
        grouped: dict[str, list[Detection]] = {}
        for detection in detections:
            grouped.setdefault(detection.detector_id, []).append(detection)
        outputs = []
        for detector_id, group in grouped.items():
            policy = self.policies.get(detector_id)
            results = group if policy is None else policy.process(group, frame)
            if any(d.detector_id != detector_id for d in results):
                raise ValueError(f"Postprocessor changed detector source: {detector_id}")
            outputs.extend(results)
        return ValidateResults().process(outputs, frame)


def count_classes(detections: Sequence[Detection]) -> dict[str, int]:
    return dict(Counter(detection.class_name for detection in detections))
