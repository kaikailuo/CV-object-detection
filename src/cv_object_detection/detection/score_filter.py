"""Score gate shared by the diagnostic experiment and production Haar adapter."""

from collections.abc import Sequence

from cv_object_detection.core.models import Detection


def filter_by_score(detections: Sequence[Detection], threshold: float) -> list[Detection]:
    """Keep scored detections at or above the inclusive threshold, preserving order."""
    return [d for d in detections if d.score is not None and d.score >= threshold]
