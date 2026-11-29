"""Shared contracts: BGR uint8 images and zero-based, half-open pixel boxes."""

from dataclasses import dataclass, field
from math import isfinite

import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]


def validate_image(image: Image) -> None:
    if (
        image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 1
    ):
        raise ValueError("Expected nonempty H x W x 3 BGR uint8 image")


@dataclass(frozen=True)
class BoundingBox:
    """[x1, x2) x [y1, y2), origin top-left, original-frame pixels (float allowed)."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.x1, self.y1, self.x2, self.y2)):
            raise ValueError("Box coordinates must be finite")
        if self.x1 < 0 or self.y1 < 0 or self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Box must have nonnegative origin and positive area")

    @classmethod
    def from_xywh(cls, x: float, y: float, width: float, height: float) -> "BoundingBox":
        return cls(x, y, x + width, y + height)

    @classmethod
    def from_voc(cls, xmin: float, ymin: float, xmax: float, ymax: float) -> "BoundingBox":
        """VOC uses one-based inclusive pixel indices; subtract only from minima."""
        if xmin < 1 or ymin < 1 or xmax < xmin or ymax < ymin:
            raise ValueError("Invalid one-based inclusive VOC box")
        return cls(xmin - 1, ymin - 1, xmax, ymax)

    def rescaled(self, scale_x: float, scale_y: float) -> "BoundingBox":
        """Map detector coordinates to original pixels using explicit axis scales."""
        return BoundingBox(
            self.x1 * scale_x, self.y1 * scale_y, self.x2 * scale_x, self.y2 * scale_y
        )

    def validate_bounds(self, width: int, height: int) -> None:
        if self.x2 > width or self.y2 > height:
            raise ValueError("Box exceeds original image dimensions")


@dataclass(frozen=True)
class FramePacket:
    frame_index: int
    timestamp: float  # Seconds in source timeline; camera uses elapsed monotonic time.
    image: Image  # Original BGR frame, never mutated by downstream modules.
    source_id: str

    def __post_init__(self) -> None:
        validate_image(self.image)
        if self.frame_index < 0 or not isfinite(self.timestamp) or self.timestamp < 0:
            raise ValueError("Frame index and timestamp must be nonnegative and finite")
        if not self.source_id:
            raise ValueError("source_id must not be empty")


@dataclass(frozen=True)
class Detection:
    class_name: str
    bbox: BoundingBox
    score: float | None
    score_type: str  # e.g. none, synthetic, svm_decision; not assumed to be probability.
    detector_id: str

    def __post_init__(self) -> None:
        if not self.class_name or not self.detector_id or not self.score_type:
            raise ValueError("Class, detector ID and score semantics must be explicit")
        if self.score is not None and not isfinite(self.score):
            raise ValueError("Score must be finite or None")


@dataclass
class FrameResult:
    frame: FramePacket
    detections: list[Detection]
    timings: dict[str, float] = field(default_factory=dict)  # Wall-clock seconds.

    @property
    def processing_fps(self) -> float:
        seconds = self.timings.get("processing", 0.0)
        return 1.0 / seconds if seconds > 0 else 0.0


@dataclass(frozen=True)
class GroundTruthObject:
    class_name: str
    bbox: BoundingBox
    difficult: bool = False
    truncated: bool = False
    pose: str = "Unspecified"
    occluded: bool = False
    parts: tuple["GroundTruthObject", ...] = ()


@dataclass(frozen=True)
class GroundTruth:
    image_id: str
    filename: str
    width: int
    height: int
    objects: tuple[GroundTruthObject, ...]
