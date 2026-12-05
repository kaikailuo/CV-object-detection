"""Image-pyramid scanning and source-aware rectangle grouping, in pure Python."""

from dataclasses import dataclass
from math import isfinite, nextafter

from .features import IntegralImage
from .image import GrayImage
from .model import CascadeModel


@dataclass(frozen=True)
class ScanConfig:
    scale_factor: float = 1.25
    stride: int = 4
    min_support: int = 1
    group_epsilon: float = 0.2
    max_candidates: int = 20000

    def __post_init__(self) -> None:
        if (
            not isfinite(self.scale_factor)
            or self.scale_factor <= 1
            or not isfinite(self.group_epsilon)
            or not 0 <= self.group_epsilon <= 1
            or any(
                type(v) is not int or v < 1
                for v in (self.stride, self.min_support, self.max_candidates)
            )
        ):
            raise ValueError("Invalid pyramid, stride, grouping, or candidate limit")


@dataclass(frozen=True)
class Candidate:
    """Original-image half-open pixel box; score is the last-stage margin."""

    bbox: tuple[int, int, int, int]
    score: float
    support: int = 1


def _positions(length: int, size: int, stride: int):
    end = length - size
    positions = list(range(0, end + 1, stride))
    if positions[-1] != end:
        positions.append(end)
    return positions


def pyramid_windows(image: GrayImage, size: int, config: ScanConfig):
    """Yield level image, integral, location, and exact original/level scale ratios."""
    factor = 1.0
    previous = None
    while True:
        width, height = int(image.width / factor), int(image.height / factor)
        if min(width, height) < size:
            return
        if (width, height) != previous:
            level = image.resize(width, height)
            integral = IntegralImage(level)
            for y in _positions(height, size, config.stride):
                for x in _positions(width, size, config.stride):
                    yield level, integral, x, y, image.width / width, image.height / height
            previous = (width, height)
        # Avoid millions of identical rounded levels for a factor extremely close to 1.
        factor = max(factor * config.scale_factor, image.width / width, image.height / height)
        if (int(image.width / factor), int(image.height / factor)) == previous:
            factor = nextafter(
                max(
                    factor,
                    min(image.width / (width - 1), image.height / (height - 1)),
                ),
                float("inf"),
            )


def group_candidates(candidates: list[Candidate], config: ScanConfig) -> list[Candidate]:
    """Connected components of similar rectangles, followed by arithmetic means.

    This follows OpenCV's general grouping approach, without claiming identical
    rounding, scan positions, nested suppression, or score semantics.
    """
    parent = list(range(len(candidates)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i, first in enumerate(candidates):
        a = first.bbox
        for j in range(i):
            b = candidates[j].bbox
            delta = (
                config.group_epsilon
                * (min(a[2] - a[0], b[2] - b[0]) + min(a[3] - a[1], b[3] - b[1]))
                / 2
            )
            if all(abs(v - w) <= delta for v, w in zip(a, b, strict=True)):
                parent[find(i)] = find(j)
    groups: dict[int, list[Candidate]] = {}
    for i, candidate in enumerate(candidates):
        groups.setdefault(find(i), []).append(candidate)
    result = []
    for members in groups.values():
        count = len(members)
        if count >= config.min_support:
            box = tuple(int(sum(c.bbox[k] for c in members) / count + 0.5) for k in range(4))
            result.append(Candidate(box, max(c.score for c in members), count))
    return result


def detect(image: GrayImage, model: CascadeModel, config: ScanConfig | None = None):
    config = config or ScanConfig()
    candidates = []
    size = model.window_size
    for _, integral, x, y, sx, sy in pyramid_windows(image, size, config):
        accepted, score = model.classify(integral, x, y)
        if accepted:
            box = (
                int(x * sx),
                int(y * sy),
                min(image.width, int((x + size) * sx + 0.5)),
                min(image.height, int((y + size) * sy + 0.5)),
            )
            candidates.append(Candidate(box, score))
            if len(candidates) > config.max_candidates:
                raise ValueError("Candidate limit exceeded; use a stricter model or larger stride")
    return group_candidates(candidates, config)
