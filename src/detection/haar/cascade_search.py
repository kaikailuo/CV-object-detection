"""Project Python Haar engine: pretrained XML model search and postprocessing."""

import math
import sys
from dataclasses import dataclass

from .features import IntegralImage
from .image import GrayImage
from .xml_cascade import (
    DefaultCascade,
    f32,
    feature_response,
    normalization,
)

from .exact_resize import resize_exact


@dataclass(frozen=True)
class Config:
    scale_factor: float = 1.1
    min_neighbors: int = 3
    min_size: tuple[int, int] = (24, 24)
    max_size: tuple[int, int] = (0, 0)
    score_threshold: float | None = 1.0

    def __post_init__(self):
        if not math.isfinite(self.scale_factor) or self.scale_factor <= 1:
            raise ValueError("scale_factor must exceed one")
        if type(self.min_neighbors) is not int or self.min_neighbors < 0:
            raise ValueError("min_neighbors must be a nonnegative integer")
        for size in (self.min_size, self.max_size):
            if len(size) != 2 or any(type(v) is not int or v < 0 for v in size):
                raise ValueError("Expected a nonnegative size pair")
        if self.score_threshold is not None and not math.isfinite(self.score_threshold):
            raise ValueError("Invalid score threshold")


@dataclass(frozen=True)
class Scale:
    factor: float
    width: int
    height: int
    step: int
    window: int


@dataclass(frozen=True)
class Detection:
    rect: tuple[int, int, int, int]
    score: float
    reject_level: int = 25
    support: int = 1


def scales_for(width: int, height: int, config: Config) -> list[Scale]:
    # detectMultiScaleNoGrouping generates factors in double then stores float.
    factors = []
    factor = 1.0
    while round(24 * factor) <= min(width, height):
        factors.append(f32(factor))
        factor *= config.scale_factor
    maximum = config.max_size if all(config.max_size) else (width, height)
    selected = []
    for sc in factors:
        size = round(f32(24 * sc))
        if size > maximum[0] or size > maximum[1]:
            break
        if size < config.min_size[0] or size < config.min_size[1]:
            continue
        selected.append(sc)
    # Fall back to the closest scale, including non-grid min==max.
    if not selected and factors:
        selected = [
            min(
                factors,
                key=lambda sc: sum(
                    (extent - round(f32(24 * sc))) ** 2 for extent in config.min_size
                ),
            )
        ]
    return [
        Scale(
            sc,
            round(f32(width / sc)),
            round(f32(height / sc)),
            1 if sc >= 2 else 2,
            round(f32(24 * sc)),
        )
        for sc in selected
    ]


def run_at(model: DefaultCascade, integral: IntegralImage, x: int, y: int):
    """Return codes: low variance=-1; first-stage reject=0; pass=1.

    Subsequent rejects return the negated zero-based stage index. The scanner
    skips an extra horizontal step only on return 0, never on low variance.
    """
    norm = normalization(integral, x, y)
    if not norm.accepted:
        return -1, 0.0
    cache = {}
    for index, stage in enumerate(model.stages):
        score = 0.0
        for weak in stage.weak_classifiers:
            fi = weak.feature_index
            if fi not in cache:
                cache[fi] = feature_response(integral, model.features[fi], x, y, norm.inverse)
            score += weak.leaf(cache[fi])
        if score < stage.threshold:
            return -index, score
    return 1, score


def scan(image: GrayImage, model: DefaultCascade, config: Config, *, trace=False):
    candidates, scale_records = [], []
    for scale in scales_for(image.width, image.height, config):
        candidate_start = len(candidates)
        level = resize_exact(image, scale.width, scale.height)
        integral = IntegralImage(level)
        working_width, working_height = scale.width - 23, scale.height - 23
        visited, skipped = 0, 0
        positions = [] if trace else None
        for y in range(0, working_height, scale.step):
            x = 0
            while x < working_width:
                result, score = run_at(model, integral, x, y)
                visited += 1
                if positions is not None:
                    positions.append([x, y, result])
                if result == 1:
                    rect = (
                        round(f32(x * scale.factor)),
                        round(f32(y * scale.factor)),
                        scale.window,
                        scale.window,
                    )
                    candidates.append(Detection(rect, score))
                if result == 0:
                    x += scale.step
                    skipped += 1
                x += scale.step
        scale_records.append(
            {
                **vars(scale),
                "visited": visited,
                "first_stage_skips": skipped,
                "candidate_start": candidate_start,
                "candidate_count": len(candidates) - candidate_start,
                **({"positions": positions} if positions is not None else {}),
            }
        )
    return candidates, scale_records


def similar(first, second, eps):
    a, b = first.rect, second.rect
    delta = eps * (min(a[2], b[2]) + min(a[3], b[3])) * 0.5
    return (
        abs(a[0] - b[0]) <= delta
        and abs(a[1] - b[1]) <= delta
        and abs(a[0] + a[2] - b[0] - b[2]) <= delta
        and abs(a[1] + a[3] - b[1] - b[3]) <= delta
    )


def group_rectangles(candidates: list[Detection], threshold=3, eps=0.2):
    if threshold <= 0 or not candidates:
        return list(candidates)
    # partition's component membership is independent of union-find root choice;
    # enumerate components by first input appearance, as cv::partition does.
    parent = list(range(len(candidates)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i, first in enumerate(candidates):
        for j in range(i):
            if similar(first, candidates[j], eps):
                parent[find(i)] = find(j)
    components = {}
    for i, candidate in enumerate(candidates):
        components.setdefault(find(i), []).append(candidate)
    groups = []
    for members in components.values():
        count = len(members)
        inverse = f32(1.0 / count)
        rect = tuple(round(f32(f32(sum(c.rect[k] for c in members)) * inverse)) for k in range(4))
        best_level, best_score = 0, sys.float_info.min
        for candidate in members:
            if candidate.reject_level > best_level:
                best_level, best_score = candidate.reject_level, candidate.score
            elif candidate.reject_level == best_level and candidate.score > best_score:
                best_score = candidate.score
        groups.append(Detection(rect, best_score, best_level, count))
    retained = []
    for i, first in enumerate(groups):
        if first.support <= threshold:
            continue
        x, y, w, h = first.rect
        for j, second in enumerate(groups):
            if i == j or second.support <= threshold:
                continue
            bx, by, bw, bh = second.rect
            dx, dy = round(bw * eps), round(bh * eps)
            if (
                x >= bx - dx
                and y >= by - dy
                and x + w <= bx + bw + dx
                and y + h <= by + bh + dy
                and (second.support > max(3, first.support) or first.support < 3)
            ):
                break
        else:
            retained.append(first)
    return retained


def clip_objects(candidates: list[Detection], width: int, height: int):
    """Intersect grouped rectangles with the input frame.

    This is the documented input-frame intersection of native output rectangles,
    not tolerance/clip applied to integral windows or dataset-coordinate errors.
    Raw unclipped candidates must still be used as input to group_rectangles.
    """
    output = []
    for candidate in candidates:
        x, y, w, h = candidate.rect
        left, top = max(0, x), max(0, y)
        right, bottom = min(width, x + w), min(height, y + h)
        if right > left and bottom > top:
            output.append(
                Detection(
                    (left, top, right - left, bottom - top),
                    candidate.score,
                    candidate.reject_level,
                    candidate.support,
                )
            )
    return output


def detect(image: GrayImage, model: DefaultCascade, config: Config | None = None):
    config = config or Config()
    candidates, _ = scan(image, model, config)
    grouped = group_rectangles(candidates, config.min_neighbors)
    return [
        c
        for c in clip_objects(grouped, image.width, image.height)
        if config.score_threshold is None or c.score >= config.score_threshold
    ]
