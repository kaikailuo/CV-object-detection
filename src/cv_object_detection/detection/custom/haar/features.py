"""Upright Haar features and exact integer integral images."""

import random
from dataclasses import dataclass
from math import sqrt

from .image import GrayImage


@dataclass(frozen=True)
class Rectangle:
    x: int
    y: int
    width: int
    height: int
    weight: int

    def __post_init__(self) -> None:
        if (
            any(type(v) is not int for v in vars(self).values())
            or min(self.x, self.y) < 0
            or min(self.width, self.height) < 1
            or self.weight == 0
        ):
            raise ValueError("Invalid weighted Haar rectangle")


@dataclass(frozen=True)
class HaarFeature:
    rectangles: tuple[Rectangle, ...]

    def __post_init__(self) -> None:
        if not self.rectangles or not all(isinstance(r, Rectangle) for r in self.rectangles):
            raise ValueError("A feature needs weighted rectangles")
        if sum(r.width * r.height * r.weight for r in self.rectangles) != 0:
            raise ValueError("Haar feature weights must cancel on constant images")


class IntegralImage:
    def __init__(self, image: GrayImage) -> None:
        self.width, self.height = image.width, image.height
        self.stride = image.width + 1
        count = self.stride * (image.height + 1)
        self.sums = [0] * count
        self.squares = [0] * count
        for y in range(image.height):
            row_sum = row_square = 0
            for x in range(image.width):
                pixel = image.pixels[y * image.width + x]
                row_sum += pixel
                row_square += pixel * pixel
                here = (y + 1) * self.stride + x + 1
                above = y * self.stride + x + 1
                self.sums[here] = self.sums[above] + row_sum
                self.squares[here] = self.squares[above] + row_square

    def rectangle_sum(self, x: int, y: int, width: int, height: int, *, square=False) -> int:
        if (
            any(type(v) is not int for v in (x, y, width, height))
            or min(x, y) < 0
            or min(width, height) < 1
            or x + width > self.width
            or y + height > self.height
        ):
            raise ValueError("Integral rectangle outside image")
        table = self.squares if square else self.sums
        a = y * self.stride + x
        b = a + width
        c = (y + height) * self.stride + x
        return table[c + width] - table[b] - table[c] + table[a]

    def normalization(self, x: int, y: int, size: int) -> float:
        area = size * size
        total = self.rectangle_sum(x, y, size, size)
        squared = self.rectangle_sum(x, y, size, size, square=True)
        variance = max(0.0, squared / area - (total / area) ** 2)
        # A fixed floor keeps constant/near-constant windows numerically defined.
        return area * max(sqrt(variance), 1.0)

    def feature_value(self, feature: HaarFeature, x: int, y: int, norm: float) -> float:
        return (
            sum(
                r.weight * self.rectangle_sum(x + r.x, y + r.y, r.width, r.height)
                for r in feature.rectangles
            )
            / norm
        )


def generate_features(size: int, *, step: int = 4, limit: int = 256, seed: int = 0):
    """Deterministically sample a coarse grid of 2-, 3-, and 4-rectangle features."""
    if any(type(v) is not int or v < 1 for v in (size, step, limit)) or step > size // 2:
        raise ValueError("Need positive feature settings and step <= window_size/2")
    features = []
    patterns = (
        (2, 1, ((0, 0, 1), (1, 0, -1))),
        (1, 2, ((0, 0, 1), (0, 1, -1))),
        (3, 1, ((0, 0, 1), (1, 0, -2), (2, 0, 1))),
        (1, 3, ((0, 0, 1), (0, 1, -2), (0, 2, 1))),
        (2, 2, ((0, 0, 1), (1, 0, -1), (0, 1, -1), (1, 1, 1))),
    )
    for columns, rows, cells in patterns:
        for width in range(step, size // columns + 1, step):
            for height in range(step, size // rows + 1, step):
                for y in range(0, size - rows * height + 1, step):
                    for x in range(0, size - columns * width + 1, step):
                        features.append(
                            HaarFeature(
                                tuple(
                                    Rectangle(
                                        x + dx * width, y + dy * height, width, height, weight
                                    )
                                    for dx, dy, weight in cells
                                )
                            )
                        )
    if len(features) > limit:
        indices = sorted(random.Random(seed).sample(range(len(features)), limit))
        features = [features[i] for i in indices]
    return tuple(features)
