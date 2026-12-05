"""Fixed-point grayscale resize for the Haar engine pretrained-model path."""

import math

from .image import GrayImage


def axis_coefficients(source: int, target: int):
    if min(source, target) < 1:
        raise ValueError("Resize dimensions must be positive")
    # cv::resize with explicit dsize sets inv_scale=dst/src; interpolationLinear
    # uses softdouble(1)/softdouble(inv_scale), not a pre-rounded source/target.
    scale = 1.0 / (target / source)
    result = []
    for position in range(target):
        value = scale * (position + 0.5) - 0.5
        offset = math.floor(value)
        if offset < 0 or source == 1:
            result.append((0, 0, 256, 0))
        elif offset >= source - 1:
            result.append((source - 1, source - 1, 256, 0))
        else:
            right = round((value - offset) * 256)
            result.append((offset, offset + 1, 256 - right, right))
    return result


def resize_exact(image: GrayImage, width: int, height: int) -> GrayImage:
    if any(type(v) is not int or v < 1 for v in (width, height)):
        raise ValueError("Resize dimensions must be positive integers")
    if (width, height) == (image.width, image.height):
        return image
    xs = axis_coefficients(image.width, width)
    ys = axis_coefficients(image.height, height)
    cache = {}
    output = bytearray(width * height)
    for y, (y0, y1, top, bottom) in enumerate(ys):
        for source_y in (y0, y1):
            if source_y not in cache:
                start = source_y * image.width
                cache[source_y] = [
                    image.pixels[start + x0] * left + image.pixels[start + x1] * right
                    for x0, x1, left, right in xs
                ]
        first, second = cache[y0], cache[y1]
        for x in range(width):
            output[y * width + x] = (first[x] * top + second[x] * bottom + 32768) >> 16
        cache = {source_y: cache[source_y] for source_y in (y0, y1)}
    return GrayImage(width, height, bytes(output))
