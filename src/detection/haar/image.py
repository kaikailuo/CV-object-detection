"""Owned grayscale pixels, PGM input/output, and deterministic image operations."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GrayImage:
    width: int
    height: int
    pixels: bytes

    def __post_init__(self) -> None:
        if (
            type(self.width) is not int
            or type(self.height) is not int
            or self.width < 1
            or self.height < 1
            or not isinstance(self.pixels, bytes)
            or len(self.pixels) != self.width * self.height
        ):
            raise ValueError("Expected positive dimensions and width*height grayscale bytes")

    def crop(self, x: int, y: int, width: int, height: int) -> "GrayImage":
        if (
            any(type(v) is not int for v in (x, y, width, height))
            or min(x, y) < 0
            or min(width, height) < 1
            or x + width > self.width
            or y + height > self.height
        ):
            raise ValueError("Crop must be a nonempty integer rectangle inside the image")
        return GrayImage(
            width,
            height,
            b"".join(
                self.pixels[row * self.width + x : row * self.width + x + width]
                for row in range(y, y + height)
            ),
        )

    def resize(self, width: int, height: int) -> "GrayImage":
        """Bilinear sampling at pixel centers, with replicated boundary pixels."""
        if any(type(v) is not int or v < 1 for v in (width, height)):
            raise ValueError("Resize dimensions must be positive integers")
        if (width, height) == (self.width, self.height):
            return self
        result = bytearray(width * height)
        for y in range(height):
            sy = min(self.height - 1, max(0.0, (y + 0.5) * self.height / height - 0.5))
            y0 = int(sy)
            y1 = min(y0 + 1, self.height - 1)
            fy = sy - y0
            for x in range(width):
                sx = min(self.width - 1, max(0.0, (x + 0.5) * self.width / width - 0.5))
                x0 = int(sx)
                x1 = min(x0 + 1, self.width - 1)
                fx = sx - x0
                top = self.pixels[y0 * self.width + x0] * (1 - fx)
                top += self.pixels[y0 * self.width + x1] * fx
                bottom = self.pixels[y1 * self.width + x0] * (1 - fx)
                bottom += self.pixels[y1 * self.width + x1] * fx
                result[y * width + x] = int(top * (1 - fy) + bottom * fy + 0.5)
        return GrayImage(width, height, bytes(result))


_SPACE = b" \t\r\n\v\f"


def read_pgm(path: Path) -> GrayImage:
    """Read P2 or P5, 8-bit PGM. Do not strip whitespace from a binary raster."""
    data = path.read_bytes()
    position = 0

    def token() -> bytes:
        nonlocal position
        while position < len(data):
            if data[position] in _SPACE:
                position += 1
            elif data[position] == ord("#"):
                end = data.find(b"\n", position)
                position = len(data) if end < 0 else end + 1
            else:
                break
        start = position
        while position < len(data) and data[position] not in _SPACE + b"#":
            position += 1
        if position == start:
            raise ValueError(f"Truncated PGM: {path}")
        return data[start:position]

    magic = token()
    if magic not in (b"P2", b"P5"):
        raise ValueError("Only P2/P5 PGM images are supported")
    width, height, maximum = int(token()), int(token()), int(token())
    if min(width, height) < 1 or not 1 <= maximum <= 255:
        raise ValueError("PGM requires positive dimensions and maxval in [1,255]")
    if magic == b"P5":
        if position >= len(data) or data[position] not in _SPACE:
            raise ValueError("Missing P5 header/raster separator")
        # Treat CRLF as one header delimiter. All subsequent bytes are pixels.
        position += 2 if data[position : position + 2] == b"\r\n" else 1
        pixels = data[position:]
        if len(pixels) != width * height or any(p > maximum for p in pixels):
            raise ValueError("P5 raster length/value does not match its header")
    else:
        values = [int(token()) for _ in range(width * height)]
        if any(p < 0 or p > maximum for p in values):
            raise ValueError("P2 pixel outside maxval")
        try:
            token()
        except ValueError:
            pass
        else:
            raise ValueError("Extra P2 raster values")
        pixels = bytes(values)
    if maximum != 255:
        pixels = bytes((p * 255 + maximum // 2) // maximum for p in pixels)
    return GrayImage(width, height, pixels)


def write_pgm(path: Path, image: GrayImage) -> None:
    with path.open("xb") as stream:
        stream.write(f"P5\n{image.width} {image.height}\n255\n".encode("ascii"))
        stream.write(image.pixels)
