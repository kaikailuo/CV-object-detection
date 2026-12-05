from typing import Protocol

from src.core.models import Image


class VideoSource(Protocol):
    source_id: str

    def open(self) -> None: ...
    def read(self) -> tuple[Image, float] | None:
        """Return decoded BGR image and seconds, or None at EOF/camera read failure."""
        ...

    def close(self) -> None: ...
