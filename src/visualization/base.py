from typing import Protocol

from src.core.models import FrameResult


class Renderer(Protocol):
    def render(self, result: FrameResult) -> bool:
        """Consume result; return False to request orderly stop."""
        ...

    def close(self) -> None: ...
