from cv_object_detection.core.models import FramePacket
from cv_object_detection.sources.base import VideoSource


class FrameCapture:
    """Assign frame indices; decoding and timestamps are provided by the source."""

    def __init__(self, source: VideoSource) -> None:
        self.source = source
        self._next_index = 0

    def read(self) -> FramePacket | None:
        raw = self.source.read()
        if raw is None:
            return None
        image, timestamp = raw
        frame = FramePacket(self._next_index, timestamp, image, self.source.source_id)
        self._next_index += 1
        return frame
