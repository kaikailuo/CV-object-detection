"""Convert an existing numbered image sequence without running a detector again."""

import re
from pathlib import Path

from cv_object_detection.visualization.opencv_renderer import read_image
from cv_object_detection.visualization.video_writer import OpenCVVideoWriter


def frames_to_video(folder: Path, output: Path, *, fps: float = 30.0) -> int:
    """Use only frame_NUMBER.jpg/png, in numeric order; refuse gaps/duplicates.

    Numbering may start at any index. No timestamps are inferred from filenames.
    """
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    indexed = []
    for path in folder.iterdir():
        match = re.fullmatch(r"frame_(\d+)\.(jpg|png)", path.name, re.IGNORECASE)
        if match and path.is_file():
            indexed.append((int(match.group(1)), path))
    indexed.sort(key=lambda item: item[0])
    if not indexed:
        raise ValueError(f"No frame_NUMBER.jpg/png images in {folder}")
    numbers = [number for number, _ in indexed]
    if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        raise ValueError("Frame numbers contain gaps or duplicates")
    writer = OpenCVVideoWriter(output, fps)
    try:
        for _, path in indexed:
            writer.write(read_image(path))
    finally:
        writer.close()
    return writer.frame_count
