"""Combine frame_NUMBER.jpg/png into an annotated video; no detection is repeated."""

import argparse
import logging
from pathlib import Path

from cv_object_detection.visualization.frame_video import frames_to_video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True, help="Folder of saved frames")
    parser.add_argument("--output", type=Path, required=True, help="New .mp4 or .avi file")
    parser.add_argument("--fps", type=float, default=30.0, help="Fixed playback FPS")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    count = frames_to_video(args.frames, args.output, fps=args.fps)
    logging.info(
        "Saved %d frames to %s; playback duration %.2f s at %.3f FPS",
        count,
        args.output,
        count / args.fps,
        args.fps,
    )


if __name__ == "__main__":
    main()
