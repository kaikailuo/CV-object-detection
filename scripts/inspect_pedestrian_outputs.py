"""Create reproducible contact sheets from the actual encoded formal outputs."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for scene in ("single_face", "shibuya", "negative", "interview", "walking"):
        tiles = []
        for variant in ("V0", "V3", "V4", "V5"):
            path = args.run / f"videos/pedestrian_{scene}_{variant}_r1/detections.mp4"
            cap = cv2.VideoCapture(str(path))
            try:
                frame_index = int(cap.get(cv2.CAP_PROP_FPS) * 2.5)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
                if not ok:
                    raise OSError(f"Cannot decode midpoint: {path}")
                tile = cv2.resize(frame, (384, 288))
                cv2.rectangle(tile, (0, 0), (384, 22), (0, 0, 0), -1)
                cv2.putText(
                    tile,
                    f"{scene} {variant} f{frame_index}",
                    (4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (255, 255, 255),
                    1,
                )
                tiles.append(tile)
            finally:
                cap.release()
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(args.run / "video_contact_sheet.jpg"), np.vstack(rows))


if __name__ == "__main__":
    main()
