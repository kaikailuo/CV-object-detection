"""Prepare the upright MIT+CMU test set; optional downloads from the original host."""

import argparse
import logging
import urllib.request
from pathlib import Path

from cv_object_detection.datasets.mit_cmu import SOURCE_URL, prepare_mit_cmu

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/mit_cmu")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/mit_cmu")
    parser.add_argument("--download", action="store_true", help="Fetch missing official files")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.output.exists():
        parser.error("Output already exists; choose a fresh directory")
    if args.download:
        args.raw.mkdir(parents=True, exist_ok=True)
        for filename in ("images.tar", "list.html"):
            destination = args.raw / filename
            if not destination.exists():
                partial = destination.with_suffix(destination.suffix + ".part")
                with urllib.request.urlopen(SOURCE_URL + filename, timeout=60) as response:
                    with partial.open("wb") as stream:
                        while block := response.read(1024 * 1024):
                            stream.write(block)
                partial.replace(destination)
    manifest = prepare_mit_cmu(args.raw / "images.tar", args.raw / "list.html", args.output)
    logging.info("Prepared %s images / %s faces", manifest["image_count"], manifest["face_count"])


if __name__ == "__main__":
    main()
