"""Fetch bounded, traceable diagnosis resources; never install or train anything."""

import argparse
import hashlib
import json
import logging
import urllib.error
import urllib.request
from pathlib import Path
from time import monotonic


def fetch(url: str, destination: Path) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=30) as response:
        with destination.with_suffix(destination.suffix + ".part").open("wb") as stream:
            started = monotonic()
            while block := response.read(64 * 1024):
                stream.write(block)
                if monotonic() - started > 600:
                    raise TimeoutError("Download exceeded ten-minute total budget")
        resolved = response.url
    destination.with_suffix(destination.suffix + ".part").replace(destination)
    with destination.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "url": url,
        "resolved_url": resolved,
        "file": str(destination),
        "bytes": destination.stat().st_size,
        "sha256": digest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO)
    records = []
    urls = [
        (
            "https://raw.githubusercontent.com/opencv/opencv/4.12.0/modules/objdetect/include/opencv2/objdetect.hpp",
            "objdetect.hpp",
        ),
        (
            "https://raw.githubusercontent.com/opencv/opencv/4.12.0/modules/objdetect/src/hog.cpp",
            "hog.cpp",
        ),
        (
            "https://raw.githubusercontent.com/opencv/opencv/4.12.0/modules/objdetect/src/cascadedetect.cpp",
            "cascadedetect.cpp",
        ),
        ("http://vis-www.cs.umass.edu/fddb/FDDB-folds.tgz", "FDDB-folds.tgz"),
        ("https://tamaraberg.com/faceDataset/originalPics.tar.gz", "originalPics.tar.gz"),
    ]
    # The original archive mirror is used only if the original host fails.
    for url, filename in urls:
        destination = args.output / filename
        if destination.is_file():
            continue
        try:
            record = fetch(url, destination)
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            record = {"url": url, "status": "BLOCKED", "error": str(error)}
        records.append(record)
        logging.info("%s", record)
        (args.output / "downloads.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    if (
        not (args.output / "originalPics.tar.gz").exists()
        or not (args.output / "FDDB-folds.tgz").exists()
    ):
        api = "https://huggingface.co/api/datasets/tahirishaq10/fddb_dataset"
        try:
            metadata = json.loads(urllib.request.urlopen(api, timeout=25).read())
            (args.output / "mirror_metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )
            revision = metadata["sha"]
            for filename in ("FDDB-folds.tgz", "originalPics.tar.gz"):
                if not (args.output / filename).exists():
                    url = (
                        "https://huggingface.co/datasets/tahirishaq10/fddb_dataset/resolve/"
                        f"{revision}/{filename}?download=true"
                    )
                    records.append(fetch(url, args.output / filename))
                    logging.info("Downloaded %s", filename)
        except (urllib.error.URLError, TimeoutError, OSError, KeyError) as error:
            records.append({"url": api, "status": "BLOCKED", "error": str(error)})
        (args.output / "downloads.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
