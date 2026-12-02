"""CMU's original landmark annotations and explicitly provisional derived boxes."""

import hashlib
import json
import re
import tarfile
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from math import isfinite
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from cv_object_detection.core.models import BoundingBox
from cv_object_detection.visualization.opencv_renderer import write_image

SOURCE_URL = "https://www.cs.cmu.edu/afs/cs/project/vision/vasc/idb/images/face/frontal_images/"
SUBSETS = {"A": "test", "B": "test-low", "C": "newtest"}
BOX_PROTOCOL = "landmark_square_v1_unreviewed"


@dataclass(frozen=True)
class LandmarkFace:
    subset: str
    filename: str
    points: tuple[tuple[float, float], ...]


class _LandmarkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_heading = False
        self.in_pre = False
        self.heading = ""
        self.subset = ""
        self.blocks: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag == "h1":
            self.in_heading, self.heading = True, ""
        if tag == "pre":
            self.in_pre = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "h1":
            self.in_heading = False
            match = re.search(r"Test Set ([ABC])\b", self.heading)
            self.subset = match.group(1) if match else ""
        if tag == "pre":
            self.in_pre = False

    def handle_data(self, data: str) -> None:
        if self.in_heading:
            self.heading += data
        if self.in_pre and self.subset:
            self.blocks.append((self.subset, data))


def parse_landmarks(html: str) -> list[LandmarkFace]:
    parser = _LandmarkParser()
    parser.feed(html)
    faces = []
    for subset, block in parser.blocks:
        for line in block.splitlines():
            fields = line.split()
            if not fields:
                continue
            if (
                len(fields) != 13
                or PurePosixPath(fields[0]).name != fields[0]
                or "\\" in fields[0]
                or ":" in fields[0]
                or not fields[0].lower().endswith(".gif")
            ):
                raise ValueError(f"Invalid landmark record: {line}")
            values = [float(value) for value in fields[1:]]
            if not all(isfinite(value) for value in values):
                raise ValueError("Landmarks must be finite")
            points = tuple(zip(values[::2], values[1::2], strict=True))
            faces.append(LandmarkFace(subset, fields[0], points))
    if not faces:
        raise ValueError("No upright A/B/C landmark records found")
    return faces


def derived_box(face: LandmarkFace, width: int, height: int) -> BoundingBox:
    """Project heuristic, NOT official GT: square centered between eyes and mouth.

    Side = twice max(inter-eye distance, eye-midpoint to mouth-center distance).
    Clip to image bounds. Freeze before measuring; do not tune to predictions.
    """
    left, right, _, _, mouth, _ = np.asarray(face.points, dtype=float)
    eyes = (left + right) / 2
    side = 2 * max(float(np.linalg.norm(left - right)), float(np.linalg.norm(mouth - eyes)))
    if side <= 0 or np.any(np.asarray(face.points) < 0):
        raise ValueError("Cannot derive a box from missing/degenerate landmarks")
    center = (eyes + mouth) / 2
    return BoundingBox(
        max(0.0, float(center[0] - side / 2)),
        max(0.0, float(center[1] - side / 2)),
        min(float(width), float(center[0] + side / 2)),
        min(float(height), float(center[1] + side / 2)),
    )


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_mit_cmu(archive: Path, annotations: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    faces = parse_landmarks(annotations.read_text(encoding="utf-8"))
    grouped: dict[tuple[str, str], list[LandmarkFace]] = {}
    for face in faces:
        grouped.setdefault((face.subset, face.filename), []).append(face)
    entries = []
    with tarfile.open(archive) as package:
        members = {}
        for member in package:
            parts = PurePosixPath(member.name).parts
            if member.isfile() and len(parts) >= 2 and parts[-2] in SUBSETS.values():
                if (
                    any(p in {"..", "/"} for p in parts)
                    or "\\" in member.name
                    or ":" in member.name
                    or not parts[-1].lower().endswith(".gif")
                ):
                    raise ValueError(f"Unsafe/unexpected archive image: {member.name}")
                key = (parts[-2], parts[-1])
                if key in members:
                    raise ValueError(f"Duplicate archive image: {key}")
                members[key] = member
        expected = {(SUBSETS[s], name) for s, name in grouped}
        if not expected <= set(members):
            raise ValueError(f"Missing annotated images: {expected - set(members)}")
        reverse_subsets = {directory: subset for subset, directory in SUBSETS.items()}
        for directory, filename in members:
            grouped.setdefault((reverse_subsets[directory], filename), [])
        output.mkdir(parents=True)
        for (subset, filename), objects in sorted(grouped.items()):
            member = members[(SUBSETS[subset], filename)]
            stream = package.extractfile(member)
            if stream is None:
                raise ValueError(f"Cannot read {filename}")
            with stream:
                payload = stream.read()
            image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"GIF decode failed: {filename}; check OpenCV GIF support")
            height, width = image.shape[:2]
            original = output / "original" / subset / filename
            original.parent.mkdir(parents=True, exist_ok=True)
            original.write_bytes(payload)
            relative = f"images/{subset}/{Path(filename).stem}.png"
            write_image(output / relative, image)
            entries.append(
                {
                    "image_id": f"{subset}/{Path(filename).stem}",
                    "subset": subset,
                    "image": relative,
                    "original": original.relative_to(output).as_posix(),
                    "original_sha256": hashlib.sha256(payload).hexdigest(),
                    "image_sha256": sha256(output / relative),
                    "width": width,
                    "height": height,
                    "faces": [
                        {
                            "landmarks": obj.points,
                            "bbox": list(vars(derived_box(obj, width, height)).values()),
                        }
                        for obj in objects
                    ],
                }
            )
    manifest = {
        "schema_version": 1,
        "source_url": SOURCE_URL,
        "archive_sha256": sha256(archive),
        "annotations_sha256": sha256(annotations),
        "box_protocol": BOX_PROTOCOL,
        "annotation_status": "unreviewed_project_heuristic",
        "purpose": "testing_only_no_training_or_parameter_selection",
        "image_count": len(entries),
        "face_count": len(faces),
        "images_per_subset": dict(Counter(e["subset"] for e in entries)),
        "images": entries,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
