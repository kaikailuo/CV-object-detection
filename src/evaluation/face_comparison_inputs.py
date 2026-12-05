"""External experiment assets and shared deterministic input preparation."""

import hashlib
import json
from pathlib import Path

from src.detection.haar.detector import ScanConfig

C_SHA256 = "45ca361aa062acc1cf22ff0a460726ae78224a561d82c48548a013b7b27fa210"
SPLIT_SHA256 = "4217ae5da6d2cc74dde0b860d6aeccb4c78e4460f27fa336acf0a54c0d195bbc"
SCAN = ScanConfig(
    scale_factor=1.25, stride=4, min_support=1, group_epsilon=0.2, max_candidates=20000
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, document) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def load_assets(split_path: Path, model_path: Path, xml: Path | None = None):
    import cv2

    from src.detection.haar.opencv_compat import load_default_xml

    if cv2.__version__ != "4.12.0":
        raise ValueError("This experiment is restricted to OpenCV 4.12.0")
    if sha(model_path) != C_SHA256 or sha(split_path) != SPLIT_SHA256:
        raise ValueError("Model C or evaluation split does not match the fixed protocol")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    rows = split["development_images"]
    if (
        len(rows) != 100
        or sum(len(r["boxes"]) for r in rows) != 408
        or len({r["sha256"] for r in rows}) != 100
    ):
        raise ValueError("Expected 100 distinct development images / 408 boxes")
    banned = {r["sha256"] for r in split["sources"] if r.get("role") != "development_evaluation"}
    if any(r["sha256"] in banned for r in rows):
        raise ValueError("Evaluation overlaps a fitting/calibration/background source")
    xml = xml or Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    return rows, xml, load_default_xml(xml)


def read_input(row: dict, data_root: Path):
    from src.datasets.haar_preparation import bounded, gray_file

    path = data_root / row["path"]
    if sha(path) != row["sha256"]:
        raise ValueError(f"Input hash changed: {path}")
    original = gray_file(path)
    return original, bounded(original, 320)
