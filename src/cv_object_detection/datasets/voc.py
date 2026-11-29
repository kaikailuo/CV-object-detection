"""PASCAL VOC XML adapter; no training or prediction functionality."""

from pathlib import Path
from xml.etree import ElementTree as ET

from cv_object_detection.core.models import BoundingBox, GroundTruth, GroundTruthObject


def _required_text(element: ET.Element, path: str) -> str:
    text = element.findtext(path)
    if text is None or not text.strip():
        raise ValueError(f"Missing VOC field: {path}")
    return text.strip()


def _flag(element: ET.Element, name: str) -> bool:
    value = element.findtext(name, "0").strip()
    if value not in {"0", "1"}:
        raise ValueError(f"Invalid VOC flag: {name}={value}")
    return value == "1"


def _object(element: ET.Element) -> GroundTruthObject:
    coordinates = [
        float(_required_text(element, f"bndbox/{key}")) for key in ("xmin", "ymin", "xmax", "ymax")
    ]
    return GroundTruthObject(
        class_name=_required_text(element, "name"),
        bbox=BoundingBox.from_voc(*coordinates),
        difficult=_flag(element, "difficult"),
        truncated=_flag(element, "truncated"),
        pose=element.findtext("pose", "Unspecified"),
        occluded=_flag(element, "occluded"),
        parts=tuple(_object(part) for part in element.findall("part")),
    )


def parse_voc_xml(xml: bytes | str) -> GroundTruth:
    """Keep all top-level objects, flags and optional parts, regardless of class."""
    root = ET.fromstring(xml)
    if root.tag != "annotation":
        raise ValueError("Expected VOC annotation root")
    filename = _required_text(root, "filename")
    width = int(_required_text(root, "size/width"))
    height = int(_required_text(root, "size/height"))
    if width < 1 or height < 1:
        raise ValueError("VOC image dimensions must be positive")
    objects = tuple(_object(obj) for obj in root.findall("object"))
    for obj in objects:
        obj.bbox.validate_bounds(width, height)
        for part in obj.parts:
            part.bbox.validate_bounds(width, height)
    return GroundTruth(Path(filename).stem, filename, width, height, objects)


def load_voc_xml(path: Path) -> GroundTruth:
    return parse_voc_xml(path.read_bytes())
