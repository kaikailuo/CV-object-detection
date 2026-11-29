import numpy as np
import pytest

from cv_object_detection.core.models import BoundingBox, Detection, FramePacket
from cv_object_detection.datasets.voc import parse_voc_xml


def test_voc_full_image_and_single_pixel():
    assert BoundingBox.from_voc(1, 1, 8, 6) == BoundingBox(0, 0, 8, 6)
    assert BoundingBox.from_voc(3, 2, 3, 2) == BoundingBox(2, 1, 3, 2)


def test_xywh_and_explicit_scale_to_original():
    box = BoundingBox.from_xywh(2, 3, 4, 5)
    assert box == BoundingBox(2, 3, 6, 8)
    assert box.rescaled(2, 3) == BoundingBox(4, 9, 12, 24)
    box.validate_bounds(6, 8)
    with pytest.raises(ValueError, match="dimensions"):
        box.validate_bounds(5, 8)


def test_voc_fractional_part_coordinates_preserve_precision(voc_xml):
    xml = voc_xml.replace(b"<xmin>2</xmin>", b"<xmin>2.2105</xmin>")
    part = parse_voc_xml(xml).objects[0].parts[0]
    assert part.bbox.x1 == pytest.approx(1.2105)
    assert part.bbox.x2 == 3
    with pytest.raises(ValueError):
        BoundingBox.from_voc(2.9, 1, 2.1, 1)


@pytest.mark.parametrize(
    "coords", [(0, 0, 0, 1), (2, 0, 1, 2), (-1, 0, 1, 1), (0, 0, float("nan"), 1)]
)
def test_invalid_box(coords):
    with pytest.raises(ValueError):
        BoundingBox(*coords)


@pytest.mark.parametrize(
    "shape,dtype",
    [((2, 3), np.uint8), ((2, 3, 3), np.float32), ((0, 3, 3), np.uint8), ((2, 3, 4), np.uint8)],
)
def test_frame_rejects_wrong_image_contract(shape, dtype):
    with pytest.raises(ValueError):
        FramePacket(0, 0, np.zeros(shape, dtype=dtype), "fixture")


def test_score_semantics_and_absence():
    box = BoundingBox(0, 0, 1, 1)
    assert Detection("person", box, -2.5, "svm_decision", "test").score == -2.5
    assert Detection("person", box, None, "none", "test").score is None
    with pytest.raises(ValueError):
        Detection("person", box, float("inf"), "raw", "test")


def test_voc_keeps_non_target_objects_flags_and_parts(voc_xml):
    gt = parse_voc_xml(voc_xml)
    assert (gt.image_id, gt.width, gt.height) == ("000001", 8, 6)
    person, bird = gt.objects
    assert person.bbox == BoundingBox(0, 0, 8, 6)
    assert person.truncated and not person.difficult and person.pose == "Left"
    assert person.parts[0].class_name == "head"
    assert bird.class_name == "bird" and bird.difficult and bird.occluded
    assert bird.bbox == BoundingBox(2, 1, 3, 2)


def test_voc_rejects_missing_and_out_of_bounds_fields(voc_xml):
    with pytest.raises(ValueError, match="Missing VOC"):
        parse_voc_xml(voc_xml.replace(b"<filename>000001.jpg</filename>", b""))
    with pytest.raises(ValueError, match="dimensions"):
        parse_voc_xml(voc_xml.replace(b"<xmax>8</xmax>", b"<xmax>9</xmax>"))
