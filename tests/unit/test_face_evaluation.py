import pytest

from cv_object_detection.core.models import BoundingBox
from cv_object_detection.datasets.face_evaluation import intersection_over_union, match_boxes
from cv_object_detection.detection.third_party.ipol_face import parse_ipol_boxes


def test_matching_duplicates_empty_sets_and_iou():
    box = BoundingBox(0, 0, 10, 10)
    assert intersection_over_union(box, box) == 1
    result = match_boxes([box, box], [box])
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 0)
    assert match_boxes([], [box])["fn"] == 1
    assert match_boxes([box], [])["fp"] == 1
    assert match_boxes([], [])["matches"] == []
    with pytest.raises(ValueError):
        match_boxes([], [], 0)


def test_matching_reassigns_instead_of_losing_a_valid_pair():
    truth = [BoundingBox(0, 0, 10, 10), BoundingBox(5, 0, 15, 10)]
    predictions = [BoundingBox(2, 0, 12, 10), truth[0]]
    assert match_boxes(predictions, truth, 0.5)["tp"] == 2


def test_ipol_output_modes_and_axis_convention():
    output = "log\nIPOL_BOX 0 2 3 4\nIPOL_BOX 1 5 6 7\n"
    result = parse_ipol_boxes(output, 30, 30, 1)
    assert len(result) == 1 and result[0].bbox == BoundingBox(5, 6, 12, 13)
    assert result[0].score is None and result[0].detector_id == "ipol_face"
    assert parse_ipol_boxes("log only", 30, 30, 1) == []
    with pytest.raises(ValueError):
        parse_ipol_boxes("IPOL_BOX 1 20 20 20", 30, 30, 1)
    with pytest.raises(ValueError):
        parse_ipol_boxes("IPOL_BOX invalid", 30, 30, 1)
