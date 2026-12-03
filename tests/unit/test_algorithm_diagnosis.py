"""Check evaluation semantics that can materially change experimental conclusions."""

import numpy as np
import pytest

from cv_object_detection.core.models import BoundingBox, Detection
from scripts.diagnosis_eval import ExperimentDetector, ellipse_mask, match_image, summarize


def entry(objects):
    return {
        "id": "one",
        "task": "pedestrian",
        "width": 100,
        "height": 100,
        "annotation_status": "original_voc_boxes",
        "objects": objects,
    }


def test_duplicate_and_difficult_predictions_do_not_inflate_true_positives():
    sample = entry(
        [{"bbox": [0, 0, 10, 20], "ignore": False}, {"bbox": [50, 50, 70, 90], "ignore": True}]
    )
    preds = [
        {"bbox": [0, 0, 10, 20], "score": 3},
        {"bbox": [0, 0, 10, 20], "score": 2},
        {"bbox": [50, 50, 70, 90], "score": 1},
    ]
    matched = match_image(sample, preds)
    assert matched["flags"] == ["tp", "fp", "ignored"]
    result = summarize([sample], [{"id": "one", "predictions": preds, "ms": 10}])
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 0)
    assert result["ignored_predictions"] == 1


def test_negative_zero_denominators_and_unlabelled_exclusion():
    negative = entry([])
    unknown = {**entry([]), "id": "unknown", "annotation_status": "unlabelled_diagnostic_only"}
    records = [
        {"id": "one", "predictions": [], "ms": 10},
        {"id": "unknown", "predictions": [{"bbox": [0, 0, 20, 20], "score": 1}], "ms": 20},
    ]
    result = summarize([negative, unknown], records)
    assert result["recall"] is None
    assert result["precision"] is None
    assert result["negative_fppi"] == 0
    assert result["n_evaluated"] == 1
    assert result["fp"] == 0


def test_equal_score_ap_uses_a_single_threshold():
    sample = entry([{"bbox": [0, 0, 10, 20], "ignore": False}])
    preds = [{"bbox": [0, 0, 10, 20], "score": 1}, {"bbox": [80, 80, 90, 90], "score": 1}]
    result = summarize([sample], [{"id": "one", "predictions": preds, "ms": 1}])
    assert result["ap50"] == pytest.approx(0.5)


def test_ellipse_axes_angle_and_rectangle_region_iou():
    mask = ellipse_mask([30, 10, 0, 50, 50], 100, 100)
    rotated = ellipse_mask([30, 10, np.pi / 2, 50, 50], 100, 100)
    assert np.array_equal(mask.T, rotated)
    assert mask.sum() == pytest.approx(np.pi * 30 * 10, rel=0.02)
    sample = {
        **entry([]),
        "task": "face",
        "annotation_status": "original_ellipses",
        "objects": [{"ellipse": [30, 10, 0, 50, 50], "ignore": False}],
    }
    result = match_image(sample, [{"bbox": [20, 40, 80, 60], "score": 1}])
    assert result["tp"] == 1
    assert result["ious"][0] == pytest.approx(np.pi / 4, rel=0.02)


def test_experiment_resize_restores_each_axis_and_keeps_input_unchanged():
    class FakeDetector:
        def detect(self, image):
            h, w = image.shape[:2]
            return [Detection("person", BoundingBox(0, 0, w, h), 1, "svm_decision", "fake")]

    adapter = object.__new__(ExperimentDetector)
    adapter.task = "pedestrian"
    adapter.config = {"work_width": 480}
    adapter.detector = FakeDetector()
    image = np.zeros((333, 501, 3), dtype=np.uint8)
    box = adapter.detect(image)[0].bbox
    assert box.x2 == pytest.approx(501)
    assert box.y2 == pytest.approx(333)
    assert image.shape == (333, 501, 3)
    assert not image.any()
