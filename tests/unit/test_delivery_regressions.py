"""Regressions for the delivery defects; real inputs are tested by delivery_acceptance.py."""

import cv2
import numpy as np
import pytest

from cv_object_detection.core.models import BoundingBox, Detection, FramePacket
from cv_object_detection.detection.third_party.hog_svm_pedestrian import (
    HogSvmPedestrianConfig,
    HogSvmPedestrianDetector,
)
from cv_object_detection.evaluation.pedestrian_metrics import evaluate_per_window_fppw
from cv_object_detection.postprocessing.nms import (
    ClassAwareNMSPostprocessor,
    weighted_box_cluster_nms,
)


@pytest.mark.parametrize("scores", [(0.13, 0.22), (-0.3, -0.1), (0.0, 0.0)])
@pytest.mark.parametrize("scale", [1.0, 1.9976744186046511])
def test_weighted_mean_stays_within_members(scores, scale):
    width = 500 * scale
    detections = [
        Detection("person", BoundingBox(5, 10, width, 200), scores[0], "svm", "hog"),
        Detection("person", BoundingBox(10, 12, width, 205), scores[1], "svm", "hog"),
    ]
    result = weighted_box_cluster_nms(detections)[0]
    assert 5 <= result.bbox.x1 <= 10
    result.bbox.validate_bounds(width, 480)
    frame = FramePacket(0, 0, np.zeros((480, int(np.ceil(width)), 3), np.uint8), "edge")
    output = ClassAwareNMSPostprocessor(method="weighted_cluster").process(detections, frame)
    output[0].bbox.validate_bounds(width, 480)


def test_invalid_negative_candidate_still_fails_validation():
    frame = FramePacket(0, 0, np.zeros((480, 500, 3), np.uint8), "edge")
    invalid = Detection("person", BoundingBox(0, 0, 501, 200), -1, "svm", "hog")
    with pytest.raises(ValueError, match="exceeds"):
        ClassAwareNMSPostprocessor(score_threshold=0).process([invalid], frame)


@pytest.mark.parametrize("negative", [[0.9, 0.9, 0.1], [0.9, 0.8, 0.8], [0.9, 0.8, 0.1]])
def test_fppw_ties_respect_budget(negative):
    result = evaluate_per_window_fppw("ties", [1, 0.8], negative, 10000)
    assert sum(x >= result.threshold_at_1e4 for x in negative) <= 1


def test_stage_two_window_receives_unfiltered_proposal():
    image = np.random.default_rng(42).integers(0, 256, (128, 64, 3), dtype=np.uint8)
    detector = HogSvmPedestrianDetector(HogSvmPedestrianConfig(preprocess_mode="gaussian"))
    detector.load()

    class Verifier:
        def score(self, proposal):
            np.testing.assert_array_equal(proposal, image)
            assert not np.array_equal(proposal, cv2.GaussianBlur(image, (3, 3), 0))
            return 2.0

        def release(self):
            pass

        def score_batch(self, proposals):
            return np.array([self.score(proposal) for proposal in proposals])

    detector._stage2_verifier = Verifier()
    try:
        window_score = detector.score_window(image)
        stage_one = window_score * 2 - 2.0
        candidate = Detection("person", BoundingBox(0, 0, 64, 128), stage_one, "svm", "hog")
        refined = detector._refine_with_stage2(
            image, [candidate], [(0, 0, 64, 128)], iou_threshold=0.45, skip_nms=True
        )
        assert refined[0].score == pytest.approx(window_score)
    finally:
        detector.release()
