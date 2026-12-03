"""Boundary safeguards for the isolated Windows performance experiment."""

import sys
from pathlib import Path

import numpy as np
import pytest

from cv_object_detection.core.models import BoundingBox, Detection, FramePacket

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows-only telemetry entry")


def policy(threshold=None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from validation_performance import WorkingPoint

    return WorkingPoint(threshold)


def test_record_roundoff_but_reject_real_overflow():
    frame = FramePacket(0, 0, np.zeros((100, 100, 3), np.uint8), "numeric-case")
    p = policy()
    tiny = Detection("person", BoundingBox(20, 10, 100 + 1e-12, 100), 1, "svm_decision", "V2d")
    corrected = p.process([tiny], frame)
    assert corrected[0].bbox.x2 == 100
    assert tiny.bbox.x2 > 100  # Original prediction remains available for audit.
    assert p.roundoff_clamps[0]["overrun_px"] == tiny.bbox.x2 - 100
    bad = Detection("person", BoundingBox(20, 10, 100.001, 100), 1, "svm_decision", "V2d")
    with pytest.raises(ValueError, match="exceeds"):
        p.process([bad], frame)


def test_zero_working_point_keeps_candidate_threshold_separate():
    frame = FramePacket(0, 0, np.zeros((100, 100, 3), np.uint8), "score-case")
    dets = [
        Detection("person", BoundingBox(1, 1, 20, 40), score, "svm_decision", "V1b")
        for score in [-0.8, -0.01, 0.0, 1.0]
    ]
    assert [d.score for d in policy(0.0).process(dets, frame)] == [0.0, 1.0]
    assert len(policy().process(dets, frame)) == 4
