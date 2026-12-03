"""Optional experiment tests; run with the documented isolated runtime on PYTHONPATH."""

import numpy as np
import pytest

pytest.importorskip("norfair")
from scripts.temporal_stability import TemporalStabilizer


@pytest.mark.parametrize("profile", ["A1", "A2", "A3"])
@pytest.mark.parametrize("label", ["face", "person"])
def test_confirmation_gap_and_cut(profile, label):
    tracker = TemporalStabilizer(profile)
    detection = dict(class_name=label, bbox=dict(x1=10, y1=10, x2=40, y2=60), score=2)
    assert not tracker.update([detection], 0, 100, 100)
    active = []
    for i in range(1, 20):
        active = tracker.update([detection], i, 100, 100)
    assert active and all(d["class_name"] == label for d in active)
    assert tracker.update([], 20, 100, 100)[0]["predicted"]
    assert not tracker.update([], 21, 100, 100, cut=True)
    for i in range(22, 40):
        assert not tracker.update([], i, 100, 100)


def test_presentation_preserves_input():
    from cv_object_detection.visualization.presentation import draw_presentation

    image = np.zeros((120, 160, 3), np.uint8)
    output = draw_presentation(
        image, [dict(class_name="face", bbox=dict(x1=140, y1=0, x2=160, y2=80))], 30
    )
    assert not image.any()
    assert output.any() and output.shape == image.shape
