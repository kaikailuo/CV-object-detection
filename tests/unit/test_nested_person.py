"""Safety boundaries for opt-in geometric suppression, including valid nested people."""

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from cv_object_detection.core.models import BoundingBox, Detection, FramePacket
from cv_object_detection.postprocessing.nested_person import (
    NestedPersonConfig,
    NestedPersonSuppression,
)
from cv_object_detection.postprocessing.results import ValidateResults
from cv_object_detection.system import build_detection_system, main


def detection(box, score=1.0, **changes):
    return replace(Detection("person", BoundingBox(*box), score, "svm", "v4"), **changes)


def apply(detections, scale=1):
    frame = FramePacket(0, 0, np.zeros((400 * scale, 400 * scale, 3), np.uint8), "test")
    return NestedPersonSuppression(ValidateResults()).process(detections, frame)


@pytest.mark.parametrize("scale", [1, 2])
def test_lower_duplicate_removed_without_moving_or_rescoring_survivors(scale):
    large = detection([v * scale for v in (100, 20, 200, 300)], score=2)
    lower = detection([v * scale for v in (125, 160, 175, 295)])
    assert apply([lower, large], scale) == [large]
    assert large.score == 2


@pytest.mark.parametrize(
    "small",
    [
        detection((125, 160, 175, 295), score=3),  # Stronger small observation.
        detection((125, 160, 175, 295), score=None),  # Prediction/unscored.
        detection((125, 160, 175, 295), class_name="face"),
        detection((125, 160, 175, 295), detector_id="another_detector"),
        detection((125, 160, 175, 295), score_type="another_score"),
        detection((125, 40, 175, 170)),  # Distant person contained higher in the image.
        detection((95, 160, 145, 295)),  # Different horizontal axis.
        detection((180, 160, 230, 295)),  # Partial overlap, not containment.
        detection((110, 40, 190, 295)),  # Similar-sized, overlapping people.
    ],
)
def test_preserve_ambiguous_or_incomparable_observations(small):
    large = detection((100, 20, 200, 300), score=2)
    assert apply([small, large]) == [small, large]


def test_unscored_anchor_cannot_suppress_and_invalid_boxes_raise():
    large = detection((100, 20, 200, 300), score=None)
    small = detection((125, 160, 175, 295))
    assert apply([large, small]) == [large, small]
    with pytest.raises(ValueError, match="exceeds"):
        apply([detection((100, 20, 401, 300))])


@pytest.mark.parametrize("value", [0, -1, 1.1, float("nan"), float("inf")])
def test_invalid_configuration_rejected(value):
    with pytest.raises(ValueError):
        NestedPersonConfig(min_containment=value)


@pytest.mark.parametrize("mode,preset", [("face", "two_stage_best"), ("both", "v1b")])
def test_explicit_policy_rejects_unvalidated_detector_routes(mode, preset):
    with pytest.raises(ValueError, match="requires"):
        build_detection_system(mode, pedestrian_preset=preset, pedestrian_nested_suppression=True)


def test_existing_defaults_and_serializable_opt_in_metadata():
    path = Path("data/processed/pedestrian_models")
    if not (path / "inria_stage2_multifeature_svm.npz").exists():
        pytest.skip("Optional V4 resources not prepared")
    _, _, original = build_detection_system("both", pedestrian_preset="two_stage_best")
    _, _, enabled = build_detection_system(
        "both", pedestrian_preset="two_stage_best", pedestrian_nested_suppression=True
    )
    assert original[0] == enabled[0]
    assert original[1]["config"] == enabled[1]["config"]
    assert original[1]["external_postprocessor"] == enabled[1]["external_postprocessor"]["base"]
    json.dumps(enabled)


def test_cli_opt_in_runs_and_records_policy(tmp_path):
    if not Path("data/processed/pedestrian_models/inria_stage2_multifeature_svm.npz").is_file():
        pytest.skip("Optional V4 resources not prepared")
    video = tmp_path / "input.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (128, 192))
    assert writer.isOpened()
    try:
        writer.write(np.zeros((192, 128, 3), np.uint8))
    finally:
        writer.release()
    output = tmp_path / "result"
    main(
        [
            "--video",
            str(video),
            "--mode",
            "both",
            "--pedestrian-preset",
            "two_stage_best",
            "--pedestrian-nested-suppression",
            "--opencv-threads",
            "1",
            "--output",
            str(output),
        ]
    )
    report = json.loads((output / "run.json").read_text())
    assert report["status"] == "complete" and report["frames_processed"] == 1
    assert report["models"][1]["external_postprocessor"]["type"] == "NestedPersonSuppression"
