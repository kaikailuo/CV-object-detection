"""Hand-calculable checks for the independent face-validation evaluator."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    "face_validation_analysis", SCRIPTS / "validation_face_analysis.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def prediction(box, score=1.0):
    return {"bbox": dict(zip(("x1", "y1", "x2", "y2"), box, strict=True)), "score": score}


def test_exact_match_and_duplicate():
    entry = {"objects": [{"bbox": [0, 0, 10, 10], "ignore": False}]}
    result = MODULE.match(entry, [prediction([0, 0, 10, 10], 0), prediction([0, 0, 10, 10], 2)])
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 0)
    assert result["ious"] == [1.0]
    assert result["flags"] == ["tp", "fp_duplicate"]


def test_ignore_and_false_positive():
    entry = {"objects": [{"bbox": [0, 0, 10, 10], "ignore": True}]}
    result = MODULE.match(entry, [prediction([0, 0, 10, 10]), prediction([20, 20, 30, 30])])
    assert (result["tp"], result["fp"], result["fn"]) == (0, 1, 0)
    assert result["flags"] == ["ignored", "fp"]


def test_half_open_touching_boxes_do_not_overlap():
    entry = {"objects": [{"bbox": [0, 0, 10, 10], "ignore": False}]}
    result = MODULE.match(entry, [prediction([10, 0, 20, 10])])
    assert (result["tp"], result["fp"], result["fn"]) == (0, 1, 1)


def test_union_duration_uses_frame_count():
    groups = MODULE.intervals([False, True, True, False, True], 2)
    assert [g["seconds"] for g in groups] == [1.0, 0.5]
    assert groups[-1]["end_frame_exclusive"] == 5
    assert sum(g["seconds"] for g in groups) == pytest.approx(1.5)
