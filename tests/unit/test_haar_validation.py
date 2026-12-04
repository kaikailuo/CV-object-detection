"""Held-out calibration, stage acceptance, and real surviving-window mining."""

from dataclasses import replace

import pytest

from cv_object_detection.detection.custom.haar.features import generate_features
from cv_object_detection.detection.custom.haar.image import GrayImage
from cv_object_detection.detection.custom.haar.model import Stage
from cv_object_detection.detection.custom.haar.training import (
    TrainConfig,
    mine_negatives,
    train_cascade,
    train_stage,
)


def patch(a, b, n):
    return GrayImage(
        8,
        8,
        bytes(
            120 + (a if x < 4 else -a) + (b if y < 4 else -b) + (x + y + n) % 3 + n // 3
            for y in range(8)
            for x in range(8)
        ),
    )


def samples():
    return (
        [patch(25, 25, n) for n in range(3)],
        [patch(25, -25, n) for n in range(3)] + [patch(-25, 25, n) for n in range(3)],
    )


def configuration():
    return TrainConfig(
        window_size=8, feature_step=4, max_features=4, max_stages=3, max_weak_per_stage=1
    )


def test_validation_changes_threshold_but_not_fitted_weak_classifier():
    positives, negatives = samples()
    config = configuration()
    features = generate_features(8, step=4, limit=4)
    fitted, _ = train_stage(positives, negatives, features, config)
    calibrated, report = train_stage(
        positives, negatives, features, config, validation=([negatives[0]], [positives[0]])
    )
    assert calibrated.weak_classifiers == fitted.weak_classifiers
    assert calibrated.threshold < fitted.threshold
    assert report["rounds"][-1]["validation_hit_rate"] == 1
    assert report["rounds"][-1]["validation_false_positive_rate"] == 1
    assert not report["target_met"]


def test_actual_validation_cascade_metrics_and_target_stop():
    positives, negatives = samples()
    validation = (
        [patch(25, 25, n) for n in range(3, 6)],
        [patch(25, -25, n) for n in range(3, 6)] + [patch(-25, 25, n) for n in range(3, 6)],
    )
    model, report = train_cascade(
        positives,
        negatives,
        configuration(),
        validation_positives=validation[0],
        validation_negatives=validation[1],
    )
    assert len(model.stages) == 2
    assert report["stop_reason"] == "validation_false_positive_target_reached"
    assert report["stages"][-1]["cumulative_detection_rate"] == 1
    assert report["stages"][-1]["cumulative_false_positive_rate"] == 0
    assert 0 < report["stages"][0]["validation_negative_false_positive_rate"] <= 0.5
    assert report["mining"][1]["uses_trained_cascade"]
    assert 0 < report["mining"][1]["effective_samples"] < len(negatives)
    assert all(s["training_seconds"] >= 0 and s["accepted"] for s in report["stages"])


def test_validation_leakage_missing_class_and_no_gain_rejected():
    positives, negatives = samples()
    for p, n, message in [
        (positives, negatives, "overlaps"),
        ([], negatives, "nonempty"),
        ([patch(1, 2, 4)] * 2, negatives, "Duplicate validation"),
    ]:
        with pytest.raises(ValueError, match=message):
            train_cascade(
                positives,
                negatives,
                configuration(),
                validation_positives=p,
                validation_negatives=n,
            )
    with pytest.raises(ValueError, match="insufficient_validation_rejection"):
        train_cascade(
            positives,
            negatives,
            configuration(),
            validation_positives=[patch(-25, -25, 6)],
            validation_negatives=[patch(25, 25, 6)],
        )


def test_mining_diversity_statistics_and_actual_cascade_passes():
    positives, negatives = samples()
    model, _ = train_cascade(positives, negatives, replace(configuration(), max_stages=1))
    stats = {}
    mined = mine_negatives(negatives + negatives, model, configuration(), statistics=stats)
    assert len(mined) == len({p.pixels for p in mined}) == stats["effective_samples"]
    assert stats["cascade_passes"] > stats["effective_samples"]
    assert stats["pixel_duplicates"] > 0
    large = GrayImage(24, 24, bytes((x * 17 + y * 13) % 256 for y in range(24) for x in range(24)))
    stats = {}
    mine_negatives(
        [large],
        None,
        replace(configuration(), mining_stride=1, mining_per_image=1000),
        statistics=stats,
    )
    assert stats["overlap_rejections"] > 0


@pytest.mark.parametrize(
    "reject_all,reason",
    [(False, "insufficient_validation_rejection"), (True, "validation_recall_floor")],
)
def test_unhelpful_candidate_never_replaces_last_accepted_model(monkeypatch, reject_all, reason):
    import cv_object_detection.detection.custom.haar.training as training

    positives, negatives = samples()
    options = dict(
        validation_positives=[patch(25, 25, n) for n in range(3, 6)],
        validation_negatives=[patch(25, -25, n) for n in range(3, 6)]
        + [patch(-25, 25, n) for n in range(3, 6)],
    )
    baseline, _ = train_cascade(
        positives, negatives, replace(configuration(), max_stages=1), **options
    )
    original = training.train_stage
    calls = 0

    def candidate(*args, **kwargs):
        nonlocal calls
        stage, report = original(*args, **kwargs)
        calls += 1
        if calls == 2:
            bound = sum(weak.alpha for weak in stage.weak_classifiers) + 1
            stage = Stage(stage.weak_classifiers, bound if reject_all else -bound)
        return stage, report

    monkeypatch.setattr(training, "train_stage", candidate)
    model, report = train_cascade(positives, negatives, configuration(), **options)
    assert model == baseline
    assert report["stop_reason"] == reason
    assert len(report["attempts"]) == 2
    assert not report["attempts"][-1]["accepted"]


def test_parallel_validation_calibration_matches_sequential():
    positives, negatives = samples()
    config = replace(configuration(), max_stages=1)
    options = dict(
        validation_positives=[patch(25, 25, 3)],
        validation_negatives=[patch(25, -25, 3), patch(-25, 25, 3)],
    )
    sequential, _ = train_cascade(positives, negatives, config, **options)
    parallel, _ = train_cascade(positives, negatives, replace(config, workers=2), **options)
    assert sequential == parallel


@pytest.mark.parametrize(
    "options",
    [
        {"minimum_stage_rejection": -1},
        {"minimum_cumulative_hit_rate": 2},
        {"mining_max_iou": float("nan")},
        {"mining_per_image": 0},
    ],
)
def test_invalid_validation_and_mining_configuration(options):
    with pytest.raises(ValueError):
        TrainConfig(**options)
