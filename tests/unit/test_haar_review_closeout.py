"""Regression checks for provenance roles and direct stage input contracts."""

import hashlib
import json

import pytest

from cv_object_detection.detection.custom.haar.cli import evaluate_manifest
from cv_object_detection.detection.custom.haar.detector import ScanConfig
from cv_object_detection.detection.custom.haar.features import generate_features
from cv_object_detection.detection.custom.haar.image import GrayImage, write_pgm
from cv_object_detection.detection.custom.haar.model import (
    CascadeModel,
    Stage,
    WeakClassifier,
    save_model,
)
from cv_object_detection.detection.custom.haar.training import TrainConfig, train_stage


@pytest.mark.parametrize(
    "roles,allowed",
    [
        (["development_evaluation"], True),
        (["fit_positive"], False),
        (["fit_negative"], False),
        (["validation_positive"], False),
        (["validation_negative"], False),
        (["full_image_calibration"], False),
        (["background_validation"], False),
        (["mining_background"], False),
        (["positive"], False),
        (["negative"], False),
        ([None], False),
        (["unknown"], False),
        (["development_evaluation", "full_image_calibration"], False),
        (["development_evaluation", "fit_positive"], False),
    ],
)
def test_evaluation_source_roles(tmp_path, roles, allowed):
    image = tmp_path / "image.pgm"
    write_pgm(image, GrayImage(8, 8, bytes(64)))
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    sources = [
        dict(sha256=digest, **({"role": role} if role is not None else {})) for role in roles
    ]
    model = CascadeModel(
        8, generate_features(8, step=4, limit=4), (Stage((WeakClassifier(0, 0, 1, 1),), 0),)
    )
    path = tmp_path / "model.json"
    save_model(path, model, {"sources": sources})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"images": [{"image": image.name, "boxes": []}]}))
    output = tmp_path / "evaluation"
    if allowed:
        assert evaluate_manifest(path, manifest, output, ScanConfig())["image_count"] == 1
    else:
        with pytest.raises(ValueError, match="also a training source"):
            evaluate_manifest(path, manifest, output, ScanConfig())
        assert not output.exists()


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("group_index", range(4))
def test_stage_rejects_inconsistent_sizes_before_computation(monkeypatch, workers, group_index):
    import cv_object_detection.detection.custom.haar.training as training

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid dimensions reached numerical computation or process startup")

    monkeypatch.setattr(training, "_feature_matrix", unexpected)
    monkeypatch.setattr(training, "ParallelStumpSearch", unexpected)
    groups = [[GrayImage(8, 8, bytes([i]) * 64)] for i in range(4)]
    groups[group_index].append(GrayImage(9, 8, bytes(72)))
    config = TrainConfig(window_size=8, feature_step=4, workers=workers)
    with pytest.raises(ValueError, match="configured square window size 8x8"):
        train_stage(
            groups[0],
            groups[1],
            generate_features(8, step=4),
            config,
            validation=(groups[2], groups[3]),
        )


def test_consistent_but_wrong_size_is_rejected():
    config = TrainConfig(window_size=8, feature_step=4)
    image = GrayImage(9, 9, bytes(81))
    with pytest.raises(ValueError, match="configured square window size"):
        train_stage([image], [image], generate_features(8, step=4), config)
