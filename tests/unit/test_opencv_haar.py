from pathlib import Path

import cv2
import numpy as np
import pytest

from cv_object_detection.detection.third_party.opencv_haar import HaarConfig, OpenCVHaarFaceDetector


@pytest.mark.parametrize(
    "options",
    [
        {"scale_factor": 1},
        {"scale_factor": float("nan")},
        {"min_neighbors": -1},
        {"min_size": (0, 24)},
        {"min_size": (2.5, 24)},
    ],
)
def test_invalid_config(options):
    with pytest.raises(ValueError):
        HaarConfig(**options)


def test_real_model_lifecycle_blank_image_and_metadata(image):
    detector = OpenCVHaarFaceDetector()
    with pytest.raises(RuntimeError):
        detector.detect(image)
    try:
        detector.load()
        assert detector.detect(image) == []
        metadata = detector.metadata()
        assert len(metadata["model_sha256"]) == 64
        assert metadata["score_is_probability"] is False
        with pytest.raises(RuntimeError):
            detector.load()
    finally:
        detector.release()
        detector.release()


def test_missing_and_invalid_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        OpenCVHaarFaceDetector(model_path=tmp_path / "missing.xml").load()
    path = tmp_path / "empty.xml"
    path.write_text('<?xml version="1.0"?><opencv_storage></opencv_storage>')
    with pytest.raises(ValueError):
        OpenCVHaarFaceDetector(model_path=path).load()


def test_clip_mapping_score_and_input_ownership(monkeypatch, image):
    seen = []

    class FakeCascade:
        def read(self, node):
            return True

        def empty(self):
            return False

        def getFeatureType(self):
            return 0

        def detectMultiScale3(self, gray, **options):
            seen.append((gray.copy(), options))
            return np.array([[-2, 3, 10, 12], [60, 45, 12, 10], [80, 0, 1, 2]]), [], [-1, 2, 3]

    monkeypatch.setattr("cv2.CascadeClassifier", lambda: FakeCascade())
    detector = OpenCVHaarFaceDetector(HaarConfig(equalize_hist=True))
    detector.load()
    try:
        results = detector.detect(image)
    finally:
        detector.release()
    assert [list(vars(d.bbox).values()) for d in results] == [[60, 45, 64, 48]]
    assert results[0].score == 2 and results[0].score_type == "opencv_level_weight"
    assert not image.any() and seen[0][0].shape == image.shape[:2]
    assert seen[0][1]["outputRejectLevels"] is True


@pytest.mark.parametrize("model", ["default", "alt"])
@pytest.mark.parametrize("scores", [[], [0.999, 1.0, 1.001, -2.0, 8.0], [0.1, 0.5]])
def test_inclusive_score_gate_only_for_default(model, scores, image):
    detector = OpenCVHaarFaceDetector(
        model_path=Path(cv2.data.haarcascades) / f"haarcascade_frontalface_{model}.xml"
    )
    detector.load()

    class Candidates:
        def detectMultiScale3(self, gray, **options):
            return np.array([[2, 2, 10, 10]] * len(scores)), [], scores

    detector._classifier = Candidates()
    try:
        actual = detector.detect(image)
        expected = [s for s in scores if s >= 1] if model == "default" else scores
        assert [d.score for d in actual] == expected
        assert detector.metadata()["score_threshold"] == (1 if model == "default" else None)
    finally:
        detector.release()


def test_renamed_models_follow_weights_not_filename(tmp_path, image):
    for original, renamed, expected in [
        ("default", "renamed.xml", 1),
        ("alt", "haarcascade_frontalface_default.xml", None),
    ]:
        path = tmp_path / renamed
        path.write_bytes(
            (Path(cv2.data.haarcascades) / f"haarcascade_frontalface_{original}.xml").read_bytes()
        )
        detector = OpenCVHaarFaceDetector(model_path=path)
        detector.load()
        try:
            assert detector.metadata()["score_threshold"] == expected
        finally:
            detector.release()
