"""The optional application bridge is separate from the stdlib-only core."""

import pytest

from cv_object_detection.detection.custom.haar.detector import ScanConfig
from cv_object_detection.detection.custom.haar.features import HaarFeature, Rectangle
from cv_object_detection.detection.custom.haar.model import (
    CascadeModel,
    Stage,
    WeakClassifier,
    save_model,
)
from cv_object_detection.detection.custom.python_haar import PythonHaarFaceDetector
from cv_object_detection.system import build_detection_system


@pytest.fixture
def python_model(tmp_path):
    feature = HaarFeature((Rectangle(0, 0, 2, 4, 1), Rectangle(2, 0, 2, 4, -1)))
    model = CascadeModel(4, (feature,), (Stage((WeakClassifier(0, 0.1, -1, 1),), 0.5),))
    path = tmp_path / "trained.json"
    save_model(path, model)
    return path


def test_adapter_load_release_scores_input_ownership_and_manager(python_model, image):
    detector = PythonHaarFaceDetector(python_model, ScanConfig(stride=8))
    with pytest.raises(RuntimeError):
        detector.detect(image)
    detector.load()
    with pytest.raises(RuntimeError):
        detector.load()
    assert detector.detect(image) == []
    assert not image.any()
    detector.release()
    detector.release()
    image[:4, :2] = 200
    image[:4, 2:4] = 20
    manager, _, metadata = build_detection_system(
        "face",
        face_backend="python",
        face_model=python_model,
        python_face_config=ScanConfig(stride=8),
    )
    manager.load()
    try:
        detections, timings = manager.detect(image, image)
        assert detections
        assert all(d.detector_id == "python_haar_face" for d in detections)
        assert all(d.score_type == "python_haar_last_stage_margin" for d in detections)
        assert "detector:python_haar_face" in timings
        assert metadata[0]["model_origin"] == "project_trained_json_not_opencv_xml"
        assert not metadata[0]["score_is_probability"]
    finally:
        manager.release()
    assert list(image[0, 0]) == [200, 200, 200]


def test_python_model_must_be_explicit_and_opencv_remains_default():
    with pytest.raises(ValueError, match="requires"):
        build_detection_system("face", face_backend="python")
    _, _, models = build_detection_system("face")
    assert models[0]["detector_id"] == "opencv_haar_face"
