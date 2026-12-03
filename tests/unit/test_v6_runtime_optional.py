"""Real-resource regression for the opt-in V6 training/inference bridge."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from cv_object_detection.detection.third_party.pedestrian_features import LinearSVMVerifier
from scripts.v6_candidates import V6CandidateCapture


def test_captured_features_match_verifier_on_real_roi():
    models = Path("data/processed/pedestrian_models")
    video = Path("data/processed/joint_real_acceptance/20261203_real_01/inputs/user_640.mp4")
    if not video.exists() or not (models / "inria_stage2_multifeature_svm.npz").exists():
        pytest.skip("Optional real V4 resources not available")
    cap = cv2.VideoCapture(str(video))
    try:
        ok, image = cap.read()
        assert ok
    finally:
        cap.release()
    capture = V6CandidateCapture(models)
    try:
        candidates, features = capture.extract(image)
        assert len(candidates) == len(capture.rois) > 0
        assert features.shape == (len(candidates), 6676)
        paths = [models / "inria_stage2_multifeature_svm.npz"]
        paths += list(Path("data/processed/v4_hnm/20261203_train_01/models").glob("*/stage2.npz"))
        for path in paths:
            verifier = LinearSVMVerifier(path)
            verifier.load()
            assert np.allclose(
                verifier.score_features(features), verifier.score_batch(capture.rois), atol=1e-6
            )
            verifier.release()
    finally:
        capture.close()
