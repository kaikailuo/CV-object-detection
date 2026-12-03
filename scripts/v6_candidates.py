"""Capture exactly the ROI array consumed by the frozen V4 second stage."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from cv_object_detection.detection.pedestrian_presets import build_preset_detector_and_postprocessor
from cv_object_detection.detection.third_party.hog_svm_pedestrian import HogSvmPedestrianDetector
from cv_object_detection.detection.third_party.pedestrian_features import (
    extract_combined_pedestrian_feature,
)


class V6CandidateCapture:
    def __init__(self, models_dir: Path):
        original, _ = build_preset_detector_and_postprocessor("two_stage_best", models_dir)
        # Only disable final fusion rejection for training capture. All stage-one
        # preprocessing/search/calibration/NMS and ROI extraction stay identical.
        self.detector = HogSvmPedestrianDetector(
            replace(original.config, stage2_alpha=0.0, stage2_min_score=None)
        )
        self.detector.load()
        self.rois = []
        verifier = self.detector._stage2_verifier
        original_score = verifier.score_features

        def capture(rois):
            self.rois = [roi.copy() for roi in rois]
            self.features = np.asarray(
                [extract_combined_pedestrian_feature(r) for r in rois], dtype=np.float32
            ).reshape(-1, 6676)
            return original_score(self.features)

        verifier.score_batch = capture

    def extract(self, image):
        self.rois = []
        candidates = self.detector.detect(image)
        if len(candidates) != len(self.rois):
            raise ValueError("V4 ROI/candidate pairing changed")
        features = self.features if self.rois else np.empty((0, 6676), dtype=np.float32)
        return candidates, features

    def close(self):
        self.detector.release()
