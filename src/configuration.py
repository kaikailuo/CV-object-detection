"""Small JSON configuration boundary shared by training and inference."""

import json
from math import isfinite
from pathlib import Path


def load_config(name: str, path: Path | None = None) -> dict:
    config_path = Path(path) if path is not None else Path("configs") / f"{name}.json"

    def reject_constant(value):
        raise ValueError(f"Non-finite JSON number: {value}")

    document = json.loads(config_path.read_text(encoding="utf-8"), parse_constant=reject_constant)

    def check_finite(value):
        if isinstance(value, dict):
            for item in value.values():
                check_finite(item)
        elif isinstance(value, list):
            for item in value:
                check_finite(item)
        elif isinstance(value, float) and not isfinite(value):
            raise ValueError(f"Non-finite numeric parameter in {config_path}")

    check_finite(document)
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise ValueError(f"Unsupported {name} configuration: {config_path}")
    required = {
        "face": {"opencv", "scan", "training_presets", "default_training_preset"},
        "pedestrian": {"hog", "features", "inference", "calibration", "training", "artifacts"},
        "dataset": {"datasets", "haar_preparation"},
    }[name]
    if not required <= document.keys():
        raise ValueError(f"{config_path}: missing sections {required - document.keys()}")
    return document


def project_path(value: str, config_path: Path | None = None) -> Path:
    """JSON paths are relative to the project containing configs/, never a user home."""
    path = Path(value)
    if path.is_absolute():
        raise ValueError(f"Configuration paths must be relative: {value}")
    root = Path(config_path).resolve().parent.parent if config_path else Path.cwd()
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Configuration path escapes project: {value}")
    return resolved


def face_training_config(document: dict, preset: str | None = None):
    from src.detection.haar.training import TrainConfig

    preset = preset or document["default_training_preset"]
    if preset not in document["training_presets"]:
        raise ValueError(f"Unknown face training preset: {preset}")
    return TrainConfig(**document["training_presets"][preset]["parameters"])


def validate_pedestrian(document: dict) -> None:
    import cv2

    from src.detection.pedestrian.features import FeatureExtractor, create_hog

    try:
        hog = create_hog(document["hog"])
        if hog.getDescriptorSize() != 3780:
            raise ValueError("enhanced first-stage model contract requires 3780 HOG dimensions")
        extractor = FeatureExtractor(document["features"])
        features = document["features"]
        dimension = (
            extractor.fine.getDescriptorSize()
            + extractor.coarse.getDescriptorSize()
            + (128 // features["lbp_cell_size"]) * (64 // features["lbp_cell_size"]) * 59
            + features["lab_grid_rows"] * features["lab_grid_cols"] * 6
            + 60
        )
        if dimension != features["expected_dimension"]:
            raise ValueError(
                "Configured stage2 expected_dimension does not match its feature layout"
            )
    except cv2.error as error:
        raise ValueError(f"Invalid HOG configuration: {error}") from error
    if document["features"]["standardization_floor"] <= 0:
        raise ValueError("standardization_floor must be positive")
    calibration = document["calibration"]
    if not 0 < calibration["match_iou"] <= 1 or calibration["minimum_matches"] < 1:
        raise ValueError("Calibration needs IoU in (0,1] and positive minimum_matches")
    if not 0 <= calibration["ratio_min"] <= calibration["ratio_max"] < 0.5:
        raise ValueError("Calibration margin range must be within [0,0.5)")
    if document["hog"]["win_size"] != [64, 128]:
        raise ValueError("enhanced training requires the existing 64x128 window contract")
    stage1 = document["training"]["stage1"]
    stage2 = document["training"]["stage2"]
    if not 0 < stage1["train_fraction"] < 1:
        raise ValueError("stage1.train_fraction must lie in (0,1)")
    if len(stage1["fit_max_iter"]) != stage1["hnm"]["rounds"] + 1:
        raise ValueError("One fit_max_iter budget is required per initial/HNM fit")
    if not stage1["c_candidates"] or not stage2["c_candidates"]:
        raise ValueError("SVM C candidate lists cannot be empty")
    if any(c <= 0 for c in stage1["c_candidates"] + stage2["c_candidates"]):
        raise ValueError("SVM C must be positive")
    if not stage2["alpha_candidates"] or any(not 0 <= a <= 1 for a in stage2["alpha_candidates"]):
        raise ValueError("Fusion alpha must lie in [0,1]")
    if stage2["validation_every_n_images"] < 2:
        raise ValueError("Train proposal validation period must be >=2")
