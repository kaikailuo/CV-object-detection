"""Configured baseline and enhanced assembly; learned parameters only come from NPZ."""

import json
from pathlib import Path

import numpy as np

from src.configuration import load_config, project_path, validate_pedestrian
from src.detection.pedestrian.detector import HogSvmPedestrianConfig, HogSvmPedestrianDetector
from src.postprocessing.nms import ClassAwareNMSPostprocessor
from src.postprocessing.results import ValidateResults

PEDESTRIAN_PRESETS = ("baseline", "enhanced")


def make_detector_config(settings: dict, parameters: dict, **overrides):
    options = dict(parameters)
    options["minimum_retained_ratio"] = settings["training"]["stage2"]["minimum_retained_ratio"]
    options.update(overrides)
    for key in ("win_stride", "padding"):
        if key in options:
            options[key] = tuple(options[key])
    return HogSvmPedestrianConfig(
        **options, hog_config=settings["hog"], feature_config=settings["features"]
    )


def load_margins(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing calibration: {path}. "
            "Generate it with python -m src.detection.pedestrian.cli train"
        )
    with np.load(path, allow_pickle=False) as data:
        margins = tuple(
            float(np.asarray(data[k]).item())
            for k in ("shrink_left", "shrink_right", "shrink_top", "shrink_bottom")
        )
    if not all(np.isfinite(v) and 0 <= v < 0.5 for v in margins):
        raise ValueError(f"Invalid learned calibration margins: {path}")
    return margins


def build_preset_detector_and_postprocessor(
    preset: str,
    models_dir: Path | None = None,
    *,
    config_path: Path | None = None,
    settings: dict | None = None,
):
    settings = settings if settings is not None else load_config("pedestrian", config_path)
    validate_pedestrian(settings)
    if preset not in PEDESTRIAN_PRESETS:
        raise ValueError(f"Unknown pedestrian preset: {preset}")
    if preset == "baseline":
        config = make_detector_config(
            settings, settings["inference"]["baseline"], detector_id="pedestrian_baseline"
        )
        return HogSvmPedestrianDetector(config), ValidateResults()
    artifacts = settings["artifacts"]
    models_dir = models_dir or project_path(artifacts["directory"], config_path)
    paths = {key: models_dir / artifacts[key] for key in ("calibration", "stage1", "stage2")}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "enhanced resources missing: "
            + ", ".join(missing)
            + ". Run python -m src.detection.pedestrian.cli train (after preparing INRIA). "
            "For an explicit pretrained demonstration use --pedestrian-preset baseline; "
            "no automatic fallback."
        )
    left, right, top, bottom = load_margins(paths["calibration"])
    with np.load(paths["stage2"], allow_pickle=False) as data:
        alpha = float(np.asarray(data["recommended_alpha"]).item())
        if (
            "feature_schema" in data
            and json.loads(str(data["feature_schema"].item())) != settings["features"]
        ):
            raise ValueError("Stage2 feature configuration differs from trained model")
    with np.load(paths["stage1"], allow_pickle=False) as data:
        if "hog_schema" in data and json.loads(str(data["hog_schema"].item())) != settings["hog"]:
            raise ValueError("Stage1 HOG configuration differs from trained model")
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Invalid learned fusion alpha")
    config = make_detector_config(
        settings,
        settings["inference"]["enhanced"],
        detector_id="pedestrian_enhanced",
        model_source="custom_linear_svm",
        weights_path=paths["stage1"],
        stage2_verifier_path=paths["stage2"],
        stage2_alpha=alpha,
        shrink_left=left,
        shrink_right=right,
        shrink_top=top,
        shrink_bottom=bottom,
    )
    policy = ClassAwareNMSPostprocessor(**settings["postprocessing"])
    return HogSvmPedestrianDetector(config), policy
