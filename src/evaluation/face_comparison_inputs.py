"""External experiment assets and shared deterministic input preparation."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from src.configuration import face_training_config, load_config, project_path
from src.detection.haar.detector import ScanConfig
from src.detection.haar.model import load_model

SPLIT_SHA256 = "4217ae5da6d2cc74dde0b860d6aeccb4c78e4460f27fa336acf0a54c0d195bbc"
SCAN = ScanConfig(
    scale_factor=1.25, stride=4, min_support=1, group_epsilon=0.2, max_candidates=20000
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, document) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def resolve_c_model(settings: dict, override: Path | None = None, config_path=None) -> Path:
    asset = settings["face_comparison"]["c_model"]
    if asset["training_preset"] != "standard":
        raise ValueError("Face comparison C requires the Standard training preset")
    return override if override is not None else project_path(asset["path"], config_path)


def c_model_identity(model_path: Path, settings: dict) -> dict:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Standard C model not found: {model_path}. "
            "Prepare data with python -m src.datasets.cli prepare-haar --preset standard "
            "--output data/processed/haar_standard; then train with "
            "python -m src.detection.haar.cli train --prepared data/processed/haar_standard "
            "--output data/models/haar_standard. No Lightweight fallback is used."
        )
    asset = settings["face_comparison"]["c_model"]
    if asset["training_preset"] != "standard":
        raise ValueError("Face comparison C requires the Standard training preset")
    digest = sha(model_path)
    expected_hash = asset["sha256"]
    if expected_hash is not None and (
        not isinstance(expected_hash, str)
        or len(expected_hash) != 64
        or any(c not in "0123456789abcdef" for c in expected_hash)
    ):
        raise ValueError("C model sha256 must be null or a lowercase SHA256 hex digest")
    if expected_hash is not None and digest != expected_hash:
        raise ValueError("Standard C model SHA256 does not match configuration")
    model = load_model(model_path)
    training = json.loads(model_path.read_text(encoding="utf-8"))["training"]
    expected = json.loads(json.dumps(asdict(face_training_config(settings, "standard"))))
    actual = dict(training.get("config", {}))
    # Worker count changes resource allocation, not the model training budget.
    expected.pop("workers")
    actual.pop("workers", None)
    if actual != expected:
        raise ValueError(
            "C model training parameters do not match Standard; train a new Standard model"
        )
    return {
        "path": str(model_path),
        "sha256": digest,
        "expected_sha256": expected_hash,
        "training_preset": "standard",
        "training_config": training["config"],
        "window_size": model.window_size,
        "feature_count": len(model.features),
        "stage_count": len(model.stages),
        "weak_per_stage": [len(stage.weak_classifiers) for stage in model.stages],
        "stop_reason": training.get("stop_reason"),
    }


def load_assets(split_path: Path, model_path: Path, xml: Path | None = None, *, face_settings=None):
    import cv2

    from src.detection.haar.xml_cascade import load_default_xml

    if cv2.__version__ != "4.12.0":
        raise ValueError("This experiment is restricted to OpenCV 4.12.0")
    c_model_identity(model_path, face_settings or load_config("face"))
    if sha(split_path) != SPLIT_SHA256:
        raise ValueError("Evaluation split does not match the fixed protocol")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    rows = split["development_images"]
    if (
        len(rows) != 100
        or sum(len(r["boxes"]) for r in rows) != 408
        or len({r["sha256"] for r in rows}) != 100
    ):
        raise ValueError("Expected 100 distinct development images / 408 boxes")
    banned = {r["sha256"] for r in split["sources"] if r.get("role") != "development_evaluation"}
    if any(r["sha256"] in banned for r in rows):
        raise ValueError("Evaluation overlaps a fitting/calibration/background source")
    xml = xml or Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    return rows, xml, load_default_xml(xml)


def read_input(row: dict, data_root: Path):
    from src.datasets.haar_preparation import bounded, gray_file

    path = data_root / row["path"]
    if sha(path) != row["sha256"]:
        raise ValueError(f"Input hash changed: {path}")
    original = gray_file(path)
    return original, bounded(original, 320)
