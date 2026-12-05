"""Source exports retain usable preparation and the exact candidate feature pool."""

import importlib.util
import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from cv_object_detection.detection.custom.haar.features import generate_features
from cv_object_detection.detection.custom.haar.image import GrayImage, write_pgm
from cv_object_detection.detection.custom.haar.model import load_model
from cv_object_detection.detection.custom.haar.training import TrainConfig

ROOT = Path(__file__).resolve().parents[2]


def test_export_prepares_synthetic_sources_without_git(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "submission_prototype", ROOT / "scripts/run_haar_prototype.py"
    )
    prototype = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prototype)
    prototype.ROOT = tmp_path
    rng = np.random.default_rng(11)
    for category in ("face", "non-face"):
        folder = tmp_path / "data/raw/cbcl_face_1/train" / category
        folder.mkdir(parents=True)
        for index in range(10):
            write_pgm(folder / f"{index}.pgm", GrayImage(24, 24, rng.bytes(24 * 24)))
    mit = tmp_path / "data/processed/mit_cmu"
    mit.mkdir(parents=True)
    records = []
    for index in range(31):
        path = mit / f"image_{index}.png"
        assert cv2.imwrite(str(path), rng.integers(0, 256, (48, 48, 3), dtype=np.uint8))
        digest = sha256(path.read_bytes()).hexdigest()
        records.append(
            {
                "image": path.name,
                "original_sha256": digest,
                "image_sha256": digest,
                "image_id": str(index),
                "faces": [{"bbox": [8, 8, 32, 32]}],
            }
        )
    (mit / "manifest.json").write_text(
        json.dumps({"images": records, "annotation_status": "synthetic_test_only"}),
        encoding="utf-8",
    )
    negatives = tmp_path / "data/raw/INRIAPerson/Train/neg"
    negatives.mkdir(parents=True)
    for index in range(36):
        assert cv2.imwrite(
            str(negatives / f"background_{index:03}.png"),
            rng.integers(0, 256, (48, 48, 3), dtype=np.uint8),
        )
    output = tmp_path / "prepared"
    prototype.prepare(output)
    state = json.loads((output / "INITIAL_STATE.json").read_text())
    assert state["head"] is None and state["git_status"] is None
    plan = json.loads((output / "PLAN.json").read_text())
    config = TrainConfig(**plan["config"])
    assert (
        len(
            generate_features(
                config.window_size,
                step=config.feature_step,
                limit=config.max_features,
                seed=config.seed,
            )
        )
        == 2056
    )
    assert plan["full_image_validation_count"] == 30
    assert plan["full_image_development_evaluation_count"] == 1
    assert plan["data_counts"]["mining_background"] == 24
    split = json.loads((output / "SPLIT.json").read_text())
    for role, windows in split["groups"].items():
        assert windows, role
        assert all((output / row["image"]).is_file() for row in windows)


def test_delivery_candidate_matches_plan_and_generated_pool():
    folder = ROOT / "data/processed/python_haar/candidate"
    model = load_model(folder / "model.json")
    plan = json.loads((folder / "PLAN.json").read_text())
    config = TrainConfig(**plan["config"])
    assert model.features == generate_features(
        config.window_size, step=config.feature_step, limit=config.max_features, seed=config.seed
    )
    assert len(model.features) == 2056
    assert len(model.stages) == 6
    assert sum(len(s.weak_classifiers) for s in model.stages) == 384
