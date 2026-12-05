"""Reproducible synthetic flow check, never a human-face benchmark."""

import random
from pathlib import Path

from .cli import _fresh, _json, detect_file, evaluate_manifest, train_directory
from .detector import ScanConfig
from .image import GrayImage, write_pgm
from .training import TrainConfig


def _patch(seed, positive):
    rng = random.Random(seed)
    pixels = bytearray()
    for y in range(24):
        for x in range(24):
            # Target is a dark horizontal eye band on a bright central region.
            value = 150 if positive else 65
            if positive and 5 <= y < 10 and 3 <= x < 21:
                value = 35
            if not positive and 12 <= y < 18 and 3 <= x < 21:
                value = 170
            pixels.append(max(0, min(255, value + rng.randrange(-18, 19))))
    return GrayImage(24, 24, bytes(pixels))


def run_demo(output: Path):
    _fresh(output)
    positive_dir, negative_dir = output / "positives", output / "negatives"
    positive_dir.mkdir()
    negative_dir.mkdir()
    for index in range(12):
        write_pgm(positive_dir / f"positive_{index:02}.pgm", _patch(index, True))
        write_pgm(negative_dir / f"negative_{index:02}.pgm", _patch(100 + index, False))
    model_path = train_directory(positive_dir, negative_dir, output / "training", TrainConfig())
    records = []
    for index, positive in enumerate((True, True, False)):
        rng = random.Random(1000 + index)
        pixels = bytearray(rng.randrange(40, 70) for _ in range(64 * 48))
        boxes = []
        if positive:
            patch = _patch(1000 + index, True)
            x, y = 8 + index * 16, 8
            for row in range(24):
                start = (y + row) * 64 + x
                pixels[start : start + 24] = patch.pixels[row * 24 : (row + 1) * 24]
            boxes.append([x, y, x + 24, y + 24])
        name = f"scene_{index}.pgm"
        write_pgm(output / name, GrayImage(64, 48, bytes(pixels)))
        records.append({"image": name, "boxes": boxes})
    manifest = output / "evaluation_manifest.json"
    _json(manifest, {"purpose": "synthetic_flow_check_not_face_accuracy", "images": records})
    scan = ScanConfig(stride=4)
    detect_file(model_path, output / "scene_0.pgm", output / "detection", scan)
    report = evaluate_manifest(model_path, manifest, output / "evaluation", scan)
    _json(
        output / "FLOW_CHECK.json",
        {
            "purpose": "synthetic_flow_check_not_face_accuracy",
            "completed": [
                "generate_pgm",
                "train",
                "save_model",
                "reload_model",
                "detect",
                "render_pgm",
                "evaluate",
            ],
            "metrics": {k: report[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")},
            "third_party_runtime_dependencies": [],
        },
    )
