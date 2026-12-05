"""Deterministic CBCL/MIT+CMU/INRIA preparation for validation-driven Haar training."""

import hashlib
import json
import platform
import re
from dataclasses import asdict
from pathlib import Path

from src.configuration import face_training_config, load_config, project_path
from src.detection.haar.detector import ScanConfig, pyramid_windows
from src.detection.haar.image import GrayImage, read_pgm, write_pgm


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def gray_file(path):
    import cv2
    import numpy as np

    color = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if color is None:
        raise ValueError(f"Cannot decode {path}")
    wide = color.astype(np.uint16)
    gray = ((29 * wide[:, :, 0] + 150 * wide[:, :, 1] + 77 * wide[:, :, 2] + 128) >> 8).astype(
        np.uint8
    )
    return GrayImage(gray.shape[1], gray.shape[0], gray.tobytes())


def bounded(image, size):
    ratio = min(1, size / max(image.width, image.height))
    return image.resize(max(1, int(image.width * ratio)), max(1, int(image.height * ratio)))


def prepare(output, dataset_config=None, face_config=None, preset=None):
    document = load_config("dataset", dataset_config)
    face_document = load_config("face", face_config)
    config = face_training_config(face_document, preset)
    settings = document["datasets"]
    preparation = document["haar_preparation"]
    project_root = Path(dataset_config).resolve().parent.parent if dataset_config else Path.cwd()
    if preparation["window_size"] != config.window_size:
        raise ValueError("Preparation and training window sizes differ")
    if preparation["split_seed"] != 0:
        raise ValueError("Existing deterministic SHA split protocol requires split_seed=0")
    output.mkdir(parents=True, exist_ok=False)
    (output / "windows").mkdir()
    groups = {
        name: []
        for name in (
            "fit_positive",
            "fit_negative",
            "validation_positive",
            "validation_negative",
            "mining_background",
        )
    }
    sources = []
    seen = set()

    def source(path, role):
        row = {
            "path": path.relative_to(project_root).as_posix(),
            "sha256": digest(path.read_bytes()),
            "role": role,
        }
        sources.append(row)
        return row

    def window(image, role, origin, **extra):
        key = digest(image.pixels)
        if key in seen:
            return False
        seen.add(key)
        name = f"windows/{role}_{len(groups[role]):05d}.pgm"
        write_pgm(output / name, image)
        groups[role].append({"image": name, "pixel_sha256": key, "origin": origin, **extra})
        return True

    cbcl = project_path(settings["cbcl"]["root"], dataset_config)
    for folder, label in (
        (settings["cbcl"]["train_positive"], "positive"),
        (settings["cbcl"]["train_negative"], "negative"),
    ):
        unique = {}
        paths = sorted(
            (cbcl / folder).glob("*.pgm"),
            key=lambda p: digest(p.relative_to(project_root).as_posix().encode()),
        )
        for path in paths:
            image = read_pgm(path).resize(config.window_size, config.window_size)
            unique.setdefault(digest(image.pixels), (path, image))
        rows = list(unique.values())
        for index, (path, image) in enumerate(rows):
            role = (
                f"validation_{label}"
                if index < int(len(rows) * settings["cbcl"]["validation_fraction"])
                else f"fit_{label}"
            )
            origin = source(path, role)
            window(image, role, origin["path"], source_sha256=origin["sha256"])

    manifest_path = project_path(settings["mit_cmu"]["prepared"], dataset_config) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = sorted(manifest["images"], key=lambda r: digest(r["original_sha256"].encode()))
    # Group exact original-file duplicates before allocation, never split crops from one image.
    validation_hashes = list(dict.fromkeys(r["original_sha256"] for r in records))[
        : settings["mit_cmu"]["calibration_image_count"]
    ]
    evaluation = []
    for record in records:
        path = manifest_path.parent / record["image"]
        if digest(path.read_bytes()) != record["image_sha256"]:
            raise ValueError("MIT+CMU source hash changed")
        calibration = record["original_sha256"] in validation_hashes
        origin = source(path, "full_image_calibration" if calibration else "development_evaluation")
        if calibration:
            image = gray_file(path)
            for face in record["faces"]:
                x1, y1, x2, y2 = face["bbox"]
                left, top = max(0, int(x1)), max(0, int(y1))
                right, bottom = (
                    min(image.width, int(x2 + 0.999)),
                    min(image.height, int(y2 + 0.999)),
                )
                crop = image.crop(left, top, right - left, bottom - top).resize(
                    config.window_size, config.window_size
                )
                window(
                    crop,
                    "validation_positive",
                    origin["path"],
                    bbox=face["bbox"],
                    annotation_status=manifest["annotation_status"],
                )
        else:
            evaluation.append(
                {
                    **origin,
                    "image_id": record["image_id"],
                    "boxes": [face["bbox"] for face in record["faces"]],
                }
            )

    # INRIA negative filename variants (a/b etc.) stay in one group.
    negatives = (
        project_path(settings["inria"]["root"], dataset_config)
        / settings["inria"]["train_negative"]
    )
    families = {}
    for path in sorted(negatives.iterdir()):
        families.setdefault(re.sub(r"[a-z]+$", "", path.stem), []).append(path)
    keys = sorted(families, key=lambda name: digest(name.encode()))[
        : settings["inria"]["background_family_count"]
    ]
    for index, key in enumerate(keys):
        path = families[key][0]
        mining = index < settings["inria"]["mining_family_count"]
        origin = source(path, "mining_background" if mining else "background_validation")
        image = bounded(gray_file(path), settings["inria"]["background_max_side"])
        if mining:
            window(image, "mining_background", origin["path"], source_sha256=origin["sha256"])
        else:
            count = 0
            # Fixed grid samples, not classifier-selected; never added to fitting.
            for level, _, x, y, _, _ in pyramid_windows(
                image,
                config.window_size,
                ScanConfig(
                    stride=settings["inria"]["validation_stride"],
                    scale_factor=settings["inria"]["validation_scale_factor"],
                ),
            ):
                if window(
                    level.crop(x, y, config.window_size, config.window_size),
                    "validation_negative",
                    origin["path"],
                ):
                    count += 1
                if count >= settings["inria"]["validation_windows_per_image"]:
                    break
    write_json(
        output / "PLAN.json",
        {
            "config": asdict(config),
            "scan": face_document["scan"],
            "selection": "Validation targets and stopping rules follow the saved config",
            "independent_test_available": False,
            "limitations": [
                "CBCL has no source identity metadata; exact normalized-pixel dedup "
                "is not identity isolation",
                "CBCL test and MIT+CMU already inspected in prior development",
                "MIT+CMU derived boxes are unreviewed, source overlaps CBCL test may exist",
                "INRIA pedestrian-negative scenes require visual face screening; "
                "not certified face annotations",
            ],
            "data_counts": {key: len(value) for key, value in groups.items()},
            "full_image_validation_count": len(records) - len(evaluation),
            "full_image_development_evaluation_count": len(evaluation),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "sources": "Configured CBCL, MIT+CMU and INRIA; no pretrained weights",
        },
    )
    write_json(
        output / "SPLIT.json",
        {"groups": groups, "sources": sources, "development_images": evaluation},
    )
    if any(not group for group in groups.values()) or not evaluation:
        raise ValueError(
            "Prepared training/validation/mining/evaluation groups must all be nonempty"
        )
    return output
