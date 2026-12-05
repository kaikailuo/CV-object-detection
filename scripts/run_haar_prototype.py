"""Bounded, provenance-recorded prototype experiment; every output run must be fresh.

Prepare uses OpenCV only for file decoding/contact sheets. Train runs under python -S.
Evaluation is development evaluation, never a claim of a new independent test set.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from cv_object_detection.detection.custom.haar.detector import ScanConfig, detect, pyramid_windows
from cv_object_detection.detection.custom.haar.evaluation import iou, match_counts, summarize
from cv_object_detection.detection.custom.haar.features import IntegralImage
from cv_object_detection.detection.custom.haar.image import GrayImage, read_pgm, write_pgm
from cv_object_detection.detection.custom.haar.model import load_model, save_model
from cv_object_detection.detection.custom.haar.training import (
    TrainConfig,
    mine_negatives,
    train_cascade,
)

ROOT = Path(__file__).resolve().parents[1]
SCAN = ScanConfig(scale_factor=1.25, stride=4, min_support=1)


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


def prepare(output):
    import cv2
    import numpy as np

    output.mkdir(parents=True, exist_ok=False)
    (output / "windows").mkdir()
    write_json(
        output / "INITIAL_STATE.json",
        {
            "cwd": str(ROOT),
            "git_status": git_identity("status", "--short"),
            "head": git_identity("rev-parse", "HEAD"),
            "warning": "Source exports without Git record null identity; source hashes follow",
        },
    )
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
            "path": path.relative_to(ROOT).as_posix(),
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

    cbcl = ROOT / "data/raw/cbcl_face_1/train"
    for folder, label in (("face", "positive"), ("non-face", "negative")):
        unique = {}
        paths = sorted(
            (cbcl / folder).glob("*.pgm"),
            key=lambda p: digest(p.relative_to(ROOT).as_posix().encode()),
        )
        for path in paths:
            image = read_pgm(path).resize(24, 24)
            unique.setdefault(digest(image.pixels), (path, image))
        rows = list(unique.values())
        for index, (path, image) in enumerate(rows):
            role = f"validation_{label}" if index < len(rows) // 5 else f"fit_{label}"
            origin = source(path, role)
            window(image, role, origin["path"], source_sha256=origin["sha256"])

    manifest_path = ROOT / "data/processed/mit_cmu/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = sorted(manifest["images"], key=lambda r: digest(r["original_sha256"].encode()))
    # Group exact original-file duplicates before allocation, never split crops from one image.
    validation_hashes = list(dict.fromkeys(r["original_sha256"] for r in records))[:30]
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
                crop = image.crop(left, top, right - left, bottom - top).resize(24, 24)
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
    negatives = ROOT / "data/raw/INRIAPerson/Train/neg"
    families = {}
    for path in sorted(negatives.iterdir()):
        families.setdefault(re.sub(r"[a-z]+$", "", path.stem), []).append(path)
    keys = sorted(families, key=lambda name: digest(name.encode()))[:36]
    tiles = []
    for index, key in enumerate(keys):
        path = families[key][0]
        mining = index < 24
        origin = source(path, "mining_background" if mining else "background_validation")
        image = bounded(gray_file(path), 240)
        if mining:
            window(image, "mining_background", origin["path"], source_sha256=origin["sha256"])
        else:
            count = 0
            # Fixed grid samples, not classifier-selected; never added to fitting.
            for level, _, x, y, _, _ in pyramid_windows(
                image, 24, ScanConfig(stride=24, scale_factor=1.5)
            ):
                if window(level.crop(x, y, 24, 24), "validation_negative", origin["path"]):
                    count += 1
                if count >= 64:
                    break
        tile = np.frombuffer(image.pixels, np.uint8).reshape(image.height, image.width)
        tile = cv2.resize(tile, (160, 110))
        tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
        cv2.putText(tile, f"{index:02} {path.stem}", (3, 15), 0, 0.4, (0, 0, 255), 1)
        tiles.append(tile)
    cv2.imwrite(
        str(output / "background_contact.jpg"),
        np.vstack([np.hstack(tiles[i : i + 6]) for i in range(0, 36, 6)]),
    )
    config = TrainConfig(
        feature_step=3,
        max_features=4096,
        max_stages=6,
        max_weak_per_stage=64,
        stage_hit_rate=0.995,
        max_negatives=1024,
        workers=min(8, os.cpu_count() or 1),
        mining_per_image=48,
    )
    write_json(
        output / "PLAN.json",
        {
            "config": asdict(config),
            "scan": asdict(SCAN),
            "selection": (
                "validation threshold at each boosting round; reject stages below cumulative "
                "recall .95 or rejecting <1% surviving validation negatives; stop at cumulative "
                "FPR <= .02 or 6 stages"
            ),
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
            "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "sources": "Existing local CBCL, MIT+CMU, INRIA only; no downloads "
            "or pretrained weights in custom detector",
        },
    )
    write_json(
        output / "SPLIT.json",
        {"groups": groups, "sources": sources, "development_images": evaluation},
    )
    print(json.dumps({key: len(value) for key, value in groups.items()}), flush=True)


def git_identity(*arguments):
    """Git provenance is optional in source-only course delivery directories."""
    if not (ROOT / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", *arguments], cwd=ROOT, text=True, capture_output=True, check=False
        )
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def train(output):
    plan = json.loads((output / "PLAN.json").read_text(encoding="utf-8"))
    split = json.loads((output / "SPLIT.json").read_text(encoding="utf-8"))
    groups = {
        role: [read_pgm(output / row["image"]) for row in rows]
        for role, rows in split["groups"].items()
    }
    config = TrainConfig(**plan["config"])
    snapshot(output, "TRAIN_SOURCE_SNAPSHOT.json")
    start = perf_counter()

    def checkpoint(model, report):
        save_model(
            output / f"stage_{len(model.stages):02d}.json",
            model,
            {"elapsed_seconds": perf_counter() - start, "stages": report["stages"]},
        )
        print(json.dumps(report["stages"][-1]), flush=True)

    model, report = train_cascade(
        groups["fit_positive"],
        groups["fit_negative"],
        config,
        on_stage=checkpoint,
        validation_positives=groups["validation_positive"],
        validation_negatives=groups["validation_negative"],
        mining_backgrounds=groups["mining_background"],
    )
    report.update(
        wall_seconds=perf_counter() - start,
        split_sha256=digest((output / "SPLIT.json").read_bytes()),
        plan_sha256=digest((output / "PLAN.json").read_bytes()),
        sources=split["sources"],
        python=platform.python_version(),
        site_packages_disabled=bool(__import__("sys").flags.no_site),
    )
    save_model(output / "model.json", model, report)
    write_json(output / "TRAINING.json", report)
    reloaded = load_model(output / "model.json")
    assert model == reloaded
    image = groups["mining_background"][0]
    assert detect(image, model, SCAN) == detect(image, reloaded, SCAN)
    write_json(
        output / "ROUNDTRIP.json",
        {
            "parameters_equal": True,
            "image_detections_equal": True,
            "model_sha256": digest((output / "model.json").read_bytes()),
            "model_bytes": (output / "model.json").stat().st_size,
        },
    )
    print(
        json.dumps(
            {
                "training_seconds": report["wall_seconds"],
                "stages": len(model.stages),
                "stop_reason": report["stop_reason"],
            }
        ),
        flush=True,
    )


def snapshot(output, name):
    paths = sorted((ROOT / "src/cv_object_detection/detection/custom/haar").glob("*.py"))
    paths += [Path(__file__)]
    write_json(
        output / name, {p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in paths}
    )
    for path in paths:
        archive = output / "executed_source" / path.relative_to(ROOT)
        archive.parent.mkdir(parents=True, exist_ok=True)
        with archive.open("xb") as stream:
            stream.write(path.read_bytes())


def evaluate_job(arguments):
    output_text, record = arguments
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    output = Path(output_text)
    model = load_model(output / "model.json")
    path = ROOT / record["path"]
    assert digest(path.read_bytes()) == record["sha256"]
    image = bounded(gray_file(path), 320)
    original = gray_file(path)
    start = perf_counter()
    candidates = detect(image, model, SCAN)
    custom_seconds = perf_counter() - start
    weights = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    classifier = cv2.CascadeClassifier(str(weights))
    pixels = np.frombuffer(image.pixels, np.uint8).reshape(image.height, image.width)
    start = perf_counter()
    boxes, _, scores = classifier.detectMultiScale3(
        pixels, scaleFactor=1.1, minNeighbors=3, minSize=(24, 24), outputRejectLevels=True
    )
    baseline_seconds = perf_counter() - start
    raw = {
        "python": [list(c.bbox) for c in candidates],
        "opencv": [
            [int(x), int(y), int(x + w), int(y + h)]
            for (x, y, w, h), score in zip(boxes, np.asarray(scores).reshape(-1), strict=True)
            if score >= 1.0
        ],
    }
    result = {
        **record,
        "input_size": [image.width, image.height],
        "input_gray_sha256": digest(image.pixels),
        "seconds": {"python": custom_seconds, "opencv": baseline_seconds},
        "backends": {},
    }
    sx, sy = original.width / image.width, original.height / image.height
    for backend, predictions in raw.items():
        mapped = [[a * sx, b * sy, c * sx, d * sy] for a, b, c, d in predictions]
        result["backends"][backend] = {
            **match_counts(mapped, record["boxes"], 0.5),
            "boxes": mapped,
            "best_iou_per_gt": [
                max((iou(p, gt) for p in mapped), default=0) for gt in record["boxes"]
            ],
        }
    return result


def evaluate(output):
    import cv2
    import numpy as np

    split = json.loads((output / "SPLIT.json").read_text(encoding="utf-8"))
    rows = []
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [(str(output), row) for row in split["development_images"]]
        with (output / "image_predictions.jsonl").open("x", encoding="utf-8") as stream:
            for row in pool.map(evaluate_job, jobs):
                rows.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                if len(rows) % 20 == 0:
                    print(f"Evaluated {len(rows)} development images", flush=True)
    reports = {}
    for backend in ("python", "opencv"):
        totals = {k: sum(r["backends"][backend][k] for r in rows) for k in ("tp", "fp", "fn")}
        reports[backend] = summarize(**totals)
        overlaps = [v for row in rows for v in row["backends"][backend]["best_iou_per_gt"]]
        reports[backend]["mean_best_iou_per_gt"] = (
            sum(overlaps) / len(overlaps) if overlaps else None
        )
    examples = {}
    for label, predicate in (
        ("has_true_positive", lambda r: r["backends"]["python"]["tp"] > 0),
        ("has_false_positive", lambda r: r["backends"]["python"]["fp"] > 0),
        ("has_missed_face", lambda r: r["backends"]["python"]["fn"] > 0),
    ):
        row = next((r for r in rows if predicate(r)), None)
        if row is None:
            continue
        color = cv2.imdecode(np.frombuffer((ROOT / row["path"]).read_bytes(), np.uint8), 1)
        panels = []
        for backend, hue in (("python", (0, 0, 255)), ("opencv", (255, 0, 0))):
            panel = color.copy()
            for box in row["boxes"]:
                a, b, c, d = map(round, box)
                cv2.rectangle(panel, (a, b), (c, d), (0, 255, 0), 1)
            for box in row["backends"][backend]["boxes"]:
                a, b, c, d = map(round, box)
                cv2.rectangle(panel, (a, b), (c, d), hue, 1)
            cv2.putText(panel, backend, (5, 20), 0, 0.6, hue, 2)
            panels.append(panel)
        cv2.imwrite(str(output / f"{label}.jpg"), np.hstack(panels))
        examples[label] = row["image_id"]
    weights = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    write_json(
        output / "EVALUATION.json",
        {
            "purpose": "development evaluation disjoint from current fitting/calibration; "
            "previously exposed data",
            "independent_test_available": False,
            "image_count": len(rows),
            "metrics": reports,
            "iou_threshold": 0.5,
            "matching": "maximum-cardinality one-to-one",
            "annotation_status": "unreviewed landmark-derived boxes",
            "input_max_side": 320,
            "scan_python": asdict(SCAN),
            "opencv": {
                "version": cv2.__version__,
                "weights_sha256": digest(weights.read_bytes()),
                "scaleFactor": 1.1,
                "minNeighbors": 3,
                "minSize": [24, 24],
                "score_gate": 1.0,
                "note": "Different weights and grouping; detector comparison, "
                "not pure implementation comparison",
            },
            "wall_seconds": perf_counter() - start,
            "examples": examples,
            "model_sha256": digest((output / "model.json").read_bytes()),
        },
    )
    # Previously exposed CBCL official test; one fixed development retest only.
    model = load_model(output / "model.json")
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    with (output / "window_predictions.jsonl").open("x", encoding="utf-8") as stream:
        for folder, positive in (("face", True), ("non-face", False)):
            for path in sorted((ROOT / "data/raw/cbcl_face_1/test" / folder).glob("*.pgm")):
                image = read_pgm(path).resize(24, 24)
                accepted, margin = model.classify(IntegralImage(image), 0, 0)
                key = ("tp" if positive else "fp") if accepted else ("fn" if positive else "tn")
                counts[key] += 1
                stream.write(
                    json.dumps(
                        {
                            "path": path.relative_to(ROOT).as_posix(),
                            "pixel_sha256": digest(image.pixels),
                            "accepted": accepted,
                            "margin": margin,
                            "outcome": key,
                        }
                    )
                    + "\n"
                )
    write_json(
        output / "WINDOW_EVALUATION.json",
        {
            **summarize(counts["tp"], counts["fp"], counts["fn"]),
            "tn": counts["tn"],
            "false_positive_rate": counts["fp"] / (counts["fp"] + counts["tn"]),
            "purpose": "previously used CBCL official test; development retest, not independent",
            "model_sha256": digest((output / "model.json").read_bytes()),
        },
    )
    print(json.dumps(reports), flush=True)


def integrate(output):
    import cv2
    import numpy as np

    from cv_object_detection.detection.custom.python_haar import PythonHaarFaceDetector
    from cv_object_detection.system import main

    split = json.loads((output / "SPLIT.json").read_text(encoding="utf-8"))
    row = split["development_images"][0]
    image = bounded(gray_file(ROOT / row["path"]), 160)
    gray = np.frombuffer(image.pixels, np.uint8).reshape(image.height, image.width)
    color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    height, width = color.shape[:2]
    width, height = width // 2 * 2, height // 2 * 2
    color = color[:height, :width]
    detector = PythonHaarFaceDetector(output / "model.json", SCAN)
    detector.load()
    try:
        result = detector.detect(color)
        pure = detect(
            GrayImage(width, height, color[:, :, 0].tobytes()),
            load_model(output / "model.json"),
            SCAN,
        )
        assert len(result) == len(pure)
        assert all(
            tuple(asdict(d.bbox).values()) == c.bbox and d.score == c.score
            for d, c in zip(result, pure, strict=True)
        )
        assert all(
            d.score_type == "python_haar_last_stage_margin" and d.class_name == "face"
            for d in result
        )
    finally:
        detector.release()
    missing = output / "intentionally_missing_model.json"
    try:
        PythonHaarFaceDetector(missing).load()
    except FileNotFoundError as error:
        assert missing.name in str(error)
        missing_message = str(error)
    else:
        raise AssertionError("Missing model must raise FileNotFoundError")
    video = output / "integration_input.avi"
    source_video = next(iter(sorted(ROOT.glob("*_raw.mp4"))), None)
    capture = cv2.VideoCapture(str(source_video)) if source_video else None
    frames = []
    try:
        if capture is not None:
            assert capture.isOpened()
            for _ in range(3):
                ok, frame = capture.read()
                assert ok
                if not frames:
                    ratio = min(1, 160 / max(frame.shape[:2]))
                    width = max(2, int(frame.shape[1] * ratio) // 2 * 2)
                    height = max(2, int(frame.shape[0] * ratio) // 2 * 2)
                frames.append(cv2.resize(frame, (width, height)))
        else:
            frames = [color] * 3
    finally:
        if capture is not None:
            capture.release()
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (width, height))
    try:
        assert writer.isOpened()
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    for backend in ("python", "opencv"):
        arguments = [
            "--video",
            str(video),
            "--mode",
            "face",
            "--face-backend",
            backend,
            "--output",
            str(output / f"pipeline_{backend}"),
            "--max-frames",
            "3",
            "--output-format",
            "both",
        ]
        if backend == "python":
            arguments += [
                "--face-model",
                str(output / "model.json"),
                "--face-scale-factor",
                "1.25",
                "--python-face-stride",
                "4",
                "--python-face-min-support",
                "1",
            ]
        main(arguments)
        assert len(list((output / f"pipeline_{backend}").glob("frame_*.jpg"))) == 3
        assert (output / f"pipeline_{backend}/detections.mp4").stat().st_size > 0
    write_json(
        output / "INTEGRATION.json",
        {
            "image_adapter_count": len(result),
            "pure_and_adapter_count_equal": True,
            "video_frames_each_backend": 3,
            "backends": ["python", "opencv"],
            "synthetic_video_from_real_image": source_video is None,
            "source_video": source_video.relative_to(ROOT).as_posix() if source_video else None,
            "source_video_sha256": digest(source_video.read_bytes()) if source_video else None,
            "video_transformation": "first 3 frames; max side 160; even dimensions; MJPG 5fps",
            "output_size": [width, height],
            "missing_model_error": missing_message,
            "model_sha256": digest((output / "model.json").read_bytes()),
        },
    )


def verify(output):
    """Replay the deterministic mining and audit source/group isolation after training."""
    split = json.loads((output / "SPLIT.json").read_text(encoding="utf-8"))
    report = json.loads((output / "TRAINING.json").read_text(encoding="utf-8"))
    config = TrainConfig(**report["config"])
    groups = {}
    for role, records in split["groups"].items():
        groups[role] = []
        for record in records:
            image = read_pgm(output / record["image"])
            assert digest(image.pixels) == record["pixel_sha256"]
            groups[role].append(image)
    for source in split["sources"]:
        assert digest((ROOT / source["path"]).read_bytes()) == source["sha256"]
    pixels = {role: {image.pixels for image in images} for role, images in groups.items()}
    assert not (pixels["fit_positive"] | pixels["fit_negative"]) & (
        pixels["validation_positive"] | pixels["validation_negative"]
    )
    calibration_paths = {
        s["path"] for s in split["sources"] if s["role"] == "full_image_calibration"
    }
    evaluation_paths = {r["path"] for r in split["development_images"]}
    assert not calibration_paths & evaluation_paths
    audit = []
    for index, logged in enumerate(report["mining"]):
        previous = load_model(output / f"stage_{index:02d}.json") if index else None
        pool = (
            groups["mining_background"] + groups["fit_negative"]
            if index
            else groups["fit_negative"]
        )
        stats = {}
        mined = mine_negatives(pool, previous, config, statistics=stats)
        assert all(logged[key] == value for key, value in stats.items())
        assert len({image.pixels for image in mined}) == len(mined)
        if previous:
            assert all(previous.classify(IntegralImage(image), 0, 0)[0] for image in mined)
            real = mine_negatives(groups["mining_background"], previous, config)
            real_hashes = {digest(image.pixels) for image in real}
        else:
            real_hashes = set()
        hashes = [digest(image.pixels) for image in mined]
        audit.append(
            {
                "stage_index": index + 1,
                "count": len(mined),
                "from_real_backgrounds": len(set(hashes) & real_hashes),
                "all_pass_previous_cascade": bool(previous),
                "mined_pixel_sha256": hashes,
                "replayed_statistics": stats,
            }
        )
    # Recompute actual cumulative rates from the final model, independent of report totals.
    model = load_model(output / "model.json")
    rates = [
        sum(model.classify(IntegralImage(p), 0, 0)[0] for p in groups[role]) / len(groups[role])
        for role in ("validation_positive", "validation_negative")
    ]
    assert rates[0] == report["stages"][-1]["cumulative_detection_rate"]
    assert rates[1] == report["stages"][-1]["cumulative_false_positive_rate"]
    write_json(
        output / "VERIFICATION.json",
        {
            "source_and_window_hashes_verified": True,
            "fit_validation_pixel_disjoint": True,
            "calibration_evaluation_image_disjoint": True,
            "identity_or_related_scene_isolation_guaranteed": False,
            "mining_replay": audit,
            "final_validation_rates_recomputed": rates,
        },
    )
    print("Source, split, HNM replay and validation metrics verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "train", "evaluate", "integrate", "verify"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    globals()[args.phase](args.output.resolve())


if __name__ == "__main__":
    main()
