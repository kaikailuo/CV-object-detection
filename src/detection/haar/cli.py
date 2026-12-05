"""Project Haar detector: autonomous JSON model training, PGM detection and evaluation."""

import argparse
import hashlib
import json
import logging
import platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from src.configuration import face_training_config, load_config

from .detector import ScanConfig, detect
from .evaluation import match_counts, summarize, validate_box
from .image import GrayImage, read_pgm, write_pgm
from .model import load_model, save_model
from .training import TrainConfig, train_cascade

logger = logging.getLogger(__name__)


def _json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fresh(path):
    path.mkdir(parents=True, exist_ok=False)


def train_directory(positive_dir, negative_dir, output, config, *, negative_crops=False):
    paths = [sorted(positive_dir.glob("*.pgm")), sorted(negative_dir.glob("*.pgm"))]
    if any(not group for group in paths):
        raise ValueError("Each training directory must contain at least one .pgm image")
    images = [[read_pgm(path) for path in group] for group in paths]
    if negative_crops:
        images[1] = [im.resize(config.window_size, config.window_size) for im in images[1]]
    sources = [
        {"role": role, "filename": path.name, "sha256": _sha(path)}
        for role, group in zip(("positive", "negative"), paths, strict=True)
        for path in group
    ]
    start = perf_counter()
    model, report = train_cascade(*images, config)
    report.update(
        {
            "training_seconds": perf_counter() - start,
            "negative_input_kind": "resized_crops" if negative_crops else "backgrounds",
            "sources": sources,
            "python_version": platform.python_version(),
            "model_origin": "trained_here_no_pretrained_weights",
        }
    )
    _fresh(output)
    save_model(output / "model.json", model, report)
    # Exercise serialized-model inference, rather than only the in-memory model.
    reloaded = load_model(output / "model.json")
    if reloaded != model:
        raise RuntimeError("Model round-trip changed trained parameters")
    _json(output / "training_report.json", report)
    logger.info("Trained %d stage(s), model reloaded: %s", len(model.stages), output)
    return output / "model.json"


def render(image, candidates):
    pixels = bytearray(image.pixels)
    for candidate in candidates:
        x1, y1, x2, y2 = candidate.bbox
        for x in range(x1, x2):
            pixels[y1 * image.width + x] = 255
            pixels[(y2 - 1) * image.width + x] = 255
        for y in range(y1, y2):
            pixels[y * image.width + x1] = 255
            pixels[y * image.width + x2 - 1] = 255
    return GrayImage(image.width, image.height, bytes(pixels))


def detect_file(model_path, image_path, output, config):
    model = load_model(model_path)
    image = read_pgm(image_path)
    start = perf_counter()
    candidates = detect(image, model, config)
    elapsed = perf_counter() - start
    _fresh(output)
    _json(
        output / "detections.json",
        {
            "image": image_path.name,
            "image_sha256": _sha(image_path),
            "model_sha256": _sha(model_path),
            "scan": asdict(config),
            "coordinate_format": "original_pixels_zero_based_half_open_xyxy",
            "score_type": "python_haar_last_stage_margin",
            "score_is_probability": False,
            "resize_scan_group_seconds": elapsed,
            "detections": [asdict(c) for c in candidates],
        },
    )
    write_pgm(output / "overlay.pgm", render(image, candidates))
    return candidates


def evaluate_manifest(model_path, manifest_path, output, config, threshold=0.5):
    model = load_model(model_path)
    training = json.loads(model_path.read_text(encoding="utf-8"))["training"]
    # Provenance includes evaluation-only sources as well as fitted/calibration data.
    # Only an explicit evaluation-only role is exempt; legacy/unknown roles remain
    # protected so missing metadata cannot silently disable leakage checks.
    training_hashes = {
        s["sha256"]
        for s in training.get("sources", [])
        if s.get("role") != "development_evaluation"
    }
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("images"), list):
        raise ValueError("Evaluation manifest requires an images array")
    records = document["images"]
    if not records:
        raise ValueError("Evaluation manifest must contain images")
    rows = []
    seen = set()
    for record in records:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("image"), str)
            or not isinstance(record.get("boxes"), list)
        ):
            raise ValueError("Each evaluation record needs an image path and boxes array")
        path = (manifest_path.parent / record["image"]).resolve()
        digest = _sha(path)
        if digest in training_hashes:
            raise ValueError("Evaluation image is also a training source")
        if digest in seen:
            raise ValueError("Duplicate evaluation image contents")
        seen.add(digest)
        image = read_pgm(path)
        targets = record["boxes"]
        for box in targets:
            validate_box(box, image.width, image.height)
        start = perf_counter()
        predictions = detect(image, model, config)
        elapsed = perf_counter() - start
        counts = match_counts([p.bbox for p in predictions], targets, threshold)
        rows.append(
            {
                "image": record["image"],
                "image_sha256": digest,
                **counts,
                "resize_scan_group_seconds": elapsed,
                "detections": [asdict(p) for p in predictions],
            }
        )
    totals = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn")}
    report = {
        **summarize(**totals),
        "image_count": len(rows),
        "iou_threshold": threshold,
        "matching": "maximum_cardinality_one_to_one",
        "purpose": document.get("purpose", "unspecified"),
        "scan": asdict(config),
        "model_sha256": _sha(model_path),
        "manifest_sha256": _sha(manifest_path),
        "images": rows,
        "timing_scope": "resize+integral+scan+group; excludes file IO and evaluation",
        "python_version": platform.python_version(),
    }
    _fresh(output)
    _json(output / "evaluation.json", report)
    logger.info("Evaluation counts: %s", totals)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train a configured model; no pretrained weights")
    train.add_argument(
        "--prepared", type=Path, help="Directory produced by src.datasets.cli prepare-haar"
    )
    train.add_argument("--positives", type=Path)
    train.add_argument("--negatives", type=Path)
    train.add_argument("--preset", "--profile", dest="preset")
    train.add_argument("--workers", type=int)
    train.add_argument("--negative-crops", action="store_true")
    for name in (
        "window-size",
        "feature-step",
        "max-features",
        "max-stages",
        "max-weak-per-stage",
        "max-negatives",
        "seed",
    ):
        train.add_argument(f"--{name}", type=int)
    train.add_argument("--stage-hit-rate", type=float)
    train.add_argument("--stage-false-positive-rate", type=float)
    for name in ("detect", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--model", type=Path, required=True)
        for key in ("scale-factor", "group-epsilon"):
            command.add_argument(f"--{key}", type=float)
        for key in ("stride", "min-support"):
            command.add_argument(f"--{key}", type=int)
        if name == "detect":
            command.add_argument("--image", type=Path, required=True)
        else:
            command.add_argument("--manifest", type=Path)
            command.add_argument("--prepared", type=Path)
            command.add_argument("--dataset-config", type=Path)
            command.add_argument("--iou", type=float, default=0.5)
    for command in commands.choices.values():
        command.add_argument("--config", type=Path)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.output.exists():
            raise FileExistsError(f"Choose a fresh output directory: {args.output}")
        settings = load_config("face", args.config)
        scan_options = dict(settings["scan"])
        for key in ("scale_factor", "stride", "min_support", "group_epsilon"):
            value = getattr(args, key, None)
            if value is not None:
                scan_options[key] = value
        scan = ScanConfig(**scan_options)
        if args.command == "train":
            if args.prepared:
                if (
                    args.positives
                    or args.negatives
                    or args.preset
                    or args.negative_crops
                    or any(
                        getattr(args, key, None) is not None
                        for key in (
                            "window_size",
                            "feature_step",
                            "max_features",
                            "max_stages",
                            "max_weak_per_stage",
                            "max_negatives",
                            "seed",
                            "stage_hit_rate",
                            "stage_false_positive_rate",
                        )
                    )
                ):
                    raise ValueError(
                        "Prepared training uses PLAN.json; choose the preset during prepare-haar"
                    )
                from .workflow import train_prepared

                train_prepared(args.prepared, args.output, args.workers)
            else:
                if args.positives is None or args.negatives is None:
                    raise ValueError("Provide --prepared, or both --positives and --negatives")
                options = asdict(face_training_config(settings, args.preset))
                for key in tuple(options):
                    value = getattr(args, key, None)
                    if value is not None:
                        options[key] = value
                train_directory(
                    args.positives,
                    args.negatives,
                    args.output,
                    TrainConfig(**options),
                    negative_crops=args.negative_crops,
                )
        elif args.command == "detect":
            detect_file(args.model, args.image, args.output, scan)
        elif args.prepared:
            if args.manifest:
                raise ValueError("Choose --prepared or --manifest")
            from .workflow import evaluate_prepared

            evaluate_prepared(
                args.model, args.prepared, args.output, args.dataset_config, scan, args.iou
            )
        elif args.manifest:
            evaluate_manifest(args.model, args.manifest, args.output, scan, args.iou)
        else:
            raise ValueError("Evaluation requires --prepared or --manifest")
    except FileNotFoundError as error:
        parser.exit(
            2,
            f"error: {error}. See data/README.md for inputs; "
            "train a JSON model with python -m src.detection.haar.cli train.\n",
        )
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
