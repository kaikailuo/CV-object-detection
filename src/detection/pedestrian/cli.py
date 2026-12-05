"""Train/calibrate enhanced resources or evaluate the configured pedestrian detector."""

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

from src.configuration import load_config, project_path, validate_pedestrian


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("calibrate", "train", "evaluate"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset-config", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--preset", choices=("baseline", "enhanced"), default="enhanced")
    parser.add_argument("--split", choices=("Train", "Test"), default="Test")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        settings = load_config("pedestrian", args.config)
        validate_pedestrian(settings)
        datasets = load_config("dataset", args.dataset_config)
        if args.command == "train":
            try:
                from .training import train_hnm_linear_svm, train_stage2_multifeature_svm
            except ModuleNotFoundError as error:
                raise ValueError(
                    "Install training dependencies: python -m pip install '.[training]'"
                ) from error
        dataset_root = args.dataset_root or project_path(
            datasets["datasets"]["inria"]["root"], args.dataset_config
        )
        if not dataset_root.is_dir():
            raise FileNotFoundError(f"Prepare INRIA as described in data/README.md: {dataset_root}")
        output = args.output or project_path(settings["artifacts"]["directory"], args.config)
        if output.exists():
            raise FileExistsError(f"Choose a fresh output directory: {output}")
        if args.command == "evaluate":
            evaluate(
                dataset_root,
                args.split,
                output,
                args.preset,
                args.models_dir or project_path(settings["artifacts"]["directory"], args.config),
                settings,
                datasets["datasets"]["inria"],
            )
            return
        # scikit-learn is imported only for training; inference needs NumPy/OpenCV only.
        from .calibration import calibrate_box_margins_on_train

        output.mkdir(parents=True)
        margins = calibrate_box_margins_on_train(
            dataset_root, output, settings, datasets["datasets"]["inria"]
        )
        report = {
            "purpose": "INRIA_Train_only_not_independent_evaluation",
            "settings": settings,
            "dataset_root": str(dataset_root),
            "calibration_margins": margins,
        }
        if args.command == "train":
            stage1, stage1_report = train_hnm_linear_svm(
                dataset_root, output, settings, datasets["datasets"]["inria"]
            )
            stage2, alpha, logs = train_stage2_multifeature_svm(
                dataset_root, output, stage1, margins, settings, datasets["datasets"]["inria"]
            )
            report.update(
                stage1=str(stage1),
                stage2=str(stage2),
                stage1_training=stage1_report,
                fusion_alpha=alpha,
                stage2_training=logs,
            )
        (output / "training.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")


def evaluate(dataset_root, split, output, preset, models_dir, settings, dataset):
    from time import perf_counter

    from src.core.models import FramePacket
    from src.datasets.inria_person import configured_full_images, read_inria_image
    from src.evaluation.pedestrian_metrics import evaluate_full_image_detections

    from .presets import build_preset_detector_and_postprocessor

    detector, policy = build_preset_detector_and_postprocessor(
        preset, models_dir, settings=settings
    )
    samples = configured_full_images(dataset_root, dataset, split)
    predictions = []
    latencies = []
    rows = []
    detector.load()
    try:
        for index, sample in enumerate(samples):
            image = read_inria_image(sample.image_path)
            frame = FramePacket(index, 0.0, image, str(sample.image_path))
            start = perf_counter()
            detections = detector.detect(image)
            latencies.append((perf_counter() - start) * 1000)
            result = policy.process(detections, frame)
            predictions.append(result)
            rows.append({"image": sample.image_id, "detections": [asdict(d) for d in result]})
    finally:
        detector.release()
    metrics = evaluate_full_image_detections(
        preset, [s.ground_truth for s in samples], predictions, latencies
    )
    report = {
        "purpose": "historically_exposed_development_evaluation_not_new_independent_test",
        "split": split,
        "preset": preset,
        "metrics": asdict(metrics),
        "images": rows,
        "timing_scope": "detector.detect only; excludes file IO and external postprocessing",
        "score_scope": "AP uses gated/postprocessed predictions, not unfiltered proposals",
    }
    output.mkdir(parents=True)
    (output / "evaluation.json").write_text(
        json.dumps(report, indent=2, default=lambda value: value.tolist()) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
