"""Prepared-data training and original-coordinate development evaluation."""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .detector import ScanConfig, detect
from .evaluation import match_counts, summarize
from .image import read_pgm
from .model import load_model, save_model
from .training import TrainConfig, train_cascade


def train_prepared(prepared: Path, output: Path, workers: int | None = None):
    plan = json.loads((prepared / "PLAN.json").read_text(encoding="utf-8"))
    split = json.loads((prepared / "SPLIT.json").read_text(encoding="utf-8"))
    groups = {
        role: [read_pgm(prepared / row["image"]) for row in rows]
        for role, rows in split["groups"].items()
    }
    options = dict(plan["config"])
    if workers is not None:
        options["workers"] = workers
    config = TrainConfig(**options)
    if output.exists():
        raise FileExistsError(f"Choose a fresh model output directory: {output}")
    for role, rows in split["groups"].items():
        for row, image in zip(rows, groups[role], strict=True):
            if sha256(image.pixels).hexdigest() != row["pixel_sha256"]:
                raise ValueError(f"Prepared window changed: {row['image']}")
    start = perf_counter()
    model, report = train_cascade(
        groups["fit_positive"],
        groups["fit_negative"],
        config,
        validation_positives=groups["validation_positive"],
        validation_negatives=groups["validation_negative"],
        mining_backgrounds=groups["mining_background"],
    )
    report.update(
        wall_seconds=perf_counter() - start,
        sources=split["sources"],
        plan_sha256=sha256((prepared / "PLAN.json").read_bytes()).hexdigest(),
        split_sha256=sha256((prepared / "SPLIT.json").read_bytes()).hexdigest(),
    )
    output.mkdir(parents=True)
    save_model(output / "model.json", model, report)
    if load_model(output / "model.json") != model:
        raise RuntimeError("Model serialization changed trained parameters")
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return output / "model.json"


def evaluate_prepared(
    model_path: Path,
    prepared: Path,
    output: Path,
    dataset_config=None,
    scan_config=None,
    iou_threshold=0.5,
):
    from src.configuration import load_config, project_path
    from src.datasets.haar_preparation import bounded, gray_file

    document = load_config("dataset", dataset_config)
    plan = json.loads((prepared / "PLAN.json").read_text(encoding="utf-8"))
    split = json.loads((prepared / "SPLIT.json").read_text(encoding="utf-8"))
    model = load_model(model_path)
    training = json.loads(model_path.read_text(encoding="utf-8"))["training"]
    protected = {
        row["sha256"]
        for row in training.get("sources", [])
        if row.get("role") != "development_evaluation"
    }
    scan = scan_config or ScanConfig(**plan["scan"])
    seen = set()
    rows = []
    for row in split["development_images"]:
        path = project_path(row["path"], dataset_config)
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != row["sha256"] or digest in protected or digest in seen:
            raise ValueError("Changed, duplicate or training-overlapping evaluation image")
        seen.add(digest)
        original = gray_file(path)
        image = bounded(original, document["datasets"]["mit_cmu"]["max_evaluation_side"])
        predictions = detect(image, model, scan)
        boxes = [
            [
                c.bbox[0] * original.width / image.width,
                c.bbox[1] * original.height / image.height,
                c.bbox[2] * original.width / image.width,
                c.bbox[3] * original.height / image.height,
            ]
            for c in predictions
        ]
        rows.append(
            {
                "image": row["path"],
                **match_counts(boxes, row["boxes"], iou_threshold),
                "boxes": boxes,
            }
        )
    if not rows:
        raise ValueError("No prepared development images")
    totals = {key: sum(row[key] for row in rows) for key in ("tp", "fp", "fn")}
    report = {
        "purpose": "historically_exposed_development_evaluation_not_independent_test",
        "metrics": summarize(**totals),
        "scan": asdict(scan),
        "iou_threshold": iou_threshold,
        "images": rows,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
