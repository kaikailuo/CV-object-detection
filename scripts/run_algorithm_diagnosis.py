"""Progressive traditional-detector experiments; preserves every completed prediction."""

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import shutil
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from diagnosis_eval import (
    ExperimentDetector,
    config_baseline,
    match_image,
    summarize,
    timed_detection,
)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load_image(root: Path, entry: dict) -> np.ndarray:
    image = cv2.imdecode(
        np.frombuffer((root / entry["image"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR
    )
    if image is None:
        raise ValueError(entry["image"])
    return image


def experiment(
    root: Path, task: str, name: str, config: dict, entries: list[dict], stage: str
) -> dict:
    path = root / "predictions" / f"{stage}_{task}_{name}.jsonl"
    config_path = path.with_suffix(".config.json")
    if path.exists():
        if json.loads(config_path.read_text()) != json.loads(json.dumps(config)):
            raise ValueError(f"Resume config mismatch: {path}")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        if len(records) != len(entries) or [r["id"] for r in records] != [e["id"] for e in entries]:
            raise ValueError(f"Partial or incompatible experiment: {path}")
    else:
        detector = ExperimentDetector(task, config)
        records = []
        try:
            detector.detect(load_image(root, entries[0]))
            write_json(config_path, config)
            with path.open("w", encoding="utf-8") as stream:
                for entry in entries:
                    predictions, ms = timed_detection(detector, load_image(root, entry))
                    record = {"id": entry["id"], "ms": ms, "predictions": predictions}
                    stream.write(json.dumps(record) + "\n")
                    records.append(record)
        finally:
            detector.release()
    result = {
        "task": task,
        "stage": stage,
        "name": name,
        "config": config,
        **summarize(entries, records),
    }
    write_json(root / "results" / f"{stage}_{task}_{name}.json", result)
    logging.info(
        "%s %s %s F1=%s AP=%s ms=%.2f",
        stage,
        task,
        name,
        result["f1"],
        result["ap50"],
        result["mean_ms"],
    )
    return result


def configurations(task: str) -> list[tuple[str, dict]]:
    baseline = config_baseline(task)
    configs = [("baseline", baseline)]
    if task == "face":
        axes = {
            "preprocess": [
                "equalize",
                "clahe",
                "gamma:0.5",
                "gamma:0.75",
                "gamma:1.5",
                "gaussian:3",
                "gaussian:5",
                "median:3",
            ],
            "scale_factor": [1.03, 1.05, 1.15, 1.2],
            "min_neighbors": [2, 4, 5, 6, 8],
            "min_size": [[32, 32], [48, 48], [64, 64]],
            "model": [f"haarcascade_frontalface_{s}.xml" for s in ("alt", "alt2", "alt_tree")],
        }
    else:
        # Probe V0 first, then anchor controlled variables to the actual no-arg official descriptor.
        baseline = {**baseline, "gamma_correction": True}
        configs.append(("official_gamma_true", baseline))
        axes = {
            "preprocess_mode": ["gamma", "clahe_lab", "gaussian"],
            "hit_threshold": [-0.5, -0.25, 0.25, 0.5, 1.0],
            "scale": [1.03, 1.1, 1.15],
            "win_stride": [[4, 4], [16, 16]],
            "final_threshold": [0, 1, 3, 4],
            "padding": [[0, 0], [16, 16], [32, 32]],
            "work_width": [480, 640, 960, 1280],
            "upsample_min_height": [480],
            "max_image_width": [480],
            "nms_method": ["greedy", "weighted_cluster"],
        }
    for key, values in axes.items():
        for i, value in enumerate(values):
            configs.append((f"{key}_{i}", {**baseline, key: value}))
    if task == "pedestrian":
        for method in ("greedy", "weighted_cluster"):
            for iou in (0.3, 0.45, 0.6):
                configs.append(
                    (
                        f"ungrouped_{method}_{iou}",
                        {
                            **baseline,
                            "final_threshold": 0,
                            "nms_method": method,
                            "nms_iou_threshold": iou,
                        },
                    )
                )
        configs.append(("external_gamma_v0", {**config_baseline(task), "preprocess_mode": "gamma"}))
    return configs


def audit(root: Path, manifest: dict) -> None:
    available = [e for e in manifest["entries"] if e["task"] == "pedestrian" and e["stage"] == "A"]
    entries = [available[i] for i in np.linspace(0, len(available) - 1, 12, dtype=int)]
    properties = [
        "winSize",
        "blockSize",
        "blockStride",
        "cellSize",
        "nbins",
        "gammaCorrection",
        "L2HysThreshold",
        "signedGradient",
        "nlevels",
        "derivAperture",
        "winSigma",
    ]
    results = []
    for gamma in (False, True):
        config = {**config_baseline("pedestrian"), "gamma_correction": gamma}
        adapter = ExperimentDetector("pedestrian", config)
        hog = cv2.HOGDescriptor()
        if not gamma:
            # Loading an explicit constructor reference is intentionally distinguished from no-arg.
            hog = cv2.HOGDescriptor(
                (64, 128),
                (16, 16),
                (8, 8),
                (8, 8),
                9,
                1,
                -1.0,
                cv2.HOGDescriptor_L2Hys,
                0.2,
                False,
                64,
                False,
            )
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        try:
            for entry in entries:
                image = load_image(root, entry)
                start = perf_counter()
                boxes, scores = hog.detectMultiScale(
                    image,
                    hitThreshold=0,
                    winStride=(8, 8),
                    padding=(8, 8),
                    scale=1.05,
                    groupThreshold=2,
                    useMeanshiftGrouping=False,
                )
                direct_ms = (perf_counter() - start) * 1000
                direct = sorted(
                    [
                        [int(x), int(y), int(x + w), int(y + h), float(s)]
                        for (x, y, w, h), s in zip(boxes, np.asarray(scores).ravel(), strict=True)
                    ]
                )
                preds, adapter_ms = timed_detection(adapter, image)
                actual = sorted([p["bbox"] + [p["score"]] for p in preds])
                results.append(
                    {
                        "gamma": gamma,
                        "id": entry["id"],
                        "equivalent": direct == actual,
                        "direct_ms": direct_ms,
                        "adapter_ms": adapter_ms,
                        "n": len(preds),
                    }
                )
        finally:
            adapter.release()
    default = cv2.HOGDescriptor()
    write_json(
        root / "source_audit.json",
        {
            "default_hog": {p: getattr(default, p) for p in properties},
            "descriptor_size": default.getDescriptorSize(),
            "svm_vector_size": len(cv2.HOGDescriptor_getDefaultPeopleDetector()),
            "svm_sha256": hashlib.sha256(
                cv2.HOGDescriptor_getDefaultPeopleDetector().tobytes()
            ).hexdigest(),
            "adapter_comparisons": results,
            "all_equivalent": all(r["equivalent"] for r in results),
            "trained_models": (
                "BLOCKED: only synthetic pytest fixtures found, not original training artifacts"
            ),
            "production_defaults_changed": False,
        },
    )


def select_candidates(results: list[dict]) -> dict:
    base = next(r for r in results if r["name"] == "baseline")
    accuracy = max(results, key=lambda r: (r["f1"] or 0, r["ap50"] or 0, -r["mean_ms"]))
    eligible = [
        r
        for r in results
        if (r["f1"] or 0) >= 0.8 * (base["f1"] or 0)
        and (r["recall"] or 0) >= 0.8 * (base["recall"] or 0)
    ]
    speed = min(eligible, key=lambda r: r["mean_ms"])
    balanced = min(
        [r for r in results if (r["f1"] or 0) >= 0.95 * (accuracy["f1"] or 0)],
        key=lambda r: r["mean_ms"],
    )
    return {"accuracy": accuracy, "realtime": speed, "balanced": balanced}


def screen(root: Path, manifest: dict, tasks: list[str]) -> None:
    audit(root, manifest)
    frozen = {
        "status": "EXPERIMENTAL_CANDIDATES_NOT_PRODUCTION_DEFAULTS",
        "tasks": {},
        "selection_policy": (
            "A only: max F1; fastest >=80% baseline F1/recall; fastest >=95% best F1"
        ),
    }
    if (root / "recommended_configs.json").exists():
        frozen = json.loads((root / "recommended_configs.json").read_text(encoding="utf-8"))
    for task in tasks:
        entries = [e for e in manifest["entries"] if e["task"] == task and e["stage"] == "A"]
        if not any(e["objects"] for e in entries):
            raise ValueError(
                f"No labelled positive data for {task}; do not fabricate recommendations"
            )
        results = [
            experiment(root, task, name, cfg, entries, "A") for name, cfg in configurations(task)
        ]
        if task == "face":
            records = [
                json.loads(line)
                for line in (root / "predictions/A_face_baseline.jsonl").read_text().splitlines()
            ]
            by_id = {e["id"]: e for e in entries}
            scores = {"tp": [], "fp": []}
            for record in records:
                entry = by_id[record["id"]]
                if entry["annotation_status"] not in {
                    "original_ellipses",
                    "visual_reviewed_negative",
                }:
                    continue
                matched = match_image(entry, record["predictions"])
                for pred, flag in zip(record["predictions"], matched["flags"], strict=True):
                    if flag in scores:
                        scores[flag].append(pred["score"])
            write_json(root / "face_score_distribution.json", scores)
            if scores["fp"]:
                for i, threshold in enumerate(np.quantile(scores["fp"], [0.5, 0.75, 0.9])):
                    cfg = {**config_baseline(task), "score_threshold": float(threshold)}
                    results.append(experiment(root, task, f"score_quantile_{i}", cfg, entries, "A"))
        # Combine measured useful factors only; no full Cartesian search.
        base = config_baseline(task)
        if task == "pedestrian":
            base["gamma_correction"] = True
        beneficial = sorted(
            [r for r in results if r["f1"] > results[0]["f1"]], key=lambda r: -r["f1"]
        )
        changes = []
        for result in beneficial:
            delta = {k: v for k, v in result["config"].items() if base.get(k) != v}
            if delta and not any(set(delta) & set(d) for d in changes):
                changes.append(delta)
            if len(changes) >= 3:
                break
        for i in range(1, len(changes)):
            config = dict(base)
            for delta in changes[: i + 1]:
                config.update(delta)
            results.append(experiment(root, task, f"combination_{i}", config, entries, "A"))
        selected = select_candidates(results)
        frozen["tasks"][task] = {
            key: {
                "name": r["name"],
                "config": r["config"],
                "screening_metrics": {
                    k: r[k] for k in ("precision", "recall", "f1", "ap50", "mean_ms")
                },
            }
            for key, r in selected.items()
        }
        frozen["tasks"][task]["baseline"] = {"name": "baseline", "config": config_baseline(task)}
        if task == "pedestrian":
            frozen["tasks"][task]["official_reference"] = {
                "name": "official_gamma_true",
                "config": base,
            }
    write_json(root / "recommended_configs.json", frozen)


def validate(root: Path, manifest: dict) -> None:
    frozen = json.loads((root / "recommended_configs.json").read_text(encoding="utf-8"))
    for task, selected in frozen["tasks"].items():
        entries = [e for e in manifest["entries"] if e["task"] == task and e["stage"] == "B"]
        unique = {r["name"]: r["config"] for r in selected.values()}
        for name, config in unique.items():
            experiment(root, task, name, config, entries, "B")


def performance(root: Path, manifest: dict) -> None:
    frozen = json.loads((root / "recommended_configs.json").read_text(encoding="utf-8"))
    rows = []
    for task, selected in frozen["tasks"].items():
        # Same predecoded, held-out 30 images for every candidate and every repetition.
        entries = [e for e in manifest["entries"] if e["task"] == task and e["stage"] == "B"]
        entries = [entries[i] for i in np.linspace(0, len(entries) - 1, 30, dtype=int)]
        images = [load_image(root, e) for e in entries]
        write_json(root / f"performance_samples_{task}.json", [e["id"] for e in entries])
        unique = {r["name"]: r["config"] for r in selected.values()}
        for repeat in range(3):
            # Rotate execution order to reduce fixed-order thermal bias.
            order = list(unique)
            order = order[repeat % len(order) :] + order[: repeat % len(order)]
            for name in order:
                detector = ExperimentDetector(task, unique[name])
                try:
                    detector.detect(images[0])
                    latencies = [timed_detection(detector, im)[1] for im in images]
                finally:
                    detector.release()
                row = {
                    "task": task,
                    "name": name,
                    "repeat": repeat + 1,
                    "n": len(images),
                    "mean_ms": float(np.mean(latencies)),
                    "p50_ms": float(np.median(latencies)),
                    "p95_ms": float(np.percentile(latencies, 95)),
                    "fps": 1000 / float(np.mean(latencies)),
                    "latencies_ms": latencies,
                }
                rows.append(row)
                write_json(root / "performance_repeats.json", rows)
                logging.info(
                    "Performance %s %s repeat %s: %.2f ms", task, name, repeat + 1, row["mean_ms"]
                )


def export_csv(root: Path) -> None:
    results = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "results").glob("*.json"))
    ]
    if not results:
        return
    with (root / "experiment_results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                    for k, v in result.items()
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--phase", choices=["screen", "validate", "performance", "audit", "export"], required=True
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--task", choices=["face", "pedestrian", "both"], default="both")
    args = parser.parse_args()
    if args.phase == "screen" and any((args.output / "results").glob("B_*.json")):
        parser.error("Held-out validation already exists; do not retune this run on B")
    cv2.setNumThreads(args.threads)
    cv2.ocl.setUseOpenCL(False)
    for directory in ("logs", "predictions", "results", "scripts"):
        (args.output / directory).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(args.output / "logs" / f"{args.phase}.log", encoding="utf-8"),
        ],
    )
    with (args.output / "commands.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"argv": sys.argv, "cwd": str(Path.cwd())}) + "\n")
    for path in Path("scripts").glob("*diagnos*.py"):
        shutil.copy2(path, args.output / "scripts" / path.name)
    write_json(
        args.output / "environment.json",
        {
            "python": sys.version,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "logical_cpu": os.cpu_count(),
            "opencv_threads": cv2.getNumThreads(),
            "opencl": False,
            "timing": (
                "one warmup; perf_counter; detect + pixel preprocessing + score/NMS + adapter; "
                "excludes decode/load/eval/draw"
            ),
        },
    )
    manifest = json.loads((args.output / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    try:
        if args.phase == "screen":
            tasks = ["face", "pedestrian"] if args.task == "both" else [args.task]
            screen(args.output, manifest, tasks)
        elif args.phase == "validate":
            validate(args.output, manifest)
        elif args.phase == "performance":
            performance(args.output, manifest)
        elif args.phase == "audit":
            audit(args.output, manifest)
    finally:
        export_csv(args.output)


if __name__ == "__main__":
    main()
