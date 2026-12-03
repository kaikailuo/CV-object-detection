"""Analyze saved predictions without rerunning detectors or tuning on held-out data."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from diagnosis_eval import match_image, overlap_matrix
from run_algorithm_diagnosis import load_image, write_json


def analyze_prediction(entries: list[dict], records: list[dict]) -> dict:
    by_id = {e["id"]: e for e in entries}
    best_overlaps = []
    truncated = {True: [0, 0], False: [0, 0]}
    sizes = []
    distributions = {"tp": [], "fp": []}
    for record in records:
        e = by_id[record["id"]]
        if e["annotation_status"] == "unlabelled_diagnostic_only":
            continue
        matched = match_image(e, record["predictions"])
        matrix = overlap_matrix(e, record["predictions"])
        for j, obj in enumerate(e["objects"]):
            if obj.get("ignore", False):
                continue
            best_overlaps.append(float(matrix[:, j].max()) if len(matrix) else 0.0)
            if "bbox" in obj:
                sizes.append(obj["bbox"][3] - obj["bbox"][1])
                flag = bool(obj.get("truncated", False))
                truncated[flag][0] += int(j in matched["matched_gt"])
                truncated[flag][1] += 1
            else:
                sizes.append(2 * obj["ellipse"][0])
        for pred, flag in zip(record["predictions"], matched["flags"], strict=True):
            if flag in distributions:
                distributions[flag].append(pred["score"])
    return {
        "ground_truths": len(best_overlaps),
        "best_candidate_overlap_ge": {
            str(t): sum(x >= t for x in best_overlaps) for t in (0.1, 0.3, 0.5, 0.7)
        },
        "interpretation": (
            "oracle coverage only, not one-to-one recall or AP; no GT/model calibration"
        ),
        "target_extent_percentiles": np.percentile(sizes, [0, 25, 50, 75, 100]).tolist()
        if sizes
        else [],
        "truncated_matched_total": truncated,
        "score_distributions": distributions,
    }


def draw_case(root: Path, entry: dict, record: dict, output: Path) -> dict:
    image = load_image(root, entry)
    result = match_image(entry, record["predictions"])
    for obj in entry["objects"]:
        color = (180, 180, 180) if obj.get("ignore", False) else (0, 220, 0)
        if "bbox" in obj:
            x1, y1, x2, y2 = map(round, obj["bbox"])
            cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), color, 2)
        else:
            major, minor, angle, cx, cy = obj["ellipse"]
            cv2.ellipse(
                image,
                (round(cx), round(cy)),
                (round(major), round(minor)),
                angle * 180 / np.pi,
                0,
                360,
                color,
                2,
            )
    for pred, flag in zip(record["predictions"], result["flags"], strict=True):
        x1, y1, x2, y2 = map(round, pred["bbox"])
        color = (255, 140, 0) if flag == "tp" else (0, 0, 255)
        cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), color, 1)
        cv2.putText(
            image,
            f"{flag} {pred['score']:.2f}",
            (x1, max(12, y1 - 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
        )
    cv2.imwrite(str(output), image)
    return {
        "id": entry["id"],
        "image": str(output.relative_to(root)),
        "match": result,
        "legend": "green=original GT; gray=difficult; blue=matched; red=unmatched/duplicate",
    }


def cases(root: Path, manifest: dict) -> None:
    directory = root / "cases"
    directory.mkdir(exist_ok=True)
    chosen = []
    for task in ("face", "pedestrian"):
        entries = [e for e in manifest["entries"] if e["task"] == task and e["stage"] == "B"]
        by_id = {e["id"]: e for e in entries}
        for path in sorted((root / "predictions").glob(f"B_{task}_*.jsonl")):
            records = [json.loads(line) for line in path.read_text().splitlines()]
            categories = {"success": [], "false_positive": [], "miss": [], "localization": []}
            for record in records:
                e = by_id[record["id"]]
                result = match_image(e, record["predictions"])
                if result["tp"]:
                    categories["success"].append(record)
                if result["fp"]:
                    categories["false_positive"].append(record)
                if result["fn"]:
                    categories["miss"].append(record)
                matrix = overlap_matrix(e, record["predictions"])
                if result["fn"] and matrix.size and 0.1 <= matrix.max() < 0.5:
                    record["case_max_iou"] = float(matrix.max())
                    categories["localization"].append(record)
            for category, candidates in categories.items():
                if category == "localization":
                    candidates.sort(key=lambda r: -r["case_max_iou"])
                for i, record in enumerate(candidates[:2]):
                    output = directory / f"{path.stem}_{category}_{i}.jpg"
                    chosen.append(
                        {
                            "category": category,
                            "configuration": path.stem,
                            **draw_case(root, by_id[record["id"]], record, output),
                        }
                    )
    write_json(root / "case_manifest.json", chosen)


def plot(root: Path, results: list[dict], performance: list[dict]) -> None:
    # Plot-only dependencies are isolated from the production environment.
    sys.path.insert(0, str((root / "plot_dependencies").resolve()))
    os.environ["MPLCONFIGDIR"] = str((root / "tmp/matplotlib").resolve())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    charts = root / "charts"
    charts.mkdir(exist_ok=True)
    for task in ("face", "pedestrian"):
        data = [r for r in results if r["task"] == task and r["stage"] == "A"]
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        ax.scatter([r["mean_ms"] for r in data], [r["f1"] * 100 for r in data], alpha=0.55)
        pareto = [
            r
            for r in data
            if not any(
                q["f1"] >= r["f1"]
                and q["mean_ms"] <= r["mean_ms"]
                and (q["f1"] > r["f1"] or q["mean_ms"] < r["mean_ms"])
                for q in data
            )
        ]
        pareto.sort(key=lambda r: r["mean_ms"])
        ax.plot([r["mean_ms"] for r in pareto], [r["f1"] * 100 for r in pareto], color="tomato")
        for r in pareto:
            ax.annotate(
                r["name"],
                (r["mean_ms"], r["f1"] * 100),
                fontsize=7,
                xytext=(4, 4),
                textcoords="offset points",
            )
        ax.set(
            xlabel="Detector mean ms (screening only)",
            ylabel="F1 (%) at IoU >= 0.5",
            title=f"{task}: screening trade-off (not independent validation)",
        )
        ax.grid(alpha=0.25)
        fig.savefig(charts / f"{task}_pareto.png", dpi=160)
        fig.savefig(charts / f"{task}_pareto.svg")
        plt.close(fig)
        data = [r for r in results if r["task"] == task and r["stage"] == "B"]
        fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
        x = np.arange(len(data))
        ax.bar(x - 0.15, [r["f1"] * 100 for r in data], width=0.3, label="F1")
        ax.bar(x + 0.15, [r["ap50"] * 100 for r in data], width=0.3, label="AP@0.5 (returned set)")
        ax.set(
            xticks=x,
            xticklabels=[r["name"] for r in data],
            ylabel="Percent",
            title=f"{task}: frozen candidates, held-out image validation",
        )
        ax.tick_params(axis="x", labelrotation=12)
        ax.legend()
        fig.savefig(charts / f"{task}_validation.png", dpi=160)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        names = sorted({r["name"] for r in performance if r["task"] == task})
        for i, name in enumerate(names):
            rows = [r for r in performance if r["task"] == task and r["name"] == name]
            ax.scatter([i] * len(rows), [r["mean_ms"] for r in rows], label=name)
        ax.set(
            xticks=range(len(names)),
            xticklabels=names,
            ylabel="Mean detector ms per image",
            title=f"{task}: all three repeats, same 30 predecoded images",
        )
        fig.savefig(charts / f"{task}_performance_repeats.png", dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output
    manifest = json.loads((root / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    results = [json.loads(p.read_text(encoding="utf-8")) for p in (root / "results").glob("*.json")]
    details = {}
    for path in sorted((root / "predictions").glob("*.jsonl")):
        stage, task, name = path.stem.split("_", 2)
        if stage != "B" and name not in {"baseline", "official_gamma_true", "final_threshold_0"}:
            continue
        entries = [e for e in manifest["entries"] if e["task"] == task and e["stage"] == stage]
        records = [json.loads(line) for line in path.read_text().splitlines()]
        details[path.stem] = analyze_prediction(entries, records)
    write_json(root / "localization_and_scores.json", details)
    resources = []
    for filename in sorted({r["config"].get("model") for r in results if r["task"] == "face"}):
        path = Path(cv2.data.haarcascades) / filename
        node = ET.fromstring(path.read_text(encoding="utf-8")).find("cascade")
        classifier = cv2.CascadeClassifier(str(path))
        resources.append(
            {
                "filename": filename,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "feature_type": classifier.getFeatureType(),
                "window": classifier.getOriginalWindowSize(),
                "stages": node.findtext("stageNum"),
                "source": f"https://github.com/opencv/opencv/blob/4.12.0/data/haarcascades/{filename}",
                "license": (
                    "Original XML copyright/license header; OpenCV bundled third-party model"
                ),
            }
        )
    write_json(root / "model_inventory.json", resources)
    data_stats = {}
    for task in ("face", "pedestrian"):
        a = [e for e in manifest["entries"] if e["task"] == task and e["stage"] == "A"]
        b = [e for e in manifest["entries"] if e["task"] == task and e["stage"] == "B"]
        duplicate_hashes = set(e["sha256"] for e in a) & set(e["sha256"] for e in b)
        if duplicate_hashes:
            raise ValueError("Exact image leakage across A/B")
        data_stats[task] = {
            "A": len(a),
            "B": len(b),
            "exact_hash_overlap": 0,
            "identity_or_scene_overlap": (
                "not audited; disjoint files/folds do not imply identity independence"
            ),
        }
    write_json(root / "data_split_audit.json", data_stats)
    performance = json.loads((root / "performance_repeats.json").read_text())
    cases(root, manifest)
    plot(root, results, performance)
    for path in Path("scripts").glob("*diagnos*.py"):
        shutil.copy2(path, root / "scripts" / path.name)


if __name__ == "__main__":
    main()
