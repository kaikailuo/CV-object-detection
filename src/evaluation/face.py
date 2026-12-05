"""Fixed face evaluation on explicitly provisional MIT+CMU landmark-derived boxes."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.configuration import load_config, project_path
from src.core.models import BoundingBox, FramePacket
from src.datasets.face_evaluation import match_boxes
from src.detection.haar.evaluation import summarize
from src.system import build_detection_system
from src.visualization.opencv_renderer import read_image


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset-config", type=Path)
    parser.add_argument("--backend", choices=("opencv", "python"), default="opencv")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-derived-boxes", action="store_true")
    args = parser.parse_args(argv)
    try:
        if not args.allow_derived_boxes:
            raise ValueError(
                "MIT+CMU boxes are unreviewed project heuristics; opt in with --allow-derived-boxes"
            )
        if args.output.exists():
            raise FileExistsError(f"Choose a fresh output: {args.output}")
        if args.limit is not None and args.limit < 1:
            raise ValueError("--limit must be positive")
        settings = load_config("face", args.config)
        dataset = load_config("dataset", args.dataset_config)
        directory = project_path(dataset["datasets"]["mit_cmu"]["prepared"], args.dataset_config)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        records = manifest["images"][: args.limit]
        if not records:
            raise ValueError("Empty face evaluation manifest")
        manager, policy, models = build_detection_system(
            "face", face_backend=args.backend, face_model=args.model, face_settings=settings
        )
        manager.load()
        rows = []
        try:
            for index, record in enumerate(records):
                image = read_image(directory / record["image"])
                frame = FramePacket(index, 0.0, image, record["image_id"])
                detections, _ = manager.detect(image, image)
                detections = policy.process(detections, frame)
                truth = [BoundingBox(*face["bbox"]) for face in record["faces"]]
                matches = match_boxes([d.bbox for d in detections], truth)
                rows.append(
                    {
                        "image": record["image_id"],
                        **{k: matches[k] for k in ("tp", "fp", "fn")},
                        "detections": [asdict(d) for d in detections],
                    }
                )
        finally:
            manager.release()
        totals = {key: sum(r[key] for r in rows) for key in ("tp", "fp", "fn")}
        report = {
            "purpose": "development_evaluation_unreviewed_boxes_not_independent_test",
            "models": models,
            "metrics": summarize(**totals),
            "images": rows,
            "iou_threshold": 0.5,
        }
        args.output.mkdir(parents=True)
        (args.output / "evaluation.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
