"""A: OpenCV detector + pretrained model; B: project Haar detector + pretrained model;
C: project Haar detector + project-trained model. B/C use separate model paths."""

import argparse
import hashlib
import json
import logging
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from src.configuration import load_config
from src.detection.haar.cascade_search import Config
from src.detection.haar.cascade_search import detect as detect_pretrained
from src.detection.haar.detector import Candidate, detect
from src.detection.haar.evaluation import (
    match_counts,
    summarize,
    validate_box,
)
from src.detection.haar.model import load_model
from src.detection.haar.xml_cascade import SCORE_TYPE, load_default_xml

from .face_comparison_inputs import (
    SCAN,
    c_model_identity,
    load_assets,
    read_input,
    resolve_c_model,
    write_json,
)

logger = logging.getLogger(__name__)
SCAN_B = Config()

BACKENDS = {
    "A": {
        "label": "OpenCV 原生检测器 + OpenCV 预训练模型",
        "engine": "opencv_native_cascade",
        "model_origin": "opencv_pretrained_xml",
        "inference_path": "src.detection.haar.opencv_detector",
    },
    "B": {
        "label": "自研 Haar 检测器 + OpenCV 预训练模型",
        "engine": "project_python_haar",
        "model_origin": "opencv_pretrained_xml",
        "inference_path": "src.detection.haar.cascade_search",
    },
    "C": {
        "label": "自研 Haar 检测器 + 自主训练模型",
        "engine": "project_python_haar",
        "model_origin": "project_trained_json",
        "inference_path": "src.detection.haar.detector",
    },
}


def original_coordinates(candidates, original_size, input_size):
    sx, sy = original_size[0] / input_size[0], original_size[1] / input_size[1]
    predictions = []
    for candidate in candidates:
        a, b, c, d = candidate.bbox
        # An exact input edge denotes an exact original edge. Multiplying that
        # endpoint by a rounded scale can otherwise overshoot by one ULP. Keep
        # interior arithmetic and strict validation unchanged; never clip errors.
        box = [
            float(original_size[0]) if a == input_size[0] else a * sx,
            float(original_size[1]) if b == input_size[1] else b * sy,
            float(original_size[0]) if c == input_size[0] else c * sx,
            float(original_size[1]) if d == input_size[1] else d * sy,
        ]
        validate_box(box, *original_size)
        predictions.append({"bbox": box, "score": candidate.score, "support": candidate.support})
    return predictions


def evaluate_rows(
    rows, output: Path, model_b, xml: Path, model_path: Path, data_root: Path, *, render=False
):
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    # A delegates to OpenCV; B/C use project Haar inference paths for their model types.
    from src.detection.haar.opencv_detector import HaarConfig, OpenCVHaarFaceDetector

    adapter = OpenCVHaarFaceDetector(
        HaarConfig(scale_factor=1.1, min_neighbors=3, min_size=(24, 24), equalize_hist=False),
        model_path=xml,
        apply_model_score_threshold=True,
        model_score_threshold=1.0,
    )
    adapter.load()
    model_c = load_model(model_path)
    totals = {b: {k: 0 for k in ("tp", "fp", "fn")} for b in "ABC"}
    durations = {b: [] for b in "ABC"}
    example_status = []
    started = perf_counter()
    try:
        with (output / "predictions.jsonl").open("x", encoding="utf8") as stream:
            for row in rows:
                original, image = read_input(row, data_root)
                record = {
                    **row,
                    "input_size": [image.width, image.height],
                    "original_size": [original.width, original.height],
                    "input_gray_sha256": hashlib.sha256(image.pixels).hexdigest(),
                    "backends": {},
                }
                for backend, model, score_type in (
                    ("A", None, "opencv_level_weight"),
                    ("B", model_b, SCORE_TYPE),
                    ("C", model_c, "python_haar_last_stage_margin"),
                ):
                    start = perf_counter()
                    if backend == "A":
                        pixels = np.frombuffer(image.pixels, np.uint8).reshape(
                            image.height,
                            image.width,
                        )
                        # Repeating grayscale into BGR preserves bytes in the unchanged
                        # adapter's BGR2GRAY, preserving the shared grayscale input.
                        detections = adapter.detect(np.repeat(pixels[:, :, None], 3, axis=2))
                        candidates = [
                            Candidate(
                                (int(d.bbox.x1), int(d.bbox.y1), int(d.bbox.x2), int(d.bbox.y2)),
                                d.score,
                            )
                            for d in detections
                        ]
                    elif backend == "B":
                        candidates = [
                            Candidate((x, y, x + w, y + h), item.score, item.support)
                            for item in detect_pretrained(image, model, SCAN_B)
                            for x, y, w, h in (item.rect,)
                        ]
                    else:
                        candidates = detect(image, model, SCAN)
                    elapsed = perf_counter() - start
                    predictions = original_coordinates(
                        candidates, (original.width, original.height), (image.width, image.height)
                    )
                    counts = match_counts([p["bbox"] for p in predictions], row["boxes"], 0.5)
                    metrics = {**summarize(**counts), "fppi": counts["fp"]}
                    result = {
                        "detector_id": f"e3_{backend}",
                        **BACKENDS[backend],
                        "score_type": score_type,
                        "score_is_probability": False,
                        "predictions": predictions,
                        "metrics": metrics,
                        "detection_seconds": elapsed,
                        "score_gate": 1.0 if backend in ("A", "B") else None,
                    }
                    record["backends"][backend] = result
                    durations[backend].append(elapsed)
                    for key in counts:
                        totals[backend][key] += counts[key]
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                b = record["backends"]["B"]["metrics"]
                example_status.append(
                    {
                        "image_id": row["image_id"],
                        "has_tp": b["tp"] > 0,
                        "has_fp": b["fp"] > 0,
                        "has_fn": b["fn"] > 0,
                    }
                )
                if render:
                    render_comparison(output, row, record, data_root)
                logger.info("%s B TP/FP/FN=%s/%s/%s", row["image_id"], b["tp"], b["fp"], b["fn"])
    finally:
        adapter.release()
    report = {
        "purpose": "development_evaluation",
        "backends": BACKENDS,
        "image_count": len(rows),
        "gt_count": sum(len(r["boxes"]) for r in rows),
        "metrics": {
            b: {**summarize(**totals[b]), "fppi": totals[b]["fp"] / len(rows)} for b in "ABC"
        },
        "timing": {
            b: {
                "seconds_per_image": durations[b],
                "total_detection_seconds": sum(durations[b]),
                "mean_detection_seconds": sum(durations[b]) / len(rows),
                "p95_detection_seconds": float(np.percentile(durations[b], 95)),
            }
            for b in "ABC"
        },
        "timing_scope": "B/C: respective pyramid+resize+integrals+classify+group+filter; "
        "A: unchanged adapter "
        "including grayscale bridge; all exclude load/IO/shared pre-resize/remap/metrics",
        "whole_loop_wall_seconds": perf_counter() - started,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "opencv_threads": cv2.getNumThreads(),
            "opencl": False,
        },
        "examples": example_status,
        "scan_b": asdict(SCAN_B),
        "scan_c": asdict(SCAN),
        "input_max_side": 320,
        "iou": 0.5,
        "matching": "maximum_cardinality_one_to_one",
        "annotation_status": "unreviewed_project_heuristic",
        "independent_test": False,
        "xml_sha256": model_b.sha256,
    }
    write_json(output / "RESULTS.json", report)
    return report


def render_comparison(output, row, record, data_root):
    import cv2
    import numpy as np

    source = cv2.imdecode(np.frombuffer((data_root / row["path"]).read_bytes(), np.uint8), 1)
    panels = []
    for name in ("GT", "A", "B", "C"):
        panel = source.copy()
        for box in row["boxes"]:
            a, b, c, d = map(round, box)
            cv2.rectangle(panel, (a, b), (c, d), (0, 200, 0), 1)
        if name != "GT":
            result = record["backends"][name]
            for pred in result["predictions"]:
                a, b, c, d = map(round, pred["bbox"])
                cv2.rectangle(panel, (a, b), (c, d), (0, 0, 255), 1)
            counts = result["metrics"]
            title = f"{name}: TP {counts['tp']} FP {counts['fp']} FN {counts['fn']}"
        else:
            title = "GT derived landmarks"
        scale = min(1, 480 / max(panel.shape[:2]))
        panel = cv2.resize(
            panel, (max(1, round(panel.shape[1] * scale)), max(1, round(panel.shape[0] * scale)))
        )
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 23), (255, 255, 255), -1)
        cv2.putText(panel, title, (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        panels.append(panel)
    combined = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
    destination = output / (row["image_id"].replace("/", "_") + ".png")
    encoded, buffer = cv2.imencode(".png", combined)
    if not encoded:
        raise OSError("Failed to encode comparison")
    with destination.open("xb") as stream:
        stream.write(buffer.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("evaluate", "smoke"):
        sub = commands.add_parser(
            name, help="Compare native/project Haar detectors and pretrained/project-trained models"
        )
        sub.add_argument("--split", type=Path, required=True)
        sub.add_argument(
            "--model-c",
            type=Path,
            help="Standard C model override; default: face.json face_comparison.c_model.path",
        )
        sub.add_argument(
            "--face-config", type=Path, help="Face configuration including C model asset"
        )
        sub.add_argument("--data-root", type=Path, default=Path.cwd())
        sub.add_argument("--xml", type=Path)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--render", action="store_true")
    single = commands.add_parser(
        "detect-b", help="Project Haar detector with pretrained XML on a PGM image"
    )
    single.add_argument("--xml", type=Path, required=True)
    single.add_argument("--image", type=Path, required=True)
    single.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.command == "detect-b":
        from src.detection.haar.image import read_pgm

        model = load_default_xml(args.xml)
        predictions = detect_pretrained(read_pgm(args.image), model, SCAN_B)
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(
            args.output / "detections.json",
            {
                **BACKENDS["B"],
                "model": model.structure(),
                "score_type": SCORE_TYPE,
                "detections": [asdict(p) for p in predictions],
            },
        )
        return
    try:
        settings = load_config("face", args.face_config)
        args.model_c = resolve_c_model(settings, args.model_c, args.face_config)
        rows, xml, model = load_assets(
            args.split, args.model_c, args.xml, face_settings=settings
        )
        identity = c_model_identity(args.model_c, settings)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")
    if args.command == "smoke":
        rows = [r for r in rows if r["boxes"]][:2] + [r for r in rows if not r["boxes"]][:1]
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "MODEL_STRUCTURE.json", model.structure())
    write_json(args.output / "MODEL_C_IDENTITY.json", identity)
    evaluate_rows(rows, args.output, model, xml, args.model_c, args.data_root, render=args.render)


if __name__ == "__main__":
    main()
