"""Run the real system CLI on frozen five-second clips, including three timing repeats."""

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np
from diagnosis_eval import overlap_matrix
from validate_pedestrian_models import PRESETS, PREVIOUS
from validate_pedestrian_resources import sha256, write_json

from cv_object_detection.system import main as system_main


def stats(output: Path) -> dict:
    run = json.loads((output / "run.json").read_text("utf-8"))
    records = [json.loads(line) for line in (output / "frames.jsonl").read_text().splitlines()]
    count = np.array([len(r["detections"]) for r in records])
    previous = []
    unmatched = pairs = 0
    for record in records:
        predictions = [
            {"bbox": list(d["bbox"].values())}
            for d in record["detections"]
            if d["class_name"] == "person"
        ]
        matrix = overlap_matrix({"objects": previous}, predictions)
        edges = sorted(
            [(matrix[i, j], i, j) for i, j in zip(*np.where(matrix >= 0.5), strict=True)],
            reverse=True,
        )
        used_i, used_j = set(), set()
        for _, i, j in edges:
            if i not in used_i and j not in used_j:
                used_i.add(i)
                used_j.add(j)
        if previous or predictions:
            unmatched += len(previous) + len(predictions) - 2 * len(used_i)
            pairs += len(previous) + len(predictions)
        previous = predictions
    timing = {}
    for stage in ("detection", "processing", "total"):
        milliseconds = np.array([r["timings_seconds"][stage] * 1000 for r in records])
        timing[stage] = {
            "mean_ms": float(milliseconds.mean()),
            "p50_ms": float(np.median(milliseconds)),
            "p95_ms": float(np.percentile(milliseconds, 95)),
            "fps": 1000 / float(milliseconds.mean()),
        }
    cap = cv2.VideoCapture(str(output / "detections.mp4"))
    decoded = 0
    try:
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            decoded += 1
    finally:
        cap.release()
    if decoded != len(records) or run["status"] != "complete":
        raise ValueError(f"Video output incomplete: {output}")
    return {
        "output": str(output),
        "frames": len(records),
        "decoded_frames": decoded,
        "throughput_fps": run["throughput_fps"],
        "timing": timing,
        "detections_by_class": run["detections_by_class"],
        "frames_with_output": int((count > 0).sum()),
        "count_change_ratio": float(np.mean(count[1:] != count[:-1])),
        "adjacent_unmatched_box_ratio": unmatched / pairs if pairs else 0,
        "temporal_limit": "No GT/tracking; movement, entries and false boxes all affect proxy",
        "video_sha256": sha256(output / "detections.mp4"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--joint", choices=["V3", "V4", "V5"])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--benchmark-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(args.threads)
    cv2.ocl.setUseOpenCL(False)
    metadata = json.loads((PREVIOUS / "video_inputs.json").read_text("utf-8"))
    results = []
    plans = [
        (m, name, repeat)
        for repeat in (1, 2, 3)
        for m in metadata
        for name in PRESETS
        if repeat == 1 or m["source"] in {"shibuya", "single_face"}
    ]
    if args.joint:
        plans = [(m, args.joint, 1) for m in metadata]
    if args.benchmark_only:
        plans = [
            (m, name, repeat)
            for repeat in (1, 2, 3)
            for m in metadata
            for name in PRESETS
            if m["source"] == "shibuya"
        ]
    for meta, name, repeat in plans:
        suffix = "joint" if args.joint else "pedestrian"
        directory = "videos" if args.threads == 1 else f"videos_t{args.threads}"
        output = args.run / f"{directory}/{suffix}_{meta['source']}_{name}_r{repeat}"
        if not (output / "run.json").is_file():
            source = PREVIOUS / meta["clip"]
            cli = [
                "--video",
                str(source),
                "--mode",
                "both" if args.joint else "pedestrian",
                "--pedestrian-preset",
                PRESETS[name],
                "--output",
                str(output),
                "--video-fps",
                str(meta["fps"]),
                "--output-format",
                "video",
            ]
            if args.joint:
                cli += [
                    "--face-model",
                    str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt.xml"),
                ]
            write_json(
                args.run / f"commands/{output.name}_t{args.threads}.json",
                {
                    "entry": "cv_object_detection.system.main",
                    "argv": cli,
                    "threads": args.threads,
                    "input_sha256": sha256(source),
                },
            )
            try:
                system_main(cli)
            except ValueError as error:
                logging.error("Formal system failed %s: %s", output.name, error)
        saved = json.loads((output / "run.json").read_text("utf-8"))
        if saved["status"] != "complete":
            result = {
                "output": str(output),
                "status": saved["status"],
                "error": saved.get("error"),
                "throughput_fps": None,
            }
        else:
            result = stats(output)
            result["status"] = "complete"
        result.update(
            source=meta["source"],
            variant=name,
            repeat=repeat,
            joint=bool(args.joint),
            threads=args.threads,
        )
        results.append(result)
        result_name = "joint_video_results" if args.joint else "video_results"
        if args.threads != 1:
            result_name += f"_t{args.threads}"
        write_json(args.run / (result_name + ".json"), results)
        logging.info("VERIFIED %s %s FPS", output.name, result["throughput_fps"])


if __name__ == "__main__":
    main()
