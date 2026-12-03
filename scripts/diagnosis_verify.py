"""Verify saved experiment artifacts and decoded video counts without new inference."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from run_algorithm_diagnosis import write_json


def signature(record):
    return sorted(json.dumps(d, sort_keys=True) for d in record["detections"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output
    rows = json.loads((root / "video_results.json").read_text())
    checks = []
    signatures = {}
    modes = {r["mode"] for r in rows}
    if len(rows) != len(modes) * 5 * 3:
        raise ValueError("Missing video measurement")
    for row in rows:
        directory = root / "videos" / f"{row['source']}_{row['mode']}_r{row['repeat']}"
        frames = [
            json.loads(line) for line in (directory / "frames.jsonl").read_text().splitlines()
        ]
        assert [f["frame"] for f in frames] == list(range(row["frames"]))
        for frame in frames:
            for detection in frame["detections"]:
                box = detection["bbox"]
                assert 0 <= box["x1"] < box["x2"] <= 640
                assert 0 <= box["y1"] < box["y2"] <= 480
                assert detection["score_type"] in {"svm_decision", "opencv_level_weight"}
        cap = cv2.VideoCapture(str(directory / "detections.mp4"))
        decoded = 0
        try:
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                decoded += 1
        finally:
            cap.release()
        assert decoded == row["frames"]
        key = row["source"], row["mode"]
        current = [signature(f) for f in frames]
        consistent = key not in signatures or signatures[key] == current
        signatures.setdefault(key, current)
        checks.append(
            {
                "source": row["source"],
                "mode": row["mode"],
                "repeat": row["repeat"],
                "jsonl_frames": len(frames),
                "decoded_frames": decoded,
                "same_detection_multisets_across_repeats": consistent,
            }
        )
    frozen = json.loads((root / "recommended_configs.json").read_text(encoding="utf-8"))
    for task, profiles in frozen["tasks"].items():
        for item in profiles.values():
            for stage in ("A", "B"):
                config_path = root / "predictions" / f"{stage}_{task}_{item['name']}.config.json"
                assert json.loads(config_path.read_text()) == item["config"]
    images = json.loads((root / "DATA_MANIFEST.json").read_text(encoding="utf-8"))["entries"]
    assert all(
        hashlib.sha256((root / e["image"]).read_bytes()).hexdigest() == e["sha256"] for e in images
    )
    with (root / "experiment_results.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == len(list((root / "results").glob("*.json"))) == 75
    write_json(
        root / "artifact_verification.json",
        {
            "status": "PASS",
            "experiment_rows": len(csv_rows),
            "manifest_entries_verified": len(images),
            "video_runs": len(rows),
            "decoded_video_frames": sum(c["decoded_frames"] for c in checks),
            "videos": checks,
        },
    )
    (root / "cases/video").mkdir(parents=True, exist_ok=True)
    for source in ("single_face", "shibuya", "negative", "interview", "walking"):
        sheet = np.zeros((500, 960, 3), dtype=np.uint8)
        for column, mode in enumerate(("baseline", "balanced", "realtime")):
            path = root / "videos" / f"{source}_{mode}_r1/detections.mp4"
            cap = cv2.VideoCapture(str(path))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                for line, seconds in enumerate((1, 3)):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, round(seconds * fps))
                    ok, image = cap.read()
                    if not ok:
                        raise ValueError(path)
                    tile = cv2.resize(image, (320, 240))
                    cv2.putText(tile, f"{mode} t={seconds}s", (4, 20), 0, 0.5, (0, 255, 255), 1)
                    sheet[line * 250 : line * 250 + 240, column * 320 : (column + 1) * 320] = tile
            finally:
                cap.release()
        cv2.imwrite(str(root / f"cases/video/{source}.jpg"), sheet)
    print("PASS:", len(rows), "videos,", sum(c["decoded_frames"] for c in checks), "decoded frames")


if __name__ == "__main__":
    main()
