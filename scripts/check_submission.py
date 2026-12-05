"""Exercise delivery resources and synthetic flows; never measures real accuracy."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def check(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    commands = []

    def run(label, arguments, expected=0, message=None):
        command = [sys.executable, *map(str, arguments)]
        result = subprocess.run(
            command, cwd=ROOT, env=environment, text=True, capture_output=True, timeout=120
        )
        (output / f"{label}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        commands.append({"label": label, "argv": command, "returncode": result.returncode})
        if result.returncode != expected:
            raise RuntimeError(f"{label}: exit {result.returncode}; see {output / label}.log")
        if message and message not in result.stdout + result.stderr:
            raise RuntimeError(f"{label}: missing expected diagnostic {message!r}")

    manifest = json.loads((ROOT / "docs/resources.json").read_text(encoding="utf-8"))
    for resource in manifest["resources"]:
        path = ROOT / resource["path"]
        assert path.stat().st_size == resource["bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == resource["sha256"]

    video = output / "synthetic_input.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (160, 128))
    try:
        assert writer.isOpened()
        for index in range(3):
            image = np.full((128, 160, 3), 40 + index * 30, dtype=np.uint8)
            cv2.rectangle(image, (24 + index * 8, 24), (70 + index * 8, 105), (180, 160, 90), -1)
            writer.write(image)
    finally:
        writer.release()

    runs = {}
    candidate = ROOT / "data/processed/python_haar/candidate/model.json"
    for label, mode in (
        ("face", "face"),
        ("pedestrian", "pedestrian"),
        ("both", "both"),
        ("python_face", "face"),
    ):
        arguments = [
            "-m",
            "cv_object_detection.system",
            "--video",
            video,
            "--mode",
            mode,
            "--output",
            output / label,
            "--max-frames",
            "3",
            "--output-format",
            "both",
            "--video-fps",
            "5",
        ]
        if label == "python_face":
            arguments += [
                "--face-backend",
                "python",
                "--face-model",
                candidate,
                "--face-scale-factor",
                "1.25",
            ]
        run(label, arguments)
        report = json.loads((output / label / "run.json").read_text(encoding="utf-8"))
        assert report["status"] == "complete" and report["frames_processed"] == 3
        assert len(list((output / label).glob("frame_*.jpg"))) == 3
        records = (output / label / "frames.jsonl").read_text().splitlines()
        assert len(records) == 3
        for record in map(json.loads, records):
            assert (record["width"], record["height"]) == (160, 128)
            assert record["timings_seconds"]
        capture = cv2.VideoCapture(str(output / label / "detections.mp4"))
        decoded = 0
        try:
            assert capture.isOpened()
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                assert frame.shape[:2] == (128, 160)
                decoded += 1
        finally:
            capture.release()
        assert decoded == 3
        if mode in {"pedestrian", "both"}:
            assert report["models"][-1]["preset"] == "v1b"
        runs[label] = {"frames": decoded, "models": report["models"]}

    module = ["-S", "-m", "cv_object_detection.detection.custom.haar"]
    flow = output / "haar_flow"
    run("haar_demo", [*module, "demo", "--output", flow])
    run(
        "haar_train",
        [
            *module,
            "train",
            "--profile",
            "smoke",
            "--positives",
            flow / "positives",
            "--negatives",
            flow / "negatives",
            "--output",
            output / "haar_train",
        ],
    )
    run(
        "candidate_detect",
        [
            *module,
            "detect",
            "--model",
            candidate,
            "--image",
            flow / "scene_0.pgm",
            "--output",
            output / "candidate_detect",
        ],
    )
    run(
        "haar_evaluate",
        [
            *module,
            "evaluate",
            "--model",
            output / "haar_train/model.json",
            "--manifest",
            flow / "evaluation_manifest.json",
            "--output",
            output / "haar_evaluate",
        ],
    )
    run(
        "missing_model",
        [
            *module,
            "detect",
            "--model",
            output / "missing.json",
            "--image",
            flow / "scene_0.pgm",
            "--output",
            output / "missing",
        ],
        expected=2,
        message="missing.json",
    )
    run(
        "missing_calibration",
        [
            "-m",
            "cv_object_detection.system",
            "--video",
            video,
            "--mode",
            "pedestrian",
            "--models-dir",
            output / "missing",
            "--output",
            output / "missing_pedestrian",
        ],
        expected=2,
        message="train_box_calibration.npz",
    )
    run(
        "missing_xml",
        [
            "-m",
            "cv_object_detection.system",
            "--video",
            video,
            "--mode",
            "face",
            "--face-model",
            output / "missing.xml",
            "--output",
            output / "missing_face",
        ],
        expected=2,
        message="missing.xml",
    )
    result = {
        "purpose": "synthetic_delivery_flow_not_accuracy_or_performance_benchmark",
        "status": "passed",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "resources_verified": manifest["resources"],
        "video": {"kind": "synthetic", "size": [160, 128], "frames": 3, "fps": 5},
        "runs": runs,
        "commands": commands,
        "camera_and_display_tested": False,
    }
    (output / "acceptance.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Delivery flow passed; evidence: {output / 'acceptance.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(args.output.resolve())


if __name__ == "__main__":
    main()
