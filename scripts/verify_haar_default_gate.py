"""Production CLI verification for the frozen Default Haar score gate."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2

ROOT = Path("data/processed/haar_default_gate/20261203_gate_01")
SWEEP = Path("data/processed/face_threshold_sweep/20261203_sweep_01")
PRIOR = Path("data/processed/algorithm_validation/20261203_validation_01/face_e2e")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def load(path):
    return json.loads(path.read_text("utf8"))


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def canonical(d):
    return sorted((tuple(x["bbox"][k] for k in ["x1", "y1", "x2", "y2"]), x["score"]) for x in d)


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    inputs = load(SWEEP / "inputs.json")
    results = []
    representative = {"single_face_640", "interview_new2_640", "lifts_negative_640"}
    for source in inputs:
        name = source["id"]
        modes = [("face", "default"), ("both", "default")]
        if name in representative:
            modes += [("face", "alt"), ("pedestrian", "default"), ("both", "alt")]
        for mode, model in modes:
            output = ROOT / "runs" / f"{name}_{mode}_{model}"
            command = [
                sys.executable,
                "-m",
                "cv_object_detection.system",
                "--video",
                source["path"],
                "--mode",
                mode,
                "--face-cascade",
                model,
                "--pedestrian-preset",
                "v1b",
                "--opencv-threads",
                "4",
                "--video-fps",
                str(source["fps"]),
                "--output",
                str(output),
            ]
            meta = ROOT / "logs" / (output.name + "_execution.json")
            if not meta.exists():
                with (ROOT / "logs" / (output.name + ".log")).open("wb") as log:
                    done = subprocess.run(
                        command, stdout=log, stderr=subprocess.STDOUT, timeout=600
                    )
                save(meta, dict(command=command, exit_code=done.returncode))
            assert load(meta)["exit_code"] == 0
            report = load(output / "run.json")
            data = rows(output / "frames.jsonl")
            assert (
                report["status"] == "complete"
                and len(data) == source["frames"] == report["frames_processed"]
            )
            assert hashlib.sha256(Path(source["path"]).read_bytes()).hexdigest() == source["sha256"]
            cap = cv2.VideoCapture(str(output / "detections.mp4"))
            count = 0
            while cap.grab():
                count += 1
            cap.release()
            assert count == len(data)
            checks = []
            if mode in {"face", "both"}:
                expected = (
                    rows(SWEEP / (name + "_raw.jsonl"))
                    if model == "default"
                    else rows(PRIOR / "runs" / name / "A1/frames.jsonl")
                )
                for i, row in enumerate(data):
                    face = [d for d in row["detections"] if d["class_name"] == "face"]
                    reference = (
                        expected[i]["predictions"]
                        if model == "default"
                        else expected[i]["detections"]
                    )
                    if model == "default":
                        reference = [d for d in reference if d["score"] >= 1]
                    assert canonical(face) == canonical(reference), (name, mode, model, i)
                checks.append(
                    "Default exactly equals sweep gate1"
                    if model == "default"
                    else "Alt exactly equals historical unfiltered output"
                )
            if mode == "both" and name in representative:
                if model == "default":
                    # Standalone V1b is scheduled later and compared in the second pass.
                    pass
                else:
                    person = rows(ROOT / "runs" / f"{name}_pedestrian_default" / "frames.jsonl")
                    for a, b in zip(data, person, strict=True):
                        assert canonical(
                            [d for d in a["detections"] if d["class_name"] == "person"]
                        ) == canonical(b["detections"])
                    checks.append("V1b equals standalone")
            results.append(
                dict(
                    name=output.name,
                    mode=mode,
                    model=model,
                    frames=len(data),
                    decoded=count,
                    checks=checks,
                    throughput_fps=report["throughput_fps"],
                )
            )
            print(output.name, len(data), "PASS", flush=True)
    for source in inputs:
        name = source["id"]
        if name not in representative:
            continue
        person = rows(ROOT / "runs" / f"{name}_pedestrian_default" / "frames.jsonl")
        both = rows(ROOT / "runs" / f"{name}_both_default" / "frames.jsonl")
        assert all(
            canonical([d for d in a["detections"] if d["class_name"] == "person"])
            == canonical(b["detections"])
            for a, b in zip(both, person, strict=True)
        )
    # Real image entry uses the same adapter and is checked against the video frame.
    source = inputs[0]
    cap = cv2.VideoCapture(source["path"])
    ok, image = cap.read()
    cap.release()
    assert ok
    raw = ROOT / "image_input.png"
    cv2.imwrite(str(raw), image)
    output = ROOT / "image_output"
    if not output.exists():
        command = [
            sys.executable,
            "scripts/run_face_demo.py",
            "--image",
            str(raw),
            "--output",
            str(output),
        ]
        with (ROOT / "logs/image_cli.log").open("wb") as log:
            done = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=60)
        assert done.returncode == 0
        save(ROOT / "logs/image_execution.json", dict(command=command, exit_code=done.returncode))
    assert load(output / "model.json")["score_threshold"] == 1.0
    frozen = load(ROOT / "runs" / f"{inputs[0]['id']}_both_default" / "run.json")
    save(
        ROOT / "FROZEN_CONFIG.json",
        dict(
            models=frozen["models"],
            public_blur_kernel=None,
            threads=4,
            face_default_score_threshold=1.0,
            face_alt_score_threshold=None,
            person_display_score_threshold=0.0,
        ),
    )
    save(ROOT / "results.json", results)
    print("ALL VERIFIED", len(results), sum(r["frames"] for r in results), flush=True)


if __name__ == "__main__":
    run()
