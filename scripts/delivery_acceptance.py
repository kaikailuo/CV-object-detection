"""Delivery evidence runner using the production module entry point.

Large artifacts stay in data/processed. Existing completed runs are verified on resume.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import traceback
import types
import zipfile
from pathlib import Path

import cv2
import numpy as np

import cv_object_detection.detection.third_party.hog_svm_pedestrian as hog_module
import cv_object_detection.postprocessing.nms as nms_module
from cv_object_detection.core.models import FramePacket
from cv_object_detection.detection.pedestrian_presets import build_preset_detector_and_postprocessor

ROOT = Path("data/processed/delivery_acceptance/20261203_delivery_01")
PRIOR = Path("data/processed/algorithm_validation/20261203_validation_01")
MODES = {
    "face_default": ("face", "default"),
    "face_alt": ("face", "alt"),
    "pedestrian": ("pedestrian", "default"),
    "both_default": ("both", "default"),
    "both_alt": ("both", "alt"),
}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def regression():
    """Replay exact archived images with pre-fix and fixed aggregation."""
    archive = zipfile.ZipFile("review_package.zip") if Path("review_package.zip").exists() else None
    cases_path = ROOT / "regression_inputs/cases.json"
    cases = (
        json.loads(archive.read("review_package/boundary/EXCEPTIONS_9.json"))
        if archive
        else load(cases_path)
    )
    save(cases_path, cases)
    before_path = ROOT / "source_before/nms.py"
    if not before_path.exists():
        before_path.parent.mkdir(exist_ok=True)
        before_path.write_bytes(
            subprocess.check_output(
                ["git", "show", "14b22c8:src/cv_object_detection/postprocessing/nms.py"]
            )
        )
    code = before_path.read_text("utf8")
    old_module = types.ModuleType("delivery_pre_fix_nms")
    exec(compile(code, "<git HEAD nms.py>", "exec"), old_module.__dict__)
    fixed = nms_module.weighted_box_cluster_nms
    results = []
    cv2.setNumThreads(1)
    try:
        for label, implementation in [
            ("before", old_module.weighted_box_cluster_nms),
            ("after", fixed),
        ]:
            hog_module.weighted_box_cluster_nms = implementation
            nms_module.weighted_box_cluster_nms = implementation
            for case in cases:
                path = ROOT / "regression_inputs" / Path(case["input"]).name
                raw = (
                    archive.read("review_package/" + case["input"])
                    if archive
                    else path.read_bytes()
                )
                assert hashlib.sha256(raw).hexdigest() == case["input_sha256"]
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(raw)
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                preset = {"V3": "hnm_single_stage", "V4": "two_stage_best"}[case["variant"]]
                detector, policy = build_preset_detector_and_postprocessor(
                    preset, Path("data/processed/pedestrian_models")
                )
                record = dict(phase=label, number=case["number"], id=case["id"], preset=preset)
                try:
                    detector.load()
                    detections = detector.detect(image)
                    outputs = policy.process(detections, FramePacket(0, 0, image, str(path)))
                    for det in outputs:
                        det.bbox.validate_bounds(image.shape[1], image.shape[0])
                    record.update(status="PASS", output_count=len(outputs))
                except ValueError:
                    record.update(status="FAIL", traceback=traceback.format_exc())
                finally:
                    detector.release()
                results.append(record)
                print(label, case["number"], record["status"], flush=True)
    finally:
        hog_module.weighted_box_cluster_nms = fixed
        nms_module.weighted_box_cluster_nms = fixed
    save(ROOT / "regression.json", results)
    assert all(r["status"] == "FAIL" for r in results if r["phase"] == "before")
    assert all(r["status"] == "PASS" for r in results if r["phase"] == "after")


def prepare():
    inputs = ROOT / "inputs"
    inputs.mkdir(exist_ok=True)
    records = []
    sources = [
        ("near_face", PRIOR / "face_e2e/inputs/single_face_640.mp4", 150),
        ("multiple", PRIOR / "face_e2e/inputs/interview_new2_640.mp4", 150),
        ("street", PRIOR / "pedestrian_diagnosis/inputs/shibuya_approach.mp4", 150),
        ("negative", PRIOR / "face_e2e/inputs/lifts_negative_640.mp4", 150),
        ("long", PRIOR / "face_e2e/inputs/single_face_long_640.mp4", None),
    ]
    # Resolve the pedestrian input from its frozen manifest, retaining provenance.
    if not sources[2][1].exists():
        video = load(PRIOR / "pedestrian_diagnosis/video_inputs.json")
        entries = video if isinstance(video, list) else video["entries"]
        entry = next(e for e in entries if e["id"] == "shibuya_approach")
        sources[2] = ("street", Path(entry["path"]), 150)
    for name, source, limit in sources:
        destination = inputs / (name + ".mp4")
        if limit is None:
            if not destination.exists():
                shutil.copy2(source, destination)
        elif not destination.exists():
            cap = cv2.VideoCapture(str(source))
            fps = cap.get(cv2.CAP_PROP_FPS)
            writer = cv2.VideoWriter(
                str(destination),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (int(cap.get(3)), int(cap.get(4))),
            )
            assert cap.isOpened() and writer.isOpened()
            try:
                for _ in range(limit):
                    ok, image = cap.read()
                    if not ok:
                        break
                    writer.write(image)
            finally:
                cap.release()
                writer.release()
        cap = cv2.VideoCapture(str(destination))
        records.append(
            dict(
                id=name,
                path=str(destination),
                sha256=sha(destination),
                source=str(source),
                source_sha256=sha(source),
                fps=cap.get(5),
                frames=int(cap.get(7)),
                width=int(cap.get(3)),
                height=int(cap.get(4)),
                scope="existing-source functional acceptance; no independent video GT",
            )
        )
        cap.release()
    # Independent static images are preserved as a labelled image sequence.
    selection = load(ROOT / "independent/selection.json")
    dest = inputs / "independent.mp4"
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), 5, (640, 480))
    assert writer.isOpened()
    try:
        for e in selection["entries"]:
            image = cv2.imread(e["path"])
            h, w = image.shape[:2]
            scale = min(640 / w, 480 / h)
            rw, rh = round(w * scale), round(h * scale)
            x, y = (640 - rw) // 2, (480 - rh) // 2
            frame = np.zeros((480, 640, 3), np.uint8)
            frame[y : y + rh, x : x + rw] = cv2.resize(image, (rw, rh))
            writer.write(frame)
            e["transform"] = [rw / w, rh / h, x, y]
    finally:
        writer.release()
    save(ROOT / "independent/selection.json", selection)
    records.append(
        dict(
            id="independent",
            path=str(dest),
            sha256=sha(dest),
            fps=5,
            frames=len(selection["entries"]),
            width=640,
            height=480,
            scope="independent static images, one image per frame; not motion evidence",
        )
    )
    save(ROOT / "inputs.json", records)
    for source in [
        PRIOR / "face_e2e/DATA_SOURCES.json",
        PRIOR / "pedestrian_diagnosis/VIDEO_SOURCES.json",
    ]:
        shutil.copy2(source, ROOT / source.name)


def run_one(name, mode, source, extra=()):
    output = ROOT / "runs" / name
    command = [
        sys.executable,
        "-m",
        "cv_object_detection.system",
        "--mode",
        mode[0],
        "--face-cascade",
        mode[1],
        "--pedestrian-preset",
        "v1b",
        "--opencv-threads",
        "4",
        "--video-fps",
        str(source["fps"]),
        "--video",
        source["path"],
        "--output",
        str(output),
        *extra,
    ]
    metadata = ROOT / "logs" / (name + "_execution.json")
    if not metadata.exists():
        with (ROOT / "logs" / (name + ".log")).open("wb") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=600)
        save(metadata, dict(command=command, exit_code=result.returncode))
    meta = load(metadata)
    if meta["command"] != command or sha(Path(source["path"])) != source["sha256"]:
        raise ValueError("Cached command or frozen input changed; use a fresh output directory")
    report = load(output / "run.json") if (output / "run.json").exists() else {}
    if meta["exit_code"]:
        raise RuntimeError(f"Run failed: {name}, see log")
    assert report["status"] == "complete"
    rows = [json.loads(s) for s in (output / "frames.jsonl").read_text().splitlines()]
    assert len(rows) == source["frames"] == report["frames_processed"]
    cap = cv2.VideoCapture(str(output / "detections.mp4"))
    decoded = 0
    while cap.grab():
        decoded += 1
    cap.release()
    assert decoded == len(rows)
    for i, row in enumerate(rows):
        assert row["frame_index"] == i
        for det in row["detections"]:
            box = det["bbox"]
            assert 0 <= box["x1"] < box["x2"] <= row["width"]
            assert 0 <= box["y1"] < box["y2"] <= row["height"]
    timing = {}
    for stage in rows[0]["timings_seconds"]:
        values = np.array([r["timings_seconds"][stage] * 1000 for r in rows])
        timing[stage] = dict(
            mean=float(values.mean()),
            p50=float(np.percentile(values, 50)),
            p95=float(np.percentile(values, 95)),
            p99=float(np.percentile(values, 99)),
        )
    summary = dict(
        name=name,
        source=source["id"],
        mode=mode,
        status="PASS",
        frames=len(rows),
        output_frames=decoded,
        source_fps=source["fps"],
        throughput_fps=report["throughput_fps"],
        stages_ms=timing,
        width=source["width"],
        height=source["height"],
        meets_25fps=report["throughput_fps"] >= 25,
    )
    print(name, round(summary["throughput_fps"], 2), flush=True)
    return summary


def run():
    sources = {s["id"]: s for s in load(ROOT / "inputs.json")}
    results = []
    for name in ("near_face", "multiple", "street", "negative", "independent"):
        for mode, config in MODES.items():
            results.append(run_one(name + "_" + mode, config, sources[name]))
    for repeat in (2, 3):
        for mode, config in MODES.items():
            results.append(run_one(f"street_{mode}_r{repeat}", config, sources["street"]))
    for mode in ("both_default", "both_alt"):
        results.append(run_one("long_" + mode, MODES[mode], sources["long"]))
    save(ROOT / "results.json", results)
    with (ROOT / "performance.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fields = [
            "name",
            "source",
            "frames",
            "output_frames",
            "width",
            "height",
            "throughput_fps",
            "source_fps",
            "meets_25fps",
            "total_p50_ms",
            "total_p95_ms",
            "total_p99_ms",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in results:
            item = {k: row[k] for k in fields if k in row}
            item.update(
                {f"total_{p}_ms": row["stages_ms"]["total"][p] for p in ("p50", "p95", "p99")}
            )
            writer.writerow(item)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("regression", "prepare", "run"))
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    {"regression": regression, "prepare": prepare, "run": run}[args.phase]()
