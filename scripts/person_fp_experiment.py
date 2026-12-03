"""Frozen-model person-only diagnostic runs, preserving cached baselines."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

from cv_object_detection.core.models import FramePacket
from cv_object_detection.detection.pedestrian_presets import build_preset_detector_and_postprocessor
from cv_object_detection.detection.third_party.hog_svm_pedestrian import HogSvmPedestrianDetector

P = argparse.ArgumentParser()
P.add_argument("--scene")
P.add_argument("--version")
a = P.parse_args()
R = Path("data/processed/person_false_positive/20261203_fp_01")
inputs = {
    "room": "data/processed/joint_real_acceptance/20261203_real_01/inputs/user_640.mp4",
    "street": "data/processed/parallel_e2e/20261203_video_01/inputs/walking_pedestrians.mp4",
    "negative": "data/processed/parallel_e2e/20261203_video_01/inputs/negative_background.mp4",
}
versions = {
    "V0": "baseline",
    "V1b": "v1b",
    "V3": "hnm_single_stage",
    "V4": "two_stage_best",
    "V5": "realtime_fast",
    "V1b_group2": "v1b",
}


def save(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf8")


if a.scene is None:
    (R / "runs").mkdir(exist_ok=True)
    (R / "logs").mkdir(exist_ok=True)
    cached = {}
    for s in inputs:
        for v in ["V1b", "V4", "V5"]:
            if v == "V1b":
                p = Path(
                    "data/processed/joint_real_acceptance/20261203_real_01/runs/user_640"
                    if s == "room"
                    else (
                        "data/processed/parallel_e2e/20261203_video_01/runs/"
                        + ("walking_pedestrians" if s == "street" else "negative_background")
                        + "_both"
                    )
                )
            else:
                p = Path(
                    f"data/processed/showcase_comparison/20261203_showcase_01/runs/{s}_{v.lower()}_default"
                )
            if (p / "frames.jsonl").exists():
                cached[s + "_" + v] = str(p / "frames.jsonl")
    for s in inputs:
        for v in versions:
            p = R / "runs" / (s + "_" + v)
            if (p / "run.json").exists():
                cached[s + "_" + v] = str(p / "frames.jsonl")
    jobs = [(s, v) for s in inputs for v in versions if s + "_" + v not in cached]

    def job(j):
        s, v = j
        cmd = [sys.executable, __file__, "--scene", s, "--version", v]
        with (R / "logs" / (s + "_" + v + ".log")).open("wb") as f:
            r = subprocess.run(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                env=dict(
                    os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
                ),
            )
        assert r.returncode == 0, j
        print(s, v, "done", flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(job, jobs))
    save(
        R / "sources.json",
        dict(
            inputs={
                k: dict(path=v, sha256=hashlib.sha256(Path(v).read_bytes()).hexdigest())
                for k, v in inputs.items()
            },
            cached=cached,
            versions=versions,
        ),
    )
    sys.exit()
cv2.setNumThreads(4)
name = a.scene + "_" + a.version
out = R / "runs" / name
if out.exists():
    out = R / "runs" / (name + "_retry1")
assert not out.exists()
out.mkdir()
det, post = build_preset_detector_and_postprocessor(
    versions[a.version], Path("data/processed/pedestrian_models")
)
if a.version == "V1b_group2":
    det = HogSvmPedestrianDetector(replace(det.config, final_threshold=2.0))
det.load()
cap = cv2.VideoCapture(inputs[a.scene])
fps = cap.get(5)
records = (out / "frames.jsonl").open("w")
times = []
i = 0
start = time.perf_counter()
try:
    while True:
        t = time.perf_counter()
        ok, im = cap.read()
        if not ok:
            break
        ds = post.process(det.detect(im), FramePacket(i, i / fps, im, inputs[a.scene]))
        elapsed = time.perf_counter() - t
        times.append(elapsed)
        records.write(
            json.dumps(
                dict(
                    frame_index=i,
                    width=im.shape[1],
                    height=im.shape[0],
                    detections=[asdict(d) for d in ds],
                    seconds=elapsed,
                )
            )
            + "\n"
        )
        i += 1
finally:
    cap.release()
    records.close()
    det.release()
save(
    out / "run.json",
    dict(
        frames=i,
        loop_fps=i / (time.perf_counter() - start),
        p95_ms=float(np.percentile(times, 95) * 1000),
        config=asdict(det.config),
        scope="person detection + postprocessing + decoding + JSON, parallel; excludes rendering",
        source=inputs[a.scene],
    ),
)
