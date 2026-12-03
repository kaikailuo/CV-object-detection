# ruff: noqa: E402
"""Opt-in online/replay temporal experiment; no production default changes."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

P = argparse.ArgumentParser()
P.add_argument("--runtime", type=Path, required=True)
P.add_argument("--video", type=Path)
P.add_argument("--replay", type=Path)
P.add_argument("--output", type=Path, required=True)
P.add_argument("--profile", choices=["A1", "A2", "A3"], default="A1")
P.add_argument("--suite", action="store_true")
args = P.parse_args()
sys.path.insert(0, str(args.runtime.resolve()))
sys.path.append(
    str(
        Path("data/processed/algorithm_diagnosis/20261202_diagnosis_01/plot_dependencies").resolve()
    )
)
import cv2
import numpy as np
from temporal_stability import PROFILES, TemporalStabilizer

from cv_object_detection.system import build_detection_system
from cv_object_detection.visualization.presentation import draw_presentation

cv2.setNumThreads(4)


def save(p, d):
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if args.suite:
    from concurrent.futures import ThreadPoolExecutor

    base = Path("data/processed")
    scenes = [
        (
            "room",
            base / "joint_real_acceptance/20261203_real_01/inputs/user_640.mp4",
            base / "joint_real_acceptance/20261203_real_01/runs/user_640/frames.jsonl",
        ),
        (
            "street",
            base / "parallel_e2e/20261203_video_01/inputs/walking_pedestrians.mp4",
            base / "parallel_e2e/20261203_video_01/runs/walking_pedestrians_both/frames.jsonl",
        ),
        (
            "multi",
            base / "multiface_video/20261203_video_01/inputs/indoor_group_a.mp4",
            base / "multiface_video/20261203_video_01/runs/indoor_group_a/frames.jsonl",
        ),
        (
            "negative",
            base / "parallel_e2e/20261203_video_01/inputs/negative_background.mp4",
            base / "parallel_e2e/20261203_video_01/runs/negative_background_both/frames.jsonl",
        ),
    ]
    args.output.mkdir(exist_ok=True)

    def job(x):
        name, v, p = x
        cmd = [
            sys.executable,
            __file__,
            "--runtime",
            str(args.runtime),
            "--video",
            str(v),
            "--replay",
            str(p),
            "--output",
            str(args.output / name),
        ]
        with (args.output / (name + ".log")).open("wb") as log:
            r = subprocess.run(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(
                    os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
                ),
            )
        assert r.returncode == 0, name
        print(name, "complete", flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(job, scenes))
    save(
        args.output / "sources.json",
        [
            dict(
                scene=n,
                video=str(v),
                raw=str(p),
                video_sha256=hashlib.sha256(v.read_bytes()).hexdigest(),
                raw_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            )
            for n, v, p in scenes
        ],
    )
    sys.exit()
assert not args.output.exists()
args.output.mkdir(parents=True)
cap = cv2.VideoCapture(str(args.video))
assert cap.isOpened()
fps = cap.get(5)
w, h = int(cap.get(3)), int(cap.get(4))
profiles = ["A0", "A1", "A2", "A3"] if args.replay else [args.profile]
trackers = {p: TemporalStabilizer(p) for p in profiles if p != "A0"}
data = [json.loads(s) for s in args.replay.read_text().splitlines()] if args.replay else None
manager = post = None
if data is None:
    manager, post, models = build_detection_system("both", pedestrian_preset="v1b")
    manager.load()
writers = {
    p: cv2.VideoWriter(
        str(args.output / (p + ".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )
    for p in profiles
}
quad = (
    cv2.VideoWriter(
        str(args.output / "comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 780)
    )
    if data is not None
    else None
)
assert all(x.isOpened() for x in writers.values())
records = (args.output / "frames.jsonl").open("w", encoding="utf8")
i = 0
previous = None
smooth = None
alltimings = []
totals = {p: dict(boxes=0, predicted=0, births=0, jitter_proxy=[]) for p in profiles}
histories = {p: {} for p in profiles}
cuts = []
t0 = time.perf_counter()
try:
    while True:
        start = time.perf_counter()
        ok, im = cap.read()
        if not ok:
            break
        detection_start = time.perf_counter()
        if data is None:
            from cv_object_detection.core.models import FramePacket

            packet = FramePacket(i, i / fps, im, str(args.video))
            raw = [asdict(d) for d in post.process(manager.detect(im, im)[0], packet)]
        else:
            raw = data[i]["detections"]
        detect_time = time.perf_counter() - detection_start
        thumb = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 36))
        cut = previous is not None and float(np.abs(thumb.astype(float) - previous).mean()) > 55
        previous = thumb.astype(float)
        if cut:
            cuts.append(i)
        outputs = {}
        timings = {}
        tiles = []
        for p in profiles:
            t = time.perf_counter()
            ds = raw if p == "A0" else trackers[p].update(raw, i, w, h, cut=cut)
            timings[p] = time.perf_counter() - t
            outputs[p] = ds
            totals[p]["boxes"] += len(ds)
            totals[p]["predicted"] += sum(x.get("predicted", False) for x in ds)
            for d in ds:
                if "track_id" not in d:
                    continue
                k = (d["class_name"], d["track_id"])
                b = d["bbox"]
                c = np.array([(b["x1"] + b["x2"]) / 2, (b["y1"] + b["y2"]) / 2])
                past = histories[p].get(k, [])
                if not past:
                    totals[p]["births"] += 1
                if len(past) >= 2 and past[-1][0] == i - 1 and past[-2][0] == i - 2:
                    totals[p]["jitter_proxy"].append(
                        float(np.linalg.norm(c - 2 * past[-1][1] + past[-2][1]))
                    )
                histories[p][k] = (past + [(i, c)])[-2:]
            t = time.perf_counter()
            display = draw_presentation(
                im, ds, smooth, metric_label="replay" if data else "process"
            )
            writers[p].write(display)
            if quad:
                tile = np.zeros((390, 640, 3), np.uint8)
                tile[30:] = cv2.resize(display, (640, 360))
                cv2.putText(tile, p + f" frame {i}", (6, 22), 0, 0.6, (255, 255, 255), 1)
                tiles.append(tile)
            timings[p + "_render_write"] = time.perf_counter() - t
        if quad:
            quad.write(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
        elapsed = time.perf_counter() - start
        alltimings.append(elapsed)
        smooth = 1 / elapsed if smooth is None else 0.9 * smooth + 0.1 / elapsed
        records.write(
            json.dumps(
                dict(
                    frame_index=i,
                    raw=raw,
                    outputs=outputs,
                    scene_cut=cut,
                    tracking_seconds=timings,
                    detection_seconds=detect_time,
                    total_seconds=elapsed,
                )
            )
            + "\n"
        )
        if i in {0, 100, 200}:
            cv2.imwrite(
                str(args.output / f"comparison_{i}.jpg"),
                np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]) if quad else display,
            )
        i += 1
finally:
    cap.release()
    records.close()
    for v in writers.values():
        v.release()
    if quad:
        quad.release()
    if manager:
        manager.release()
wall = time.perf_counter() - t0
if data is not None:
    assert i == len(data)
for path in args.output.glob("*.mp4"):
    c = cv2.VideoCapture(str(path))
    n = 0
    while c.grab():
        n += 1
    c.release()
    assert n == i, path
for p in totals:
    vals = totals[p].pop("jitter_proxy")
    totals[p]["center_second_difference_px_mean"] = float(np.mean(vals)) if vals else None
save(
    args.output / "summary.json",
    dict(
        frames=i,
        wall_seconds=wall,
        loop_fps=i / wall,
        p95_ms=float(np.percentile(alltimings, 95) * 1000),
        profiles=PROFILES,
        counts=totals,
        scene_cuts=cuts,
        mode="replay including four renders+quad, excludes detection"
        if data
        else "online full loop",
        models=None if data else models,
    ),
)
