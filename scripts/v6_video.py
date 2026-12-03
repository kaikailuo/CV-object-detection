# ruff: noqa: E402
"""Frozen stage-one, three second-stage models: shared-candidate video and real loop bench."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

R = Path(os.environ.get("V6_RUN_DIR", "data/processed/v4_hnm/20261203_train_01"))
sys.path.insert(0, str(Path("data/processed/v4_hnm/20261203_rebuild_01/ml_runtime").resolve()))
sys.path.append(
    str(Path("data/processed/temporal_validation/20261203_temporal_01/runtime").resolve())
)
sys.path.append(
    str(
        Path("data/processed/algorithm_diagnosis/20261202_diagnosis_01/plot_dependencies").resolve()
    )
)
from temporal_stability import TemporalStabilizer
from v6_candidates import V6CandidateCapture
from v6_fit import predictions

from cv_object_detection.core.models import FramePacket
from cv_object_detection.detection.pedestrian_presets import build_preset_detector_and_postprocessor
from cv_object_detection.detection.third_party.hog_svm_pedestrian import HogSvmPedestrianDetector
from cv_object_detection.detection.third_party.opencv_haar import OpenCVHaarFaceDetector
from cv_object_detection.detection.third_party.pedestrian_features import LinearSVMVerifier
from cv_object_detection.visualization.presentation import draw_presentation

S = Path("data/processed/person_false_positive/20261203_fp_01")
sources = json.loads((S / "sources.json").read_text("utf8"))
predindex = json.loads((S / "prediction_index.json").read_text("utf8"))
NAMES = ["V4", "V6a", "V6b"]


def model_path(name):
    return (
        Path("data/processed/pedestrian_models/inria_stage2_multifeature_svm.npz")
        if name == "V4"
        else R / "models" / name / "stage2.npz"
    )


def params(name):
    p = model_path(name)
    with np.load(p) as z:
        return float(z["recommended_alpha"]), 0 if name == "V4" else float(
            z["recommended_threshold"]
        )


def save(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf8")


def replay(scene):
    out = R / "videos" / scene
    out.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(sources["inputs"][scene]["path"])
    fps = cap.get(5)
    face = [json.loads(s) for s in Path(predindex[scene + "_V1b"]).read_text().splitlines()]
    capture = V6CandidateCapture(Path("data/processed/pedestrian_models"))
    models = {n: LinearSVMVerifier(model_path(n)) for n in NAMES}
    for m in models.values():
        m.load()
    trackers = {n: TemporalStabilizer("A1") for n in NAMES}
    writers = {
        n: cv2.VideoWriter(
            str(out / (n + ".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360)
        )
        for n in NAMES
    }
    grid = cv2.VideoWriter(
        str(out / "comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 780)
    )
    f = (out / "frames.jsonl").open("w", encoding="utf8")
    i = 0
    total = []
    previous = None
    t0 = time.perf_counter()
    counts = {n: 0 for n in NAMES}
    try:
        while True:
            st = time.perf_counter()
            ok, im = cap.read()
            if not ok:
                break
            t = time.perf_counter()
            ds, X = capture.extract(im)
            common = time.perf_counter() - t
            z = dict(
                boxes=np.array([[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in ds]).reshape(
                    -1, 4
                ),
                s1=np.array([d.score for d in ds]),
            )
            rawface = [d for d in face[i]["detections"] if d["class_name"] == "face"]
            thumb = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 36)).astype(float)
            cut = previous is not None and np.abs(thumb - previous).mean() > 55
            previous = thumb
            tiles = []
            outputs = {}
            for name in NAMES:
                t = time.perf_counter()
                s2 = models[name].score_features(X) if len(X) else np.empty(0)
                alpha, gate = params(name)
                raw = [asdict(d) for d in predictions({}, z, s2, alpha, gate)]
                temporal = trackers[name].update(raw + rawface, i, 640, 360, cut=cut)
                vis = draw_presentation(im, temporal)
                writers[name].write(vis)
                elapsed = time.perf_counter() - t
                outputs[name] = dict(
                    raw_person=raw, temporal=temporal, second_stage_tracking_render_seconds=elapsed
                )
                counts[name] += len(raw)
                tile = np.zeros((390, 640, 3), np.uint8)
                tile[30:] = vis
                cv2.putText(tile, name + f" + A1 frame {i}", (6, 22), 0, 0.65, (255, 255, 255), 1)
                tiles.append(tile)
            tile = np.zeros((390, 640, 3), np.uint8)
            tile[30:] = im
            cv2.putText(tile, "Original input", (6, 22), 0, 0.65, (255, 255, 255), 1)
            tiles.append(tile)
            frame = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
            grid.write(frame)
            if i in [0, 100, 200]:
                cv2.imwrite(str(out / f"comparison_{i}.jpg"), frame)
            f.write(
                json.dumps(
                    dict(
                        frame_index=i,
                        raw_face=rawface,
                        outputs=outputs,
                        common_candidate_features_seconds=common,
                        scene_cut=bool(cut),
                    )
                )
                + "\n"
            )
            total.append(time.perf_counter() - st)
            i += 1
    finally:
        f.close()
        cap.release()
        capture.close()
        grid.release()
        for v in writers.values():
            v.release()
    wall = time.perf_counter() - t0
    for p in out.glob("*.mp4"):
        c = cv2.VideoCapture(str(p))
        n = 0
        while c.grab():
            n += 1
        c.release()
        assert n == i
    assert i == len(face)
    save(
        out / "summary.json",
        dict(
            frames=i,
            counts=counts,
            shared_three_models_loop_fps=i / wall,
            p95_ms=float(np.percentile(total, 95) * 1000),
            scope=(
                "shared frozen candidate/feature stage +3 scores/A1/render+4 encodes, cached "
                "same faces; not per-model FPS"
            ),
        ),
    )
    print(scene, counts, flush=True)


def benchmark():
    # Sequential diagnostic benchmark; other experiment jobs must be finished first.
    for name in NAMES:
        out = R / "benchmark" / name
        out.mkdir(parents=True, exist_ok=False)
        base, post = build_preset_detector_and_postprocessor(
            "two_stage_best", Path("data/processed/pedestrian_models")
        )
        alpha, gate = params(name)
        person = HogSvmPedestrianDetector(
            replace(
                base.config,
                stage2_verifier_path=model_path(name),
                stage2_alpha=alpha,
                stage2_min_score=gate,
            )
        )
        face = OpenCVHaarFaceDetector()
        person.load()
        face.load()
        track = TemporalStabilizer("A1")
        cap = cv2.VideoCapture(sources["inputs"]["street"]["path"])
        fps = cap.get(5)
        wr = cv2.VideoWriter(
            str(out / "detections.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360)
        )
        rows = []
        i = 0
        start = time.perf_counter()
        try:
            while i < 100:
                st = time.perf_counter()
                ok, im = cap.read()
                if not ok:
                    break
                decode = time.perf_counter() - st
                t = time.perf_counter()
                ds = post.process(person.detect(im), FramePacket(i, i / fps, im, "street"))
                pd = time.perf_counter() - t
                t = time.perf_counter()
                fd = face.detect(im)
                face_time = time.perf_counter() - t
                t = time.perf_counter()
                raw = [asdict(d) for d in ds + fd]
                tracked = track.update(raw, i, 640, 360)
                tt = time.perf_counter() - t
                t = time.perf_counter()
                wr.write(draw_presentation(im, tracked))
                rw = time.perf_counter() - t
                rows.append(
                    dict(
                        frame=i,
                        decode=decode,
                        person=pd,
                        face=face_time,
                        temporal=tt,
                        render_encode=rw,
                        total=time.perf_counter() - st,
                        raw=raw,
                    )
                )
                i += 1
        finally:
            cap.release()
            wr.release()
            person.release()
            face.release()
        wall = time.perf_counter() - start
        save(out / "timings.json", rows)
        save(
            out / "summary.json",
            dict(
                frames=i,
                loop_fps=i / wall,
                p95_ms=float(np.percentile([x["total"] for x in rows], 95) * 1000),
                opencv_threads=2,
                scope=(
                    "single sequential 100-frame 640x360 street; full loop decode+two "
                    "detectors+post+A1+render+encode; not sustained3-round acceptance"
                ),
            ),
        )
        print("bench", name, round(i / wall, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scene")
    p.add_argument("--bench", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(2)
    if a.bench:
        benchmark()
    elif a.scene:
        replay(a.scene)
    else:

        def job(s):
            with (R / ("video_" + s + ".log")).open("wb") as f:
                r = subprocess.run(
                    [sys.executable, __file__, "--scene", s], stdout=f, stderr=subprocess.STDOUT
                )
            assert r.returncode == 0, s

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(job, ["room", "street", "negative"]))
