# ruff: noqa: E402
"""Single paired LinearSVC fit; validation-only alpha/threshold selection."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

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
from dataclasses import asdict

import cv2
import imagehash
import numpy as np
from PIL import Image
from sklearn.svm import LinearSVC

from cv_object_detection.core.models import BoundingBox, Detection, GroundTruth, GroundTruthObject
from cv_object_detection.datasets.inria_person import read_inria_image
from cv_object_detection.detection.third_party.pedestrian_features import LinearSVMVerifier
from cv_object_detection.evaluation.pedestrian_metrics import evaluate_full_image_detections
from cv_object_detection.postprocessing.nms import compute_box_iou, weighted_box_cluster_nms


def read(p):
    return json.loads(p.read_text("utf8"))


def save(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf8")


def cache(e):
    return Path(os.environ.get("V6_FEATURE_CACHE", str(R / "cache"))) / (
        e["id"].replace("/", "_") + ".npz"
    )


def mining_review():
    entries = read(R / "dataset.json")["entries"]
    ranked = []
    old = LinearSVMVerifier(
        Path("data/processed/pedestrian_models/inria_stage2_multifeature_svm.npz")
    )
    old.load()
    for e in entries:
        if e["split"] != "hnm_train":
            continue
        with np.load(cache(e)) as z:
            if len(z["X"]) == 0:
                continue
            margins = 0.6 * z["s1"] + 0.4 * old.score_features(z["X"])
            for j, score in enumerate(margins):
                ranked.append(
                    dict(
                        source=e["id"],
                        index=j,
                        cache=str(cache(e)),
                        crop=str(R / "mining_crops" / (e["id"].replace("/", "_") + f"_{j}.png")),
                        old_fused=float(score),
                    )
                )
    ranked.sort(key=lambda x: (-x["old_fused"], x["source"], x["index"]))
    selected = []
    seen = []
    groups = {}
    for x in ranked:
        if groups.get(x["source"], 0) >= 2:
            continue
        im = Image.open(x["crop"]).convert("RGB")
        a = int(str(imagehash.phash(im)), 16)
        b = int(str(imagehash.phash(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT))), 16)
        finger = min(a, b)
        if any((finger ^ y).bit_count() < 8 for y in seen):
            continue
        x["phash"] = hex(finger)
        seen.append(finger)
        selected.append(x)
        groups[x["source"]] = groups.get(x["source"], 0) + 1
        if len(selected) == 700:
            break
    save(
        R / "mined_draft.json",
        dict(
            candidates=len(ranked),
            selected=selected,
            unique_sources=len(groups),
            dedupe="ImageHash pHash64, mirror canonical, pairwise Hamming>=8, max2/source",
            labels="VOC XML no-person candidates; manual crop review pending",
        ),
    )
    for page in range((len(selected) + 49) // 50):
        tiles = []
        for i, x in enumerate(selected[page * 50 : (page + 1) * 50], page * 50):
            im = cv2.imread(x["crop"])
            tile = np.full((170, 100, 3), 240, np.uint8)
            tile[:144, 14:86] = cv2.resize(im, (72, 144))
            cv2.putText(tile, str(i), (3, 163), 0, 0.5, (0, 0, 0), 1)
            tiles.append(tile)
        while len(tiles) % 10:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(
            str(R / f"mining_review_{page:02}.jpg"),
            np.vstack([np.hstack(tiles[i : i + 10]) for i in range(0, len(tiles), 10)]),
        )
    print("mined selected", len(selected), "unique images", len(groups), flush=True)


def load_eval(split):
    result = []
    for e in read(R / "dataset.json")["entries"]:
        if e["split"] != split or e["kind"] != "full":
            continue
        if split == "heldout_test" and e["id"] in {
            x["id"] for x in read(R / "heldout_duplicate_quarantine.json")
        }:
            continue
        im = read_inria_image(Path(e["path"]))
        e = dict(e, width=im.shape[1], height=im.shape[0])
        with np.load(cache(e)) as z:
            result.append((e, {k: z[k].copy() for k in ["X", "boxes", "s1"]}))
    return result


def predictions(e, z, s2, alpha, threshold):
    fused = (1 - alpha) * z["s1"] + alpha * s2
    ds = [
        Detection(
            "person",
            BoundingBox(*box),
            float(s),
            "pedestrian_v4_twostage",
            "hog_multifeature_svm_fusion",
        )
        for box, s in zip(z["boxes"], fused, strict=True)
        if s >= threshold
    ]
    return weighted_box_cluster_nms(ds, iou_threshold=0.45)


def evaluate(dataset, scores, alpha, threshold, name, dump=None):
    gt = []
    pred = []
    for (e, z), s2 in zip(dataset, scores, strict=True):
        # Reuse repository matching/AP protocol; all person annotations including difficult
        # are counted. This is a diagnostic VOC protocol, not official VOC challenge scoring.
        objs = tuple(
            GroundTruthObject(
                "person",
                BoundingBox(**o["bbox"]),
                difficult=o.get("difficult", False),
                truncated=o.get("truncated", False),
            )
            for o in e["gt"]
        )
        gt.append(GroundTruth(e["id"], Path(e["path"]).name, e["width"], e["height"], objs))
        pred.append(predictions(e, z, s2, alpha, threshold))
    result = evaluate_full_image_detections(name, gt, pred, [], warmup_frames=0)
    matched = []
    per_image = []
    for (e, _z), truth, ds in zip(dataset, gt, pred, strict=True):
        used = set()
        tp = 0
        for d in sorted(ds, key=lambda x: -x.score):
            pairs = [
                (compute_box_iou(d.bbox, o.bbox), i)
                for i, o in enumerate(truth.objects)
                if i not in used
            ]
            if pairs:
                overlap, j = max(pairs)
                if overlap >= 0.5:
                    matched.append(overlap)
                    used.add(j)
                    tp += 1
        per_image.append(
            dict(
                id=e["id"],
                tp=tp,
                fp=len(ds) - tp,
                fn=len(truth.objects) - tp,
                predictions=[asdict(d) for d in ds],
            )
        )
    if dump is not None:
        save(dump, per_image)
    return dict(
        matched_mean_iou=float(np.mean(matched)) if matched else None,
        images=result.num_images,
        gt=result.total_ground_truths,
        AP50=result.ap_50,
        point=asdict(result.default_point),
        predictions=sum(len(x) for x in pred),
    )


def train(name):
    entries = read(R / "dataset.json")["entries"]
    xx = []
    yy = []
    source = []
    for e in entries:
        if e["split"] != "train":
            continue
        with np.load(cache(e)) as z:
            mask = z["y"] >= 0
            xx.append(z["X"][mask])
            yy.append(z["y"][mask])
            source.append(e["id"])
    base = np.vstack(xx)
    labels = np.concatenate(yy)
    base_sha = hashlib.sha256(base.tobytes() + labels.tobytes()).hexdigest()
    base_counts = dict(positive=int(labels.sum()), negative=int(len(labels) - labels.sum()))
    if name == "V6b":
        review = read(R / "mined_approved.json")
        records = review["selected"]
        assert 500 <= len(records) <= 1000
        extra = []
        for x in records:
            with np.load(Path(x["cache"])) as z:
                extra.append(z["X"][x["index"]])
        base = np.vstack([base, extra])
        labels = np.r_[labels, np.zeros(len(extra), np.int8)]
    mean = base.mean(axis=0).astype(np.float32)
    std = np.maximum(base.std(axis=0), 1e-6).astype(np.float32)
    X = (base - mean) / std
    start = time.perf_counter()
    model = LinearSVC(C=0.001, dual="auto", max_iter=10000, random_state=20261203)
    with warnings.catch_warnings(record=True) as ws:
        model.fit(X, labels)
    out = R / "models" / name
    out.mkdir(parents=True, exist_ok=False)
    w = model.coef_[0].astype(np.float32)
    b = np.float32(model.intercept_[0])
    val = load_eval("validation")
    scores = [((z["X"] - mean) / std) @ w + b for e, z in val]
    grid = []
    for alpha in [0, 0.25, 0.4, 0.65, 0.8, 1]:
        for threshold in [0, 0.1, 0.2, 0.4, 0.8, 1.2]:
            result = evaluate(val, scores, alpha, threshold, name)
            grid.append(dict(alpha=alpha, threshold=threshold, **result))
    best = max(grid, key=lambda x: (x["point"]["f1_score"], x["point"]["recall"], -x["threshold"]))
    np.savez(
        out / "stage2.npz",
        weights=w,
        bias=b,
        feature_mean=mean,
        feature_std=std,
        recommended_alpha=np.float32(best["alpha"]),
        recommended_threshold=np.float32(best["threshold"]),
        best_c=np.float32(0.001),
        feature_dim=np.int32(6676),
    )
    save(out / "validation_grid.json", grid)
    save(
        out / "training.json",
        dict(
            model=name,
            base_feature_sha256=base_sha,
            base_counts=base_counts,
            total_samples=len(labels),
            C=0.001,
            seed=20261203,
            solver="sklearn LinearSVC dual=auto",
            iterations=model.n_iter_,
            warnings=[str(x.message) for x in ws],
            fit_and_validation_seconds=time.perf_counter() - start,
            selection=best,
            standardization="TRAIN ONLY, per model; no refit on validation",
            source_ids=source,
        ),
    )
    print(
        name,
        "TRAINED",
        len(labels),
        "selected",
        best["alpha"],
        best["threshold"],
        "validation F1",
        best["point"]["f1_score"],
        flush=True,
    )


def eval_all():
    out = []
    for split in ["validation", "legacy_test", "heldout_test"]:
        dataset = load_eval(split)
        for name in ["V4", "V6a", "V6b"]:
            p = (
                Path("data/processed/pedestrian_models/inria_stage2_multifeature_svm.npz")
                if name == "V4"
                else R / "models" / name / "stage2.npz"
            )
            v = LinearSVMVerifier(p)
            v.load()
            with np.load(p) as z:
                alpha = float(z["recommended_alpha"])
                threshold = 0 if name == "V4" else float(z["recommended_threshold"])
            scores = [v.score_features(z["X"]) if len(z["X"]) else np.empty(0) for e, z in dataset]
            metrics = evaluate(
                dataset,
                scores,
                alpha,
                threshold,
                name,
                dump=R / "predictions" / split / (name + ".json"),
            )
            out.append(dict(split=split, model=name, alpha=alpha, threshold=threshold, **metrics))
            print(split, name, metrics["point"], flush=True)
    save(R / "evaluation.json", out)
    # Fixed V6a operating point for diagnostic attribution only; not a new selected model.
    paired = []
    a = read(R / "models/V6a/training.json")["selection"]
    for split in ["validation", "legacy_test", "heldout_test"]:
        dataset = load_eval(split)
        for name in ["V6a", "V6b"]:
            v = LinearSVMVerifier(R / "models" / name / "stage2.npz")
            v.load()
            scores = [v.score_features(z["X"]) if len(z["X"]) else np.empty(0) for e, z in dataset]
            paired.append(
                dict(
                    split=split,
                    model=name,
                    alpha=a["alpha"],
                    threshold=a["threshold"],
                    **evaluate(dataset, scores, a["alpha"], a["threshold"], name),
                )
            )
    save(R / "fixed_operating_point.json", paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["mine", "V6a", "V6b", "evaluate"])
    a = p.parse_args()
    if a.phase == "mine":
        mining_review()
    elif a.phase == "evaluate":
        eval_all()
    else:
        train(a.phase)
