# ruff: noqa: E402
"""Paired CPU V6a/V6b experiment. No production weights/config overwritten."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse
import hashlib
import json
import tarfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(os.environ.get("V6_RUN_DIR", "data/processed/v4_hnm/20261203_train_01"))
DATA = Path("data/raw/INRIAPerson")
MODELS = Path("data/processed/pedestrian_models")
from v6_protocol import assert_disjoint, source_group, split_group

from cv_object_detection.datasets.inria_person import (
    extract_center_64x128,
    load_inria_cropped_positive_windows,
    load_inria_full_image_split,
    read_inria_image,
)
from cv_object_detection.detection.third_party.pedestrian_features import (
    extract_combined_pedestrian_feature,
)
from cv_object_detection.postprocessing.nms import compute_iou_matrix


def save(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf8")


def read(p):
    return json.loads(p.read_text("utf8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare():
    assert not (ROOT / "dataset.json").exists()
    ROOT.mkdir(exist_ok=True)
    entries = []
    groups = {}
    fingerprints = {}
    collisions = []
    # Conservative exact decoded mirror-aware grouping, then filename source mapping.
    for split in ["Train", "Test"]:
        for sample in load_inria_full_image_split(DATA, split):
            im = read_inria_image(sample.image_path)
            key = sample.image_id
            f = min(
                hashlib.sha256(im.tobytes()).hexdigest(),
                hashlib.sha256(cv2.flip(im, 1).tobytes()).hexdigest(),
            )
            group = fingerprints.setdefault(f, key)
            if group != key:
                collisions.append([key, group])
            groups[key] = group
            entries.append(
                dict(
                    id=key,
                    path=str(sample.image_path),
                    group=group,
                    split=split_group(group) if split == "Train" else "legacy_test",
                    kind="full",
                    gt=[asdict(o) for o in sample.ground_truth.objects],
                    sha256=sha(sample.image_path),
                )
            )
    stems = {Path(x["path"]).stem for x in entries if x["id"].startswith("Train/pos/")}
    mirror_pairs = 0
    crops = []
    hashes = {}
    for p in load_inria_cropped_positive_windows(DATA, "Train"):
        origin = source_group(p.stem, stems)
        group = groups["Train/pos/" + origin]
        im = read_inria_image(p)
        raw = hashlib.sha256(im.tobytes()).hexdigest()
        flip = hashlib.sha256(cv2.flip(im, 1).tobytes()).hexdigest()
        if flip in hashes:
            mirror_pairs += 1
        hashes[raw] = p.name
        crops.append(
            dict(
                id="crop/" + p.stem,
                path=str(p),
                group=group,
                split=split_group(group),
                kind="crop",
                gt=[],
                sha256=sha(p),
                source="Train/pos/" + origin,
            )
        )
    # Do not split exact/mirrored original images or their generated crops across groups.
    assert_disjoint(entries + crops)
    save(
        ROOT / "inria_group_audit.json",
        dict(
            mirror_pairs=mirror_pairs,
            crop_count=len(crops),
            source_image_groups=len(stems),
            decoded_full_image_collisions=collisions,
            limits=(
                "Filename/annotation linkage and exact mirror duplicates checked. Unknown "
                "semantic scene/person identity across distinct images is not certified."
            ),
        ),
    )
    excluded = set()
    for base in [Path("data"), Path("processed")]:
        for p in base.rglob("*.jpg"):
            if ROOT in p.parents:
                continue
            if len(p.stem) == 6 and p.stem.isdigit():
                excluded.add(p.stem)
    for p in Path("data").rglob("*.json"):
        if (
            ROOT in p.parents
            or p.stat().st_size > 10000000
            or not any(k in p.name.lower() for k in ["manifest", "selection", "annotation"])
        ):
            continue
        import re

        excluded.update(
            re.findall(r'(?<!\d)(\d{6})(?:\.jpg|\.xml|["\'])', p.read_text("utf8", errors="ignore"))
        )
    voc = []
    original_hashes = {e["sha256"] for e in entries}
    with tarfile.open("data/raw/VOCtrainval_06-Nov-2007.tar") as t:
        members = {m.name: m for m in t.getmembers()}
        sets = {}
        for split in ["train", "val"]:
            name = next(n for n in members if n.endswith("/ImageSets/Main/" + split + ".txt"))
            sets[split] = t.extractfile(name).read().decode().split()
        for split, limit in [("train", 700), ("val", 160)]:
            ids = sorted(
                sets[split], key=lambda s: hashlib.sha256(("v6-source:" + s).encode()).digest()
            )
            selected = []
            positive = negative = 0
            for id in ids:
                if id in excluded:
                    continue
                an = next(n for n in members if n.endswith("/Annotations/" + id + ".xml"))
                rawxml = t.extractfile(an).read()
                x = ET.fromstring(rawxml)
                objects = []
                for o in x.findall("object"):
                    if o.findtext("name") != "person":
                        continue
                    b = o.find("bndbox")
                    coords = [float(b.findtext(k)) for k in ["xmin", "ymin", "xmax", "ymax"]]
                    coords[0] -= 1
                    coords[1] -= 1
                    objects.append(
                        dict(
                            bbox=dict(zip(["x1", "y1", "x2", "y2"], coords, strict=True)),
                            difficult=o.findtext("difficult") == "1",
                            truncated=o.findtext("truncated") == "1",
                        )
                    )
                if split == "train" and objects:
                    continue
                if split == "val" and (
                    (objects and positive >= 100) or (not objects and negative >= 60)
                ):
                    continue
                name = an.replace("/Annotations/", "/JPEGImages/").replace(".xml", ".jpg")
                b = t.extractfile(name).read()
                digest = hashlib.sha256(b).hexdigest()
                if digest in original_hashes:
                    continue
                p = ROOT / "voc" / split / (id + ".jpg")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b)
                p.with_suffix(".xml").write_bytes(rawxml)
                record = dict(
                    id="voc/" + id,
                    path=str(p),
                    group="voc/" + id,
                    split="hnm_train" if split == "train" else "heldout_test",
                    kind="full",
                    gt=objects,
                    sha256=digest,
                )
                selected.append(record)
                positive += bool(objects)
                negative += not bool(objects)
                if len(selected) >= limit:
                    break
            voc += selected
    assert_disjoint(entries + crops + voc)
    save(
        ROOT / "dataset.json",
        dict(
            entries=entries + crops + voc,
            excluded_historical_voc_ids=sorted(excluded),
            rule=(
                "Frozen before inference; no-person VOC train HNM source; untouched-ID VOC "
                "val heldout; INRIA Test legacy regression only. No source image used across "
                "splits."
            ),
        ),
    )
    save(ROOT / "frozen_resources.json", {str(p): sha(p) for p in MODELS.glob("*.npz")})
    print("prepared", len(entries), len(crops), len(voc), flush=True)


CAPTURE = None


def init_worker():
    global CAPTURE
    cv2.setNumThreads(2)
    from v6_candidates import V6CandidateCapture

    CAPTURE = V6CandidateCapture(MODELS)


def extract_one(e):
    p = ROOT / "cache" / (e["id"].replace("/", "_") + ".npz")
    if p.exists():
        return
    im = read_inria_image(Path(e["path"]))
    if e["kind"] == "crop":
        X = extract_combined_pedestrian_feature(extract_center_64x128(im))[None]
        boxes = np.empty((0, 4))
        s1 = np.empty(0)
        y = np.ones(1, np.int8)
        random = np.zeros(1, bool)
    else:
        candidates, X = CAPTURE.extract(im)
        X = X.reshape(-1, 6676)
        boxes = np.asarray(
            [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in candidates], np.float64
        ).reshape(-1, 4)
        s1 = np.asarray([d.score for d in candidates])
        gt = np.asarray(
            [[o["bbox"][k] for k in ["x1", "y1", "x2", "y2"]] for o in e["gt"]], np.float64
        ).reshape(-1, 4)
        overlap = compute_iou_matrix(boxes, gt).max(axis=1) if len(gt) else np.zeros(len(boxes))
        y = np.where(overlap >= 0.5, 1, np.where(overlap < 0.08, 0, -1)).astype(np.int8)
        random = np.zeros(len(y), bool)
        # Random supplementation is TRAIN ONLY, derived from source-hash RNG.
        if e["split"] == "train" and not e["gt"]:
            rng = np.random.default_rng(int(e["sha256"][:8], 16))
            extra = []
            h, w = im.shape[:2]
            if w >= 64 and h >= 128:
                for _ in range(3):
                    ch = int(rng.integers(128, min(h, w * 2) + 1))
                    cw = min(w, ch // 2)
                    x = int(rng.integers(0, w - cw + 1))
                    yy = int(rng.integers(0, h - ch + 1))
                    roi = cv2.resize(im[yy : yy + ch, x : x + cw], (64, 128))
                    extra.append(extract_combined_pedestrian_feature(roi))
            if extra:
                X = np.vstack([X, extra])
                y = np.r_[y, np.zeros(len(extra), np.int8)]
                random = np.r_[random, np.ones(len(extra), bool)]
        # Only new HNM candidates judged false positives by OLD second stage are eligible.
        if e["split"] == "hnm_train":
            verifier = CAPTURE.detector._stage2_verifier
            s2 = verifier.score_features(X) if len(X) else np.empty(0)
            old = 0.6 * s1 + 0.4 * s2
            order = np.argsort(-old)
            keep = [int(j) for j in order if old[j] >= 0][:3]
            X = X[keep]
            boxes = boxes[keep]
            s1 = s1[keep]
            y = y[keep]
            random = random[keep]
            crops = ROOT / "mining_crops"
            crops.mkdir(exist_ok=True)
            for out, j in enumerate(keep):
                cv2.imwrite(
                    str(crops / (e["id"].replace("/", "_") + f"_{out}.png")), CAPTURE.rois[j]
                )
    np.savez_compressed(p, X=X, y=y, boxes=boxes, s1=s1, random=random)
    return e["id"]


def extract():
    (ROOT / "cache").mkdir(exist_ok=True)
    data = read(ROOT / "dataset.json")["entries"]
    with ProcessPoolExecutor(max_workers=4, initializer=init_worker) as pool:
        for i, _ in enumerate(pool.map(extract_one, data, chunksize=4)):
            if i % 100 == 0:
                print("features", i, "/", len(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["prepare", "extract"])
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    else:
        extract()
