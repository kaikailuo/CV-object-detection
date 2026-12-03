"""Freeze independent image selections and traceable reused video diagnostic frames."""

import argparse
import hashlib
import json
import logging
import tarfile
from pathlib import Path

import cv2
import numpy as np

from cv_object_detection.datasets.voc import parse_voc_xml

SEED = 20261202
PREVIOUS = Path("data/processed/e2e_validation/20261202_1745")


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def ranked(values: list[str], salt: str) -> list[str]:
    return sorted(values, key=lambda value: digest(f"{SEED}:{salt}:{value}".encode()))


def save_image(root: Path, relative: str, payload: bytes) -> dict:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    height, width = image.shape[:2]
    return {"image": relative, "sha256": digest(payload), "width": width, "height": height}


def prepare_voc(root: Path) -> list[dict]:
    entries = []
    prefix = "VOCdevkit/VOC2007"
    archive = Path("data/raw/VOCtrainval_06-Nov-2007.tar")
    old = json.loads(Path("data/samples/voc2007/manifest.json").read_text())
    # Exclude all previously extracted images, rather than reusing observed cases as holdout.
    excluded = {e["image_id"] for e in old["images"]}
    with tarfile.open(archive) as package:
        for stage, split, n_pos, n_neg in [("A", "train", 70, 30), ("B", "val", 175, 75)]:
            text = (
                package.extractfile(f"{prefix}/ImageSets/Main/person_{split}.txt").read().decode()
            )
            groups = {label: [] for label in (1, -1)}
            for line in text.splitlines():
                image_id, flag = line.split()
                if int(flag) in groups and image_id not in excluded:
                    groups[int(flag)].append(image_id)
            selection = ranked(groups[1], split + ":positive")[:n_pos]
            selection += ranked(groups[-1], split + ":negative")[:n_neg]
            for image_id in selection:
                xml = package.extractfile(f"{prefix}/Annotations/{image_id}.xml").read()
                payload = package.extractfile(f"{prefix}/JPEGImages/{image_id}.jpg").read()
                gt = parse_voc_xml(xml)
                item = save_image(root, f"images/voc/{image_id}.jpg", payload)
                xml_path = root / f"annotations/voc/{image_id}.xml"
                xml_path.parent.mkdir(parents=True, exist_ok=True)
                xml_path.write_bytes(xml)
                entries.append(
                    {
                        **item,
                        "id": "voc/" + image_id,
                        "task": "pedestrian",
                        "stage": stage,
                        "source": "VOC2007",
                        "source_split": split,
                        "annotation_status": "original_voc_boxes",
                        "annotation_sha256": digest(xml),
                        "objects": [
                            {
                                "bbox": list(vars(o.bbox).values()),
                                "ignore": o.difficult,
                                "truncated": o.truncated,
                                "occluded": o.occluded,
                                "pose": o.pose,
                            }
                            for o in gt.objects
                            if o.class_name == "person"
                        ],
                    }
                )
    return entries


def prepare_fddb(root: Path) -> list[dict]:
    resources = root / "resources"
    if (
        not (resources / "FDDB-folds.tgz").is_file()
        or not (resources / "originalPics.tar.gz").is_file()
    ):
        logging.error("FDDB BLOCKED: original archive/annotations unavailable")
        return []
    annotations = {}
    with tarfile.open(resources / "FDDB-folds.tgz") as package:
        for fold in (1, 2, 3):
            name = next(
                m.name
                for m in package.getmembers()
                if m.name.endswith(f"{fold:02}-ellipseList.txt")
            )
            lines = iter(package.extractfile(name).read().decode().splitlines())
            for image_id in lines:
                count = int(next(lines))
                ellipses = [list(map(float, next(lines).split()))[:5] for _ in range(count)]
                annotations[image_id + ".jpg"] = (fold, ellipses)
    selected = ranked([k for k, (f, _) in annotations.items() if f == 1], "face:A")[:100]
    selected += ranked([k for k, (f, _) in annotations.items() if f in (2, 3)], "face:B")[:240]
    wanted = set(selected)
    entries = []
    # Stream the original archive, writing only selected images; no generic tar extraction.
    with tarfile.open(resources / "originalPics.tar.gz", "r|gz") as package:
        for member in package:
            key = member.name.removeprefix("originalPics/").removeprefix("./")
            if key not in wanted or not member.isfile():
                continue
            payload = package.extractfile(member).read()
            item = save_image(root, f"images/fddb/{key}", payload)
            fold, ellipses = annotations[key]
            entries.append(
                {
                    **item,
                    "id": "fddb/" + key,
                    "task": "face",
                    "stage": "A" if fold == 1 else "B",
                    "source": "FDDB",
                    "fold": fold,
                    "annotation_status": "original_ellipses",
                    "objects": [{"ellipse": e, "ignore": False} for e in ellipses],
                }
            )
            wanted.remove(key)
            if not wanted:
                break
    if wanted:
        raise ValueError(f"Missing FDDB images: {sorted(wanted)[:5]}")
    return entries


def prepare_video_frames(root: Path) -> list[dict]:
    entries = []
    for source in ("single_face", "shibuya", "interview", "walking", "negative"):
        path = PREVIOUS / "inputs" / f"{source}_20s_640.mp4"
        cap = cv2.VideoCapture(str(path))
        try:
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            indices = np.linspace(30, count - 30, 20 if source == "negative" else 6, dtype=int)
            for index in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f"Frame decode failed: {path} {index}")
                payload = cv2.imencode(".png", image)[1].tobytes()
                item = save_image(root, f"images/reused/{source}_{index:05}.png", payload)
                for task in ("face", "pedestrian"):
                    entries.append(
                        {
                            **item,
                            "id": f"reused/{source}/{index}",
                            "task": task,
                            "stage": "A",
                            "source": source,
                            "source_video": path.as_posix(),
                            "frame": int(index),
                            "annotation_status": "review_negative_pending"
                            if source == "negative"
                            else "unlabelled_diagnostic_only",
                            "objects": [],
                        }
                    )
        finally:
            cap.release()
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.output / "DATA_MANIFEST.json").exists():
        parser.error("Manifest already exists; choose a fresh run")
    logging.basicConfig(level=logging.INFO)
    entries = (
        prepare_voc(args.output) + prepare_fddb(args.output) + prepare_video_frames(args.output)
    )
    entries.sort(key=lambda e: (e["task"], e["stage"], e["id"]))
    manifest = {
        "seed": SEED,
        "entries": entries,
        "selection": "SHA256 stable ranking, independent VOC train/val and FDDB fold1/fold2+3",
        "face_protocol": (
            "Original ellipse pixel-mask versus rectangle IoU; no derived GT boxes; "
            "experimental, not official FDDB evaluation"
        ),
        "pedestrian_protocol": "Original VOC person boxes, difficult ignored, truncated retained",
        "reused_video": "diagnosis only; no adjacent-frame independent-generalization claim",
        "stage_b_policy": "Freeze candidates on A; evaluate B once; never retune on B",
        "source_terms": {
            "VOC": "https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/",
            "FDDB": (
                "http://vis-www.cs.umass.edu/fddb/; Jain and Learned-Miller 2010; "
                "original image copyrights retained"
            ),
            "videos": str(PREVIOUS / "DATA_SOURCES.md"),
        },
    }
    (args.output / "DATA_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    logging.info("Frozen %d task-image entries", len(entries))


if __name__ == "__main__":
    main()
