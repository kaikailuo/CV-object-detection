import hashlib
import json
import logging
import tarfile
from collections import Counter
from pathlib import Path

from cv_object_detection.datasets.voc import parse_voc_xml

logger = logging.getLogger(__name__)
TARGET_CLASSES = ("person", "car", "bicycle", "bus", "dog", "cat", "chair", "bottle")
VOC_URL = "https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/"
PREFIX = "VOCdevkit/VOC2007"


def _read_member(archive: tarfile.TarFile, name: str) -> bytes:
    member = archive.getmember(name)
    if not member.isfile():
        raise ValueError(f"Expected regular archive member: {name}")
    stream = archive.extractfile(member)
    if stream is None:
        raise ValueError(f"Cannot read archive member: {name}")
    with stream:
        return stream.read()


def _candidates(archive: tarfile.TarFile, class_name: str) -> list[str]:
    text = _read_member(archive, f"{PREFIX}/ImageSets/Main/{class_name}_trainval.txt")
    ids = []
    for line in text.decode("ascii").splitlines():
        image_id, label = line.split()
        if not (len(image_id) == 6 and image_id.isascii() and image_id.isdigit()):
            raise ValueError(f"Invalid VOC image ID: {image_id}")
        if int(label) not in {-1, 0, 1}:
            raise ValueError(f"Invalid VOC classification label: {label}")
        # 0 means difficult-only, 1 means at least one non-difficult object.
        if int(label) >= 0:
            ids.append(image_id)
    return sorted(set(ids))


def prepare_sample(archive_path: Path, output: Path, *, count: int = 30, seed: int = 2007) -> dict:
    """Round-robin class quotas, stable SHA256 ranking; extract only selected pairs.

    Output must not exist. This deliberately avoids overwriting someone else's sample.
    All eight classes must receive at least one selection, even in synthetic test archives.
    """
    if count < len(TARGET_CLASSES):
        raise ValueError("Count must be at least eight for eight class quotas")
    if output.exists():
        raise FileExistsError(f"Sample output already exists; choose a new directory: {output}")
    with archive_path.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    with tarfile.open(archive_path, "r:") as archive:
        pools = {name: _candidates(archive, name) for name in TARGET_CLASSES}
        if any(not pool for pool in pools.values()):
            raise ValueError("Archive does not contain candidates for all target classes")
        for name, pool in pools.items():
            pool.sort(
                key=lambda image_id: hashlib.sha256(
                    f"{seed}:{name}:{image_id}".encode("ascii")
                ).hexdigest()
            )
        selected: dict[str, str] = {}
        assignments: Counter = Counter()
        while len(selected) < count:
            added = False
            for name in TARGET_CLASSES:
                candidate = next(
                    (image_id for image_id in pools[name] if image_id not in selected), None
                )
                if candidate is not None:
                    selected[candidate] = name
                    assignments[name] += 1
                    added = True
                if len(selected) == count:
                    break
            if not added:
                raise ValueError(f"Not enough distinct candidates for requested count {count}")
        entries = []
        payloads: list[tuple[str, bytes, bytes]] = []
        image_counts: Counter = Counter()
        object_counts: Counter = Counter()
        difficult_counts: Counter = Counter()
        truncated_counts: Counter = Counter()
        for image_id in sorted(selected):
            xml = _read_member(archive, f"{PREFIX}/Annotations/{image_id}.xml")
            gt = parse_voc_xml(xml)
            if gt.filename != f"{image_id}.jpg":
                raise ValueError(f"VOC filename does not match image ID: {image_id}")
            counts = Counter(obj.class_name for obj in gt.objects)
            if selected[image_id] not in counts:
                raise ValueError(f"Class index and annotation disagree for {image_id}")
            jpeg = _read_member(archive, f"{PREFIX}/JPEGImages/{image_id}.jpg")
            image_counts.update(counts.keys())
            object_counts.update(counts)
            difficult_counts.update(obj.class_name for obj in gt.objects if obj.difficult)
            truncated_counts.update(obj.class_name for obj in gt.objects if obj.truncated)
            entries.append(
                {
                    "image_id": image_id,
                    "selected_for": selected[image_id],
                    "image": f"JPEGImages/{image_id}.jpg",
                    "annotation": f"Annotations/{image_id}.xml",
                    "width": gt.width,
                    "height": gt.height,
                    "class_counts": dict(sorted(counts.items())),
                    "image_sha256": hashlib.sha256(jpeg).hexdigest(),
                    "xml_sha256": hashlib.sha256(xml).hexdigest(),
                }
            )
            payloads.append((image_id, jpeg, xml))
    manifest = {
        "schema_version": 1,
        "source": {
            "dataset": "PASCAL VOC 2007",
            "split": "trainval",
            "url": VOC_URL,
            "archive": archive_path.name,
            "archive_sha256": archive_hash,
            "archive_bytes": archive_path.stat().st_size,
        },
        "sampling": {
            "method": "round_robin_class_quota_sha256_v1",
            "seed": seed,
            "requested_count": count,
            "selected_count": len(entries),
            "target_classes": list(TARGET_CLASSES),
            "quota_assignments": dict(assignments),
            "candidate_image_counts": {name: len(pool) for name, pool in pools.items()},
            "includes_difficult_only_candidates": True,
            "preserves_all_xml_objects": True,
            "purpose": "integration smoke sample, not an unbiased evaluation set",
        },
        "distribution": {
            "images_per_class": dict(sorted(image_counts.items())),
            "objects_per_class": dict(sorted(object_counts.items())),
            "difficult_objects_per_class": dict(sorted(difficult_counts.items())),
            "truncated_objects_per_class": dict(sorted(truncated_counts.items())),
        },
        "images": entries,
    }
    # Explicit paths + regular-member reads avoid extractall/path traversal and symlinks.
    (output / "JPEGImages").mkdir(parents=True, exist_ok=False)
    (output / "Annotations").mkdir()
    for image_id, jpeg, xml in payloads:
        (output / "JPEGImages" / f"{image_id}.jpg").write_bytes(jpeg)
        (output / "Annotations" / f"{image_id}.xml").write_bytes(xml)
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("Prepared %d VOC images in %s", len(entries), output)
    return manifest
