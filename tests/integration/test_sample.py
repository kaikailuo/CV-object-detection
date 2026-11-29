import hashlib
import io
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from cv_object_detection.datasets.sampling import PREFIX, TARGET_CLASSES, prepare_sample
from cv_object_detection.datasets.voc import load_voc_xml
from cv_object_detection.visualization.opencv_renderer import read_image


def test_sampling_deterministic_selective_and_lossless(tmp_path, voc_xml):
    archive_path = tmp_path / "synthetic.tar"
    ok, jpeg = cv2.imencode(".jpg", np.zeros((6, 8, 3), dtype=np.uint8))
    assert ok
    with tarfile.open(archive_path, "w") as archive:

        def add(name, payload):
            member = tarfile.TarInfo(f"{PREFIX}/{name}")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))

        # Two images per class; only eight of sixteen pairs should be extracted.
        for index, class_name in enumerate(TARGET_CLASSES):
            ids = [f"{index * 2 + offset:06d}" for offset in (1, 2)]
            add(
                f"ImageSets/Main/{class_name}_trainval.txt",
                "".join(f"{image_id} 1\n" for image_id in ids).encode(),
            )
            for image_id in ids:
                xml = voc_xml.replace(b"000001", image_id.encode()).replace(
                    b"<name>person</name>", f"<name>{class_name}</name>".encode()
                )
                add(f"Annotations/{image_id}.xml", xml)
                add(f"JPEGImages/{image_id}.jpg", jpeg.tobytes())
    first = prepare_sample(archive_path, tmp_path / "first", count=8)
    second = prepare_sample(archive_path, tmp_path / "second", count=8)
    assert first == second
    assert len(list((tmp_path / "first/JPEGImages").glob("*.jpg"))) == 8
    assert len(list((tmp_path / "first/Annotations").glob("*.xml"))) == 8
    assert set(TARGET_CLASSES) <= first["distribution"]["images_per_class"].keys()
    assert first["distribution"]["objects_per_class"]["bird"] == 8
    assert sum(first["sampling"]["quota_assignments"].values()) == 8
    with tarfile.open(archive_path) as archive:
        for entry in first["images"]:
            path = tmp_path / "first" / entry["annotation"]
            assert (
                path.read_bytes() == archive.extractfile(f"{PREFIX}/{entry['annotation']}").read()
            )
            gt = load_voc_xml(path)
            assert len(gt.objects) == 2 and gt.objects[1].difficult
    with pytest.raises(FileExistsError):
        prepare_sample(archive_path, tmp_path / "first", count=8)


@pytest.mark.sample
def test_real_extracted_sample_only():
    sample = Path(__file__).resolve().parents[2] / "data/samples/voc2007"
    if not (sample / "manifest.json").exists():
        pytest.skip("Optional VOC sample not prepared; synthetic tests remain available")
    manifest = json.loads((sample / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["sampling"]["selected_count"] == len(manifest["images"])
    for entry in manifest["images"]:
        gt = load_voc_xml(sample / entry["annotation"])
        image = read_image(sample / entry["image"])
        assert image.shape[:2] == (gt.height, gt.width)
        for kind, hash_key in [("image", "image_sha256"), ("annotation", "xml_sha256")]:
            assert (
                hashlib.sha256((sample / entry[kind]).read_bytes()).hexdigest() == entry[hash_key]
            )
