import io
import tarfile

import cv2
import numpy as np
import pytest

from cv_object_detection.datasets.mit_cmu import derived_box, parse_landmarks, prepare_mit_cmu

HTML = """<h1>List of Faces to Detect in Test Set A</h1><pre>
one.gif 3 3 7 3 5 5 3 7 5 7 7 7
</pre><h1>List of Faces to Detect in the Rotated Test Set</h1><pre>
ignored.gif 1 1 2 1 1 2 1 3 2 3 3 3
</pre>"""


def test_parse_subset_and_explicit_derived_coordinates():
    faces = parse_landmarks(HTML)
    assert len(faces) == 1 and faces[0].subset == "A"
    assert list(vars(derived_box(faces[0], 12, 12)).values()) == [1, 1, 9, 9]
    with pytest.raises(ValueError):
        parse_landmarks(HTML.replace("one.gif", "../one.gif"))
    with pytest.raises(ValueError):
        parse_landmarks(HTML.replace("3 3 7 3", "nan 3 7 3"))


def test_selective_preservation_unannotated_images_and_reproducibility(tmp_path):
    annotation = tmp_path / "list.html"
    annotation.write_text(HTML)
    ok, image = cv2.imencode(".png", np.zeros((12, 12, 3), np.uint8))
    assert ok
    archive = tmp_path / "images.tar"
    with tarfile.open(archive, "w") as package:
        for filename in ("test/one.gif", "test/no_target.gif", "rotated/ignored.gif"):
            member = tarfile.TarInfo(filename)
            member.size = len(image)
            package.addfile(member, io.BytesIO(image.tobytes()))
    first = prepare_mit_cmu(archive, annotation, tmp_path / "first")
    second = prepare_mit_cmu(archive, annotation, tmp_path / "second")
    assert first == second and first["image_count"] == 2 and first["face_count"] == 1
    assert first["annotation_status"] == "unreviewed_project_heuristic"
    assert first["images"][0]["faces"] == []
    assert (tmp_path / "first/original/A/one.gif").read_bytes() == image.tobytes()
    with pytest.raises(FileExistsError):
        prepare_mit_cmu(archive, annotation, tmp_path / "first")
