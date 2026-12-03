"""Check restoration integrity and independent diagnostic configuration boundaries."""

import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from validate_pedestrian_models import coverage  # noqa: E402
from validate_pedestrian_resources import restore, sha256  # noqa: E402


def test_restore_preserves_conflicting_existing_artifact(tmp_path):
    archive = tmp_path / "processed.zip"
    with zipfile.ZipFile(archive, "w") as package:
        package.writestr("processed/models/weights.npz", b"received-real-file-placeholder")
    extracted = tmp_path / "extracted"
    (extracted / "models").mkdir(parents=True)
    source = extracted / "models/weights.npz"
    source.write_bytes(b"received-real-file-placeholder")
    destination = tmp_path / "destination"
    (destination / "models").mkdir(parents=True)
    previous = destination / "models/weights.npz"
    previous.write_bytes(b"existing-distinct-version")
    manifest = restore(archive, extracted, destination, tmp_path / "run")
    assert previous.read_bytes() == b"existing-distinct-version"
    record = manifest["files"][0]
    assert record["conflict"]
    assert sha256(Path(record["destination"])) == sha256(source)
    assert archive.exists() and source.exists()
    assert sha256(Path(manifest["archive_backup"])) == sha256(archive)


@pytest.mark.parametrize("name", ["processed/../../escape", "/escape", "processed/C:/escape"])
def test_restore_rejects_unsafe_zip_paths(tmp_path, name):
    archive = tmp_path / "processed.zip"
    with zipfile.ZipFile(archive, "w") as package:
        package.writestr(name, b"payload")
    with pytest.raises(ValueError, match="Unsafe ZIP"):
        restore(archive, tmp_path, tmp_path / "destination", tmp_path / "run")


def test_restore_rejects_extracted_file_not_matching_zip(tmp_path):
    archive = tmp_path / "processed.zip"
    with zipfile.ZipFile(archive, "w") as package:
        package.writestr("processed/item", b"original")
    (tmp_path / "item").write_bytes(b"modified")
    with pytest.raises(ValueError, match="differs from archive"):
        restore(archive, tmp_path, tmp_path / "destination", tmp_path / "run")


def test_candidate_coverage_counts_gt_when_no_candidate_exists():
    entry = {
        "objects": [
            {"bbox": [1, 1, 10, 20]},
            {"bbox": [20, 20, 40, 60]},
            {"bbox": [50, 50, 70, 90], "ignore": True},
        ]
    }
    assert coverage(entry, []) == {str(t): [0, 2] for t in (0.1, 0.3, 0.5, 0.7)}
    predictions = [{"bbox": [1, 1, 10, 20], "score": 1.0}]
    assert coverage(entry, predictions)["0.5"] == [1, 2]
