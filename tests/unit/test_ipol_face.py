import json
import subprocess
from pathlib import Path

import pytest

from cv_object_detection.datasets.mit_cmu import sha256
from cv_object_detection.detection.third_party.ipol_face import IPOLFaceDetector


@pytest.mark.parametrize("failure", ["exit", "timeout"])
def test_ipol_subprocess_failure_propagates_and_cleans_working_directory(
    tmp_path, monkeypatch, image, failure
):
    executable = tmp_path / "detect.exe"
    executable.write_bytes(b"test double, never executed")
    (tmp_path / "build.json").write_text(
        json.dumps(
            {
                "binary_sha256": sha256(executable),
                "runtime_dir": str(tmp_path),
            }
        )
    )
    directories = []

    def run(command, **options):
        working = Path(options["cwd"])
        directories.append(working)
        assert (working / "input.png").is_file()
        assert options["env"]["PATH"].startswith(str(tmp_path))
        if failure == "exit":
            raise subprocess.CalledProcessError(1, command)
        raise subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setattr(subprocess, "run", run)
    detector = IPOLFaceDetector(executable)
    detector.load()
    try:
        with pytest.raises((subprocess.CalledProcessError, subprocess.TimeoutExpired)):
            detector.detect(image)
    finally:
        detector.release()
        detector.release()
    assert directories and all(not path.exists() for path in directories)


def test_ipol_rejects_unrecorded_binary(tmp_path):
    executable = tmp_path / "detect.exe"
    executable.write_bytes(b"changed")
    (tmp_path / "build.json").write_text(json.dumps({"binary_sha256": "wrong"}))
    with pytest.raises(ValueError, match="differs"):
        IPOLFaceDetector(executable).load()
