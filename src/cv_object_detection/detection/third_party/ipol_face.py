"""Subprocess adapter for instrumented Wang IPOL 2014 code, not a reimplementation."""

import hashlib
import json
import os
import subprocess
import tempfile
from math import isfinite
from pathlib import Path

from cv_object_detection.core.models import BoundingBox, Detection, Image, validate_image
from cv_object_detection.visualization.opencv_renderer import write_image


def parse_ipol_boxes(output: str, width: int, height: int, mode: int) -> list[Detection]:
    detections = []
    for line in output.splitlines():
        if not line.startswith("IPOL_BOX "):
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError("Malformed IPOL bridge output")
        pp_mode, x, y, side = map(int, fields[1:])
        if pp_mode != mode:
            continue
        box = BoundingBox.from_xywh(x, y, side, side)
        box.validate_bounds(width, height)
        detections.append(Detection("face", box, None, "none", "ipol_face"))
    return detections


class IPOLFaceDetector:
    detector_id = "ipol_face"

    def __init__(
        self,
        executable: Path,
        *,
        layers: int = 31,
        robustness: int = 3,
        mode: int = 1,
        timeout: float = 120,
        runtime_dir: Path | None = None,
    ) -> None:
        if (
            not 1 <= layers <= 31
            or robustness < 0
            or mode not in range(4)
            or not isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Invalid IPOL layers, robustness, mode or timeout")
        self.executable = Path(executable).resolve()
        self.layers, self.robustness, self.mode = layers, robustness, mode
        self.timeout, self.runtime_dir = timeout, runtime_dir
        self._runtime_dir = runtime_dir
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            raise RuntimeError("Detector already loaded")
        if not self.executable.is_file():
            raise FileNotFoundError(self.executable)
        # Require provenance from our bridge build, so stock image-only CLI isn't misread.
        metadata = json.loads(self.executable.with_name("build.json").read_text(encoding="utf-8"))
        if metadata["binary_sha256"] != hashlib.sha256(self.executable.read_bytes()).hexdigest():
            raise ValueError("IPOL binary differs from recorded bridge build")
        if self.runtime_dir is None and metadata.get("runtime_dir"):
            self._runtime_dir = Path(metadata["runtime_dir"])
        self._loaded = True

    def detect(self, image: Image) -> list[Detection]:
        if not self._loaded:
            raise RuntimeError("Load detector before detection")
        validate_image(image)
        environment = os.environ.copy()
        if self._runtime_dir is not None:
            environment["PATH"] = str(self._runtime_dir) + os.pathsep + environment.get("PATH", "")
        # Original CLI writes fixed filenames. Each call owns an isolated working directory.
        with tempfile.TemporaryDirectory(prefix="ipol-face-") as temporary:
            image_path = Path(temporary) / "input.png"
            write_image(image_path, image)
            result = subprocess.run(
                [str(self.executable), "input.png", str(self.layers), str(self.robustness)],
                cwd=temporary,
                env=environment,
                capture_output=True,
                text=True,
                check=True,
                timeout=self.timeout,
            )
            # With zero windows upstream resets all four modes to raw output.
            if not (Path(temporary) / "detectedraw.png").is_file():
                raise ValueError("IPOL did not complete its output phase")
        return parse_ipol_boxes(result.stdout, image.shape[1], image.shape[0], self.mode)

    def metadata(self) -> dict:
        build = json.loads(self.executable.with_name("build.json").read_text(encoding="utf-8"))
        return {
            "detector_id": self.detector_id,
            "build": build,
            "layers": self.layers,
            "robustness": self.robustness,
            "mode": self.mode,
            "score_type": "none",
            "timing": "PNG I/O, process, model load, all four modes",
        }

    def release(self) -> None:
        self._loaded = False
