import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from cv_object_detection.core.models import BoundingBox, Detection, FramePacket, FrameResult
from cv_object_detection.detection.manager import DetectionManager
from cv_object_detection.pipeline.runner import PipelineRunner
from cv_object_detection.visualization.frame_video import frames_to_video
from cv_object_detection.visualization.opencv_renderer import OpenCVRenderer, write_image
from cv_object_detection.visualization.video_writer import OpenCVVideoWriter


def decode(path):
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened()
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        return fps, frames
    finally:
        capture.release()


@pytest.mark.parametrize("extension", ["mp4", "avi"])
def test_video_roundtrip_pads_odd_dimensions_and_keeps_order(tmp_path, extension):
    path = tmp_path / f"带框视频.{extension}"
    writer = OpenCVVideoWriter(path, 12.5)
    original = np.full((49, 65, 3), 40, np.uint8)
    try:
        writer.write(original)
        writer.write(np.full_like(original, 180))
    finally:
        writer.close()
        writer.close()
    fps, frames = decode(path)
    assert fps == pytest.approx(12.5) and len(frames) == 2
    assert frames[0].shape == (50, 66, 3)
    assert frames[0][10:40, 10:40].mean() < frames[1][10:40, 10:40].mean()
    assert np.all(original == 40)
    with pytest.raises(FileExistsError):
        OpenCVVideoWriter(path)
    with pytest.raises(RuntimeError):
        writer.write(original)


def test_renderer_saves_annotated_video_without_modifying_source(tmp_path, image):
    path = tmp_path / "annotated.mp4"
    renderer = OpenCVRenderer(video_path=path, video_fps=10)
    detection = Detection("face", BoundingBox(20, 20, 45, 40), None, "none", "test")
    try:
        renderer.render(FrameResult(FramePacket(0, 0, image, "test"), [detection]))
    finally:
        renderer.close()
    _, frames = decode(path)
    assert len(frames) == 1 and not image.any()
    border = frames[0][22:38, 19:22].mean(axis=(0, 1))
    assert border[1] > border[0] + 20 and border[1] > border[2] + 20
    assert not list(tmp_path.glob("*.jpg"))


def test_pipeline_finalizes_video_on_callback_exception(tmp_path, image):
    class Source:
        source_id = "memory"
        closed = False

        def open(self):
            pass

        def read(self):
            return image, 0

        def close(self):
            self.closed = True

    def fail(result):
        raise RuntimeError("callback failed")

    source = Source()
    path = tmp_path / "partial.mp4"
    runner = PipelineRunner(source, DetectionManager(), renderer=OpenCVRenderer(video_path=path))
    with pytest.raises(RuntimeError, match="callback failed"):
        runner.run(on_result=fail)
    assert source.closed and len(decode(path)[1]) == 1


def test_frame_conversion_sorts_numbers_and_checks_gaps(tmp_path, image):
    for number, value in [(10, 200), (8, 20), (9, 100)]:
        write_image(tmp_path / f"frame_{number}.png", np.full_like(image, value))
    (tmp_path / "model.json").write_text("{}")
    path = tmp_path / "combined.mp4"
    assert frames_to_video(tmp_path, path, fps=15) == 3
    fps, frames = decode(path)
    assert fps == pytest.approx(15)
    assert [round(frame.mean(), -1) for frame in frames] == [20, 100, 200]
    (tmp_path / "frame_9.png").unlink()
    with pytest.raises(ValueError, match="gaps"):
        frames_to_video(tmp_path, tmp_path / "gap.mp4")
    write_image(tmp_path / "frame_8.jpg", image)
    with pytest.raises(ValueError, match="duplicates"):
        frames_to_video(tmp_path, tmp_path / "duplicate.mp4")


@pytest.mark.parametrize("output_format", ["video", "frames", "both"])
def test_face_cli_output_format(tmp_path, image, output_format):
    source = tmp_path / "source.avi"
    writer = OpenCVVideoWriter(source, 5)
    try:
        writer.write(image)
        writer.write(image)
    finally:
        writer.close()
    output = tmp_path / "result"
    script = Path(__file__).resolve().parents[2] / "scripts/run_face_demo.py"
    command = [
        sys.executable,
        str(script),
        "--video",
        str(source),
        "--output",
        str(output),
        "--video-fps",
        "5",
    ]
    if output_format != "video":
        command.extend(["--output-format", output_format])
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
    assert len(list(output.glob("*.jpg"))) == (2 if output_format in {"frames", "both"} else 0)
    if output_format in {"video", "both"}:
        fps, frames = decode(output / "detections.mp4")
        assert fps == pytest.approx(5) and len(frames) == 2
    else:
        assert not (output / "detections.mp4").exists()
    assert json.loads((output / "model.json").read_text())["output"]["format"] == output_format
