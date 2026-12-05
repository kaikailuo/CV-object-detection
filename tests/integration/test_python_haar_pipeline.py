"""Actually trained model through the existing optional OpenCV video shell."""

import json

import cv2
import numpy as np

from cv_object_detection.detection.custom.haar.demo import run_demo
from cv_object_detection.detection.custom.haar.image import read_pgm
from cv_object_detection.system import main


def test_trained_python_model_video_decode_detect_render_and_release(tmp_path):
    flow = tmp_path / "flow"
    run_demo(flow)
    scene = read_pgm(flow / "scene_0.pgm")
    gray = np.frombuffer(scene.pixels, np.uint8).reshape(scene.height, scene.width)
    image = np.repeat(gray[:, :, None], 3, axis=2)
    video = tmp_path / "input.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (64, 48))
    try:
        assert writer.isOpened()
        writer.write(image)
        writer.write(image)
    finally:
        writer.release()
    output = tmp_path / "system"
    main(
        [
            "--video",
            str(video),
            "--mode",
            "face",
            "--face-backend",
            "python",
            "--face-model",
            str(flow / "training/model.json"),
            "--face-scale-factor",
            "1.25",
            "--output",
            str(output),
            "--output-format",
            "both",
            "--max-frames",
            "2",
        ]
    )
    assert len(list(output.glob("frame_*.jpg"))) == 2
    assert (output / "detections.mp4").stat().st_size > 0
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["models"][0]["detector_id"] == "python_haar_face"
