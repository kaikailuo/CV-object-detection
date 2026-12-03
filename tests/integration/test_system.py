"""Joint detector integration, routing, CLI output and resource failure coverage."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from cv_object_detection.core.models import BoundingBox, Detection, FramePacket
from cv_object_detection.detection.manager import DetectionManager
from cv_object_detection.detection.pedestrian_presets import build_preset_detector_and_postprocessor
from cv_object_detection.detection.third_party.hog_svm_pedestrian import (
    HogSvmPedestrianConfig,
    HogSvmPedestrianDetector,
)
from cv_object_detection.detection.third_party.opencv_haar import OpenCVHaarFaceDetector
from cv_object_detection.pipeline.runner import PipelineRunner
from cv_object_detection.postprocessing.nms import ClassAwareNMSPostprocessor
from cv_object_detection.postprocessing.results import DetectorPostprocessor
from cv_object_detection.sources.opencv_source import OpenCVVideoSource
from cv_object_detection.system import build_detection_system, main
from cv_object_detection.visualization.opencv_renderer import OpenCVRenderer, read_image
from cv_object_detection.visualization.video_writer import OpenCVVideoWriter


@pytest.fixture
def scene():
    return np.random.default_rng(42).integers(0, 256, (192, 256, 3), dtype=np.uint8)


@pytest.fixture
def video(tmp_path, scene):
    path = tmp_path / "input.avi"
    writer = OpenCVVideoWriter(path, 5)
    try:
        for _ in range(3):
            writer.write(scene)
    finally:
        writer.close()
    return path


def assert_released(manager):
    with pytest.raises(RuntimeError, match="not loaded"):
        manager.detect(np.zeros((128, 64, 3), np.uint8), np.zeros((128, 64, 3), np.uint8))


def test_real_detectors_share_frame_without_mutating_input(scene):
    snapshot = scene.copy()
    manager, post, models = build_detection_system("both")
    assert [m["detector_id"] for m in models] == ["opencv_haar_face", "pedestrian_v0_baseline"]
    frame = FramePacket(0, 0, scene, "memory")
    face, person = OpenCVHaarFaceDetector(), HogSvmPedestrianDetector()
    try:
        face.load()
        person.load()
        expected = face.detect(scene) + person.detect(scene)
        manager.load()
        detections, timings = manager.detect(scene, scene)
        # IDs are configurable; compare geometry, class and raw score semantics.
        assert [(d.class_name, d.bbox, d.score, d.score_type) for d in detections] == [
            (d.class_name, d.bbox, d.score, d.score_type) for d in expected
        ]
        assert post.process(detections, frame) == detections
        assert set(timings) == {"detector:opencv_haar_face", "detector:pedestrian_v0_baseline"}
        for d in detections:
            assert isinstance(d, Detection)
            d.bbox.validate_bounds(256, 192)
    finally:
        manager.release()
        face.release()
        person.release()
    np.testing.assert_array_equal(scene, snapshot)
    assert_released(manager)


@pytest.mark.sample
def test_joint_positive_predictions_on_real_voc_image():
    path = Path(__file__).resolve().parents[2] / "data/samples/voc2007/JPEGImages/000911.jpg"
    if not path.is_file():
        pytest.skip("Optional real VOC sample 000911 is not prepared")
    scene = read_image(path)
    original = scene.copy()
    manager, post, _ = build_detection_system("both")
    try:
        manager.load()
        detections, _ = manager.detect(scene, scene)
        results = post.process(detections, FramePacket(0, 0, scene, "voc:000911"))
        assert {d.class_name for d in results} == {"face", "person"}
        assert {d.detector_id for d in results} == {"opencv_haar_face", "pedestrian_v0_baseline"}
        assert {d.score_type for d in results} == {"opencv_level_weight", "svm_decision"}
        assert all(d.score is not None for d in results)
        assert results == detections
    finally:
        manager.release()
    np.testing.assert_array_equal(scene, original)


@pytest.mark.parametrize("method", ["greedy", "weighted_cluster"])
def test_routed_threshold_preserves_other_detectors_and_categories(scene, method):
    box = BoundingBox(10, 10, 50, 100)
    face = Detection("face", box, -5, "opencv_level_weight", "haar")
    other = Detection("person", box, -10, "other_raw_score", "other")
    high = Detection("person", box, 1, "svm_decision", "hog")
    duplicate = replace(high, score=0.5)
    low = replace(high, bbox=BoundingBox(100, 10, 150, 100), score=-0.2)
    policy = DetectorPostprocessor(
        {
            "hog": ClassAwareNMSPostprocessor(method=method, score_threshold=0),
        }
    )
    out = policy.process([face, high, duplicate, low, other], FramePacket(0, 0, scene, "test"))
    assert face in out and other in out and low not in out
    assert sum(d.detector_id == "hog" for d in out) == 1
    assert out[0] == face and out[-1] == other


def test_nms_does_not_compare_score_semantics_within_one_detector(scene):
    d = Detection("person", BoundingBox(10, 10, 50, 100), 1, "svm_decision", "hog")
    fused = replace(d, score_type="hog_multifeature_svm_fusion", score=20)
    assert len(ClassAwareNMSPostprocessor().process([d, fused], FramePacket(0, 0, scene, "x"))) == 2


@pytest.mark.parametrize("failure", [False, True])
def test_joint_video_pipeline_finalizes_output_and_releases_resources(tmp_path, video, failure):
    manager, post, _ = build_detection_system("both")
    source = OpenCVVideoSource(video)
    renderer = OpenCVRenderer(video_path=tmp_path / "result.avi", video_fps=5)
    captured = []

    def on_frame(result):
        captured.append(result)
        if failure:
            raise RuntimeError("callback failed")

    runner = PipelineRunner(source, manager, postprocessor=post, renderer=renderer)
    if failure:
        with pytest.raises(RuntimeError, match="callback failed"):
            runner.run(on_result=on_frame)
    else:
        assert runner.run(on_result=on_frame).frames_processed == 3
    assert len(captured) == (1 if failure else 3)
    assert_released(manager)
    with pytest.raises(RuntimeError, match="not open"):
        source.read()
    renderer.close()
    cap = cv2.VideoCapture(str(tmp_path / "result.avi"))
    try:
        assert cap.isOpened()
        count = 0
        while cap.read()[0]:
            count += 1
        assert count == len(captured)
    finally:
        cap.release()
    for result in captured:
        assert {
            "capture",
            "preprocessing",
            "detection",
            "postprocessing",
            "rendering",
            "total",
        } <= (result.timings.keys())
        assert all(t >= 0 for t in result.timings.values())


@pytest.mark.parametrize("preset", ["hnm_single_stage", "two_stage_best", "realtime_fast"])
def test_missing_trained_resources_never_fall_back(tmp_path, preset):
    with pytest.raises(FileNotFoundError, match="不会自动降级") as error:
        build_preset_detector_and_postprocessor(preset, tmp_path)
    assert "inria_hnm_linear_svm.npz" in str(error.value)
    assert "train_box_calibration.npz" in str(error.value)
    if preset == "two_stage_best":
        assert "inria_stage2_multifeature_svm.npz" in str(error.value)
    # The real baseline remains usable with no training artifacts.
    detector, _ = build_preset_detector_and_postprocessor("baseline", tmp_path)
    assert detector.config.model_source == "opencv_default"


@pytest.mark.parametrize("missing", ["weights", "calibration", "stage2"])
def test_each_missing_resource_is_reported(tmp_path, missing):
    names = {
        "weights": "inria_hnm_linear_svm.npz",
        "calibration": "train_box_calibration.npz",
        "stage2": "inria_stage2_multifeature_svm.npz",
    }
    for key, name in names.items():
        if key != missing:
            (tmp_path / name).touch()
    with pytest.raises(FileNotFoundError, match=names[missing]):
        build_preset_detector_and_postprocessor("two_stage_best", tmp_path)


def test_real_model_load_failure_releases_already_loaded_face(video, tmp_path):
    manager = DetectionManager()
    face = OpenCVHaarFaceDetector()
    person = HogSvmPedestrianDetector(
        HogSvmPedestrianConfig(
            model_source="custom_linear_svm",
            weights_path=tmp_path / "missing.npz",
        )
    )
    manager.register(face)
    manager.register(person)
    source = OpenCVVideoSource(video)
    with pytest.raises(FileNotFoundError):
        PipelineRunner(source, manager).run()
    with pytest.raises(RuntimeError, match="Load detector"):
        face.detect(np.zeros((128, 64, 3), np.uint8))
    with pytest.raises(RuntimeError, match="not open"):
        source.read()
    assert_released(manager)


@pytest.mark.parametrize("mode", ["face", "pedestrian", "both"])
@pytest.mark.parametrize("output_format", ["video", "frames", "both"])
def test_system_cli_modes_and_output(tmp_path, video, mode, output_format):
    output = tmp_path / "result"
    main(
        [
            "--video",
            str(video),
            "--mode",
            mode,
            "--pedestrian-preset",
            "baseline",
            "--output",
            str(output),
            "--output-format",
            output_format,
            "--video-fps",
            "5",
            "--max-frames",
            "2",
        ]
    )
    report = json.loads((output / "run.json").read_text(encoding="utf-8"))
    records = [json.loads(s) for s in (output / "frames.jsonl").read_text().splitlines()]
    assert report["status"] == "complete" and report["frames_processed"] == 2
    assert report["throughput_fps"] > 0 and len(records) == 2
    assert report["public_blur_kernel"] is None
    assert len(report["models"]) == (2 if mode == "both" else 1)
    expected = {"opencv_haar_face", "pedestrian_v0_baseline"}
    actual = {
        k.removeprefix("detector:") for k in report["mean_stage_ms"] if k.startswith("detector:")
    }
    assert actual <= expected and len(actual) == len(report["models"])
    assert len(list(output.glob("*.jpg"))) == (2 if output_format in {"frames", "both"} else 0)
    assert (output / "detections.mp4").exists() == (output_format in {"video", "both"})
    with pytest.raises(SystemExit) as error:
        main(["--video", str(video), "--mode", mode, "--output", str(output)])
    assert error.value.code == 2


def test_module_entrypoint_reports_missing_models_without_outputs(tmp_path, video):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "cv_object_detection.system",
            "--video",
            str(video),
            "--mode",
            "both",
            "--pedestrian-preset",
            "two_stage_best",
            "--models-dir",
            str(tmp_path / "missing"),
            "--output",
            str(tmp_path / "result"),
        ],
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 2
    assert b"inria_stage2_multifeature_svm.npz" in result.stderr
    assert not (tmp_path / "result").exists()


def test_display_q_closes_window_with_real_detectors(tmp_path, video, monkeypatch):
    events = []
    monkeypatch.setattr(cv2, "imshow", lambda *args: events.append("show"))
    monkeypatch.setattr(cv2, "waitKey", lambda _: ord("q"))
    monkeypatch.setattr(cv2, "destroyWindow", lambda _: events.append("close"))
    main(
        [
            "--video",
            str(video),
            "--mode",
            "both",
            "--pedestrian-preset",
            "baseline",
            "--display",
            "--output",
            str(tmp_path / "out"),
        ]
    )
    assert events == ["show", "close"]
    assert json.loads((tmp_path / "out/run.json").read_text())["frames_processed"] == 1


def test_camera_argument_uses_capture_device_and_releases(tmp_path, scene, monkeypatch):
    events = []

    class Camera:
        def __init__(self, device):
            events.append(device)

        def isOpened(self):
            return True

        def read(self):
            return True, scene.copy()

        def release(self):
            events.append("released")

    monkeypatch.setattr(cv2, "VideoCapture", Camera)
    main(
        [
            "--camera",
            "2",
            "--pedestrian-preset",
            "baseline",
            "--mode",
            "both",
            "--max-frames",
            "1",
            "--output-format",
            "frames",
            "--output",
            str(tmp_path / "camera"),
        ]
    )
    assert events == [2, "released"]


@pytest.mark.parametrize("preset", ["hnm_single_stage", "two_stage_best", "realtime_fast"])
def test_trained_preset_wiring_with_explicit_test_only_weights(tmp_path, scene, preset):
    # Constant-score arrays verify wiring only; these are never experiment weights/results.
    np.savez(
        tmp_path / "inria_hnm_linear_svm.npz",
        svm_detector=np.r_[np.zeros(3780, np.float32), np.float32(1)],
        gamma_correction=np.bool_(True),
    )
    np.savez(
        tmp_path / "train_box_calibration.npz",
        shrink_left=0.2,
        shrink_right=0.2,
        shrink_top=0.08,
        shrink_bottom=0.12,
    )
    np.savez(
        tmp_path / "inria_stage2_multifeature_svm.npz",
        weights=np.zeros(6676, np.float32),
        bias=np.float32(1),
        feature_mean=np.zeros(6676, np.float32),
        feature_std=np.ones(6676, np.float32),
        recommended_alpha=np.float32(0.6),
    )
    manager, post, models = build_detection_system(
        "both", pedestrian_preset=preset, models_dir=tmp_path
    )
    model = models[1]
    assert model["config"]["model_source"] == "custom_linear_svm"
    assert model["effective_gamma_correction"] is True
    assert model["config"]["nms_method"] == "weighted_cluster"
    assert model["external_postprocessor"]["method"] == "weighted_cluster"
    assert model["external_postprocessor"]["score_threshold"] == 0
    if preset == "two_stage_best":
        assert model["config"]["stage2_alpha"] == pytest.approx(0.6)
        assert model["resources"]["stage2_verifier_path"]["sha256"]
    if preset == "realtime_fast":
        assert model["config"]["max_image_width"] == 640
    try:
        manager.load()
        detections, _ = manager.detect(scene, scene)
        results = post.process(detections, FramePacket(0, 0, scene, "test-only"))
        persons = [d for d in results if d.class_name == "person"]
        assert persons
        assert all(d.score == pytest.approx(1) for d in persons)
        expected = "hog_multifeature_svm_fusion" if preset == "two_stage_best" else "svm_decision"
        assert all(d.score_type == expected for d in persons)
    finally:
        manager.release()


def test_cli_public_preprocessing_and_model_failure_report(tmp_path, video):
    output = tmp_path / "blur"
    main(
        [
            "--video",
            str(video),
            "--mode",
            "both",
            "--blur-kernel",
            "3",
            "--max-frames",
            "1",
            "--output",
            str(output),
        ]
    )
    assert json.loads((output / "run.json").read_text())["public_blur_kernel"] == 3
    invalid = tmp_path / "invalid.xml"
    invalid.write_text("not a cascade")
    output = tmp_path / "failed"
    with pytest.raises((cv2.error, SystemError)):
        main(
            [
                "--video",
                str(video),
                "--mode",
                "both",
                "--face-model",
                str(invalid),
                "--output",
                str(output),
            ]
        )
    assert json.loads((output / "run.json").read_text())["status"] == "failed"
    assert not (output / "detections.mp4").exists()


def test_delivery_default_v1b_and_alt_from_cli(tmp_path, video):
    np.savez(
        tmp_path / "train_box_calibration.npz",
        shrink_left=0.2095,
        shrink_right=0.2095,
        shrink_top=0.0797,
        shrink_bottom=0.1252,
    )
    output = tmp_path / "delivery"
    main(
        [
            "--video",
            str(video),
            "--mode",
            "both",
            "--models-dir",
            str(tmp_path),
            "--face-cascade",
            "alt",
            "--output",
            str(output),
        ]
    )
    report = json.loads((output / "run.json").read_text())
    face, pedestrian = report["models"]
    assert face["model_path"].endswith("haarcascade_frontalface_alt.xml")
    assert pedestrian["preset"] == "v1b"
    assert pedestrian["resources"]["calibration"]["sha256"]
    assert pedestrian["resources"]["builtin_svm"]["sha256_float32"]
    assert report["environment"]["opencv_threads"] == 4


def test_v1b_uses_only_calibration_and_single_nms(tmp_path):
    np.savez(
        tmp_path / "train_box_calibration.npz",
        shrink_left=0.2095,
        shrink_right=0.2095,
        shrink_top=0.0797,
        shrink_bottom=0.1252,
    )
    detector, policy = build_preset_detector_and_postprocessor("v1b", tmp_path)
    assert detector.config.weights_path is None
    assert detector.config.preprocess_mode == "none"
    assert detector.config.gamma_correction is False
    assert detector.config.hit_threshold == -0.8
    assert detector.config.nms_method == "greedy"
    assert policy.iou_threshold == 1 and policy.score_threshold == 0


@pytest.mark.parametrize("cascade", ["default", "alt"])
def test_joint_haar_gate_keeps_v1b_score_semantics(tmp_path, scene, monkeypatch, cascade):
    np.savez(
        tmp_path / "train_box_calibration.npz",
        shrink_left=0.2095,
        shrink_right=0.2095,
        shrink_top=0.0797,
        shrink_bottom=0.1252,
    )

    class Candidates:
        def read(self, node):
            return True

        def empty(self):
            return False

        def getFeatureType(self):
            return 0

        def detectMultiScale3(self, gray, **options):
            return np.array([[2, 2, 10, 10]] * 3), [], [0.9, 1.0, 1.5]

    monkeypatch.setattr(cv2, "CascadeClassifier", Candidates)
    manager, post, _ = build_detection_system(
        "both",
        pedestrian_preset="v1b",
        models_dir=tmp_path,
        face_model=Path(cv2.data.haarcascades) / f"haarcascade_frontalface_{cascade}.xml",
    )
    person = Detection("person", BoundingBox(20, 20, 40, 60), 0.2, "svm_decision", "pedestrian_v1b")
    monkeypatch.setattr(
        manager._registry["pedestrian_v1b"].detector, "detect", lambda image: [person]
    )
    try:
        manager.load()
        detections, _ = manager.detect(scene, scene)
        results = post.process(detections, FramePacket(0, 0, scene, "threshold"))
        assert person in results
        assert [d.score for d in results if d.class_name == "face"] == (
            [1.0, 1.5] if cascade == "default" else [0.9, 1.0, 1.5]
        )
    finally:
        manager.release()
