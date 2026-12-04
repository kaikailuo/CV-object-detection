"""HTTP integration tests: real OpenCV pipeline, persistence and job lifecycle."""

import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from cv_object_detection.web.app import create_app
from cv_object_detection.web.service import ACTIVE, TaskService, write_json


@pytest.fixture
def client(tmp_path):
    app = create_app(
        data_dir=tmp_path / "web",
        models_dir=tmp_path / "missing-models",
        frontend_dir=tmp_path / "frontend",
    )
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "fixture.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (192, 160))
    if not writer.isOpened():
        pytest.skip("MJPG codec unavailable")
    try:
        for index in range(6):
            image = np.full((160, 192, 3), index * 20, dtype=np.uint8)
            cv2.putText(image, str(index), (30, 80), 0, 1, (255, 255, 255), 2)
            writer.write(image)
    finally:
        writer.release()
    return path


def upload(client, video: Path):
    response = client.post("/api/uploads", files={"file": ("测试视频.avi", video.read_bytes())})
    assert response.status_code == 201, response.text
    return response.json()


def wait_done(client, task_id):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        job = client.get(f"/api/tasks/{task_id}").json()
        if job["status"] not in ACTIVE:
            return job
        time.sleep(0.02)
    pytest.fail("Detection job did not finish")


def test_real_combined_pipeline_replay_and_download(client, video):
    source = upload(client, video)
    assert source["frames"] == 6
    assert source["width"] == 192 and source["height"] == 160
    assert len(source["sha256"]) == 64
    response = client.post(
        "/api/tasks",
        json={
            "upload_id": source["id"],
            "mode": "both",
            "pedestrian_preset": "baseline",
            "save_video": True,
        },
    )
    assert response.status_code == 201, response.text
    task_id = response.json()["id"]
    job = wait_done(client, task_id)
    assert job["status"] == "complete", job
    assert job["frames_processed"] == 6
    assert job["throughput_fps"] > 0 and job["p95_processing_ms"] > 0
    assert len(job["models"]) == 2
    live = client.get(f"/api/tasks/{task_id}/live").json()
    assert live["frame"]["frame_index"] == 5
    assert live["frame"]["image"].startswith("data:image/jpeg;base64,")
    assert client.get(f"/api/tasks/{task_id}/live?after=5").json()["frame"] is None
    frame = client.get(f"/api/tasks/{task_id}/frames/3").json()
    assert frame["task_id"] == task_id and frame["frame_index"] == 3
    assert frame["width"] == 192 and frame["height"] == 160
    records = client.get(f"/api/tasks/{task_id}/files/frames.jsonl")
    assert len(records.text.splitlines()) == 6
    assert json.loads(records.text.splitlines()[3])["timestamp"] == frame["timestamp"]
    assert client.get(f"/api/tasks/{task_id}/files/detections.mp4").status_code == 200
    assert client.get(f"/api/tasks/{task_id}/files/snapshot.jpg").status_code == 200
    persisted = client.get(f"/api/tasks/{task_id}/files/run.json").json()
    assert persisted["frames_processed"] == 6 and persisted["status"] == "complete"
    assert client.get(f"/api/tasks/{task_id}/files/source.avi").status_code == 404
    assert client.get(f"/api/tasks/{task_id}/frames/6").status_code == 400


def test_sse_sends_final_frame_and_terminal_status_then_unsubscribes(client, video):
    source = upload(client, video)
    response = client.post(
        "/api/tasks",
        json={
            "upload_id": source["id"],
            "mode": "face",
            "save_video": False,
        },
    )
    task_id = response.json()["id"]
    response = client.get(f"/api/tasks/{task_id}/events")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    messages = [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert messages
    final = messages[-1]
    assert final["task"]["status"] == "complete"
    assert final["frame"]["frame_index"] == 5
    assert final["frame"]["task_id"] == task_id
    assert final["frame"]["image"].startswith("data:image/jpeg;base64,")
    indices = [message["frame"]["frame_index"] for message in messages if message["frame"]]
    assert indices == sorted(indices)
    assert not client.app.state.service._subscribers
    # Reconnection after completion immediately provides the final result again.
    replay = client.get(f"/api/tasks/{task_id}/events")
    assert '"status": "complete"' in replay.text
    assert client.get("/api/tasks/missing/events").status_code == 404


def test_sse_reports_worker_failure_and_closes(client, monkeypatch):
    import cv_object_detection.web.service as module

    class UnavailableCamera:
        def __init__(self, _source):
            pass

        def open(self):
            raise OSError("Camera unavailable")

        def close(self):
            pass

    monkeypatch.setattr(module, "OpenCVVideoSource", UnavailableCamera)
    response = client.post("/api/tasks", json={"source_kind": "camera", "mode": "face"})
    task_id = response.json()["id"]
    events = client.get(f"/api/tasks/{task_id}/events")
    messages = [
        json.loads(line[6:]) for line in events.text.splitlines() if line.startswith("data: ")
    ]
    assert messages[-1]["task"]["status"] == "failed"
    assert "Camera unavailable" in messages[-1]["task"]["error"]
    assert not client.app.state.service._subscribers


def test_missing_models_are_disabled_and_never_fallback(client, video):
    presets = client.get("/api/capabilities").json()["pedestrian_presets"]
    assert next(p for p in presets if p["id"] == "baseline")["available"]
    assert not next(p for p in presets if p["id"] == "v1b")["available"]
    source = upload(client, video)
    response = client.post("/api/tasks", json={"upload_id": source["id"]})
    assert response.status_code == 400
    assert "标定" in response.json()["detail"]
    assert client.get("/api/tasks").json() == []


def test_validation_and_failed_upload_cleanup(client):
    assert client.post("/api/uploads", files={"file": ("bad.exe", b"x")}).status_code == 400
    assert client.post("/api/uploads", files={"file": ("bad.mp4", b"x")}).status_code == 400
    assert list(client.app.state.service.uploads.iterdir()) == []
    assert client.post("/api/tasks", json={"upload_id": "../escape"}).status_code == 422
    assert client.post("/api/tasks", json={"face_scale_factor": 1}).status_code == 422
    assert client.post("/api/tasks", json={"max_frames": 0}).status_code == 422
    assert client.post("/api/tasks", json={"surprise": True}).status_code == 422
    assert client.get("/api/tasks/missing").status_code == 404


def test_stop_conflict_and_camera_cleanup(client, monkeypatch):
    import cv_object_detection.web.service as module

    entered = threading.Event()
    proceed = threading.Event()
    closed = threading.Event()

    class Camera:
        source_id = "test:camera"

        def __init__(self, _source):
            pass

        def open(self):
            pass

        def read(self):
            entered.set()
            assert proceed.wait(timeout=5)
            return np.zeros((160, 192, 3), dtype=np.uint8), 0.0

        def close(self):
            closed.set()

    monkeypatch.setattr(module, "OpenCVVideoSource", Camera)
    config = {"source_kind": "camera", "mode": "face", "save_video": False}
    response = client.post("/api/tasks", json=config)
    assert response.status_code == 201
    task_id = response.json()["id"]
    try:
        assert entered.wait(timeout=5)
        assert client.post("/api/tasks", json=config).status_code == 409
        assert client.post(f"/api/tasks/{task_id}/stop").json()["status"] == "stopping"
    finally:
        proceed.set()
    assert wait_done(client, task_id)["status"] == "stopped"
    assert closed.is_set()
    assert client.get(f"/api/tasks/{task_id}/frames/0").status_code == 400
    assert client.get(f"/api/tasks/{task_id}/files/detections.mp4").status_code == 404


def test_worker_failure_releases_source_and_is_reported(client, monkeypatch):
    import cv_object_detection.web.service as module

    closed = threading.Event()

    class UnavailableCamera:
        def __init__(self, _source):
            pass

        def open(self):
            raise OSError("Camera unavailable")

        def close(self):
            closed.set()

    monkeypatch.setattr(module, "OpenCVVideoSource", UnavailableCamera)
    response = client.post("/api/tasks", json={"source_kind": "camera", "mode": "face"})
    task_id = response.json()["id"]
    job = wait_done(client, task_id)
    assert job["status"] == "failed" and "Camera unavailable" in job["error"]
    assert closed.is_set()
    assert client.get(f"/api/tasks/{task_id}/files/run.json").json()["status"] == "failed"


def test_restart_marks_unfinished_job_and_recovers_history(tmp_path):
    root = tmp_path / "web"
    directory = root / "runs" / ("a" * 32)
    directory.mkdir(parents=True)
    write_json(directory / "run.json", {"id": "a" * 32, "status": "running", "created_at": "2026"})
    service = TaskService(root, tmp_path / "models")
    try:
        assert service.get("a" * 32)["status"] == "interrupted"
        assert "未完成" in service.list()[0]["error"]
    finally:
        service.close()


def test_production_static_frontend_does_not_shadow_api(tmp_path):
    frontend = tmp_path / "dist"
    frontend.mkdir()
    (frontend / "index.html").write_text("<h1>Vue app</h1>", encoding="utf-8")
    app = create_app(
        data_dir=tmp_path / "web", models_dir=tmp_path / "models", frontend_dir=frontend
    )
    with TestClient(app) as client:
        assert client.get("/").text == "<h1>Vue app</h1>"
        assert client.get("/api/health").json()["status"] == "ok"
        assert client.get("/api/missing").status_code == 404
