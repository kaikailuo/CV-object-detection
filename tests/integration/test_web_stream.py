"""Real HTTP streaming: frames arrive while detection runs; disconnect frees the viewer."""

import json
import socket
import threading
import time

import numpy as np
import pytest

pytest.importorskip("httpx")
pytest.importorskip("uvicorn")
pytest.importorskip("fastapi")

import httpx
import uvicorn

from cv_object_detection.web.app import create_app


def test_http_stream_delivers_live_frames_and_detaches_without_stopping_detection(
    tmp_path, monkeypatch
):
    import cv_object_detection.web.service as module

    class Camera:
        source_id = "test:camera"

        def __init__(self, _source):
            self.index = 0

        def open(self):
            pass

        def read(self):
            time.sleep(0.02)
            self.index += 1
            return np.zeros((160, 192, 3), dtype=np.uint8), self.index / 50

        def close(self):
            pass

    monkeypatch.setattr(module, "OpenCVVideoSource", Camera)
    app = create_app(data_dir=tmp_path / "web", models_dir=tmp_path / "models")
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    worker = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    worker.start()

    def wait_until(predicate):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.01)
        pytest.fail("Timed out waiting for streaming lifecycle")

    try:
        wait_until(lambda: server.started)
        with httpx.Client(
            base_url=f"http://127.0.0.1:{port}", timeout=5, trust_env=False
        ) as client:
            job = client.post(
                "/api/tasks",
                json={
                    "source_kind": "camera",
                    "mode": "face",
                    "save_video": False,
                    "max_frames": 200,
                },
            ).json()
            indices = []
            with client.stream("GET", f"/api/tasks/{job['id']}/events") as response:
                assert response.status_code == 200
                for line in response.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    message = json.loads(line[6:])
                    if message["frame"]:
                        assert message["frame"]["task_id"] == job["id"]
                        indices.append(message["frame"]["frame_index"])
                    if len(indices) >= 5:
                        assert message["task"]["status"] == "running"
                        break
            assert indices == sorted(set(indices))
            wait_until(lambda: not app.state.service._subscribers)
            # Closing a preview must release that subscription, not the shared detection task.
            wait_until(
                lambda: client.get(f"/api/tasks/{job['id']}").json()["frames_processed"]
                > indices[-1] + 2
            )
            assert client.get(f"/api/tasks/{job['id']}").json()["status"] == "running"
            client.post(f"/api/tasks/{job['id']}/stop")
            wait_until(lambda: client.get(f"/api/tasks/{job['id']}").json()["status"] == "stopped")
    finally:
        server.should_exit = True
        worker.join(timeout=10)
        listener.close()
        assert not worker.is_alive()
