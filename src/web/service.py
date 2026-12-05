"""One local detection job at a time, with bounded live preview and durable results.

The worker keeps the existing sequential detector scheduling. HTTP never executes
model internals. Latest-frame replacement prevents a slow browser building a queue.
"""

import base64
import hashlib
import json
import logging
import platform
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np

from src.configuration import load_config, project_path
from src.core.models import FrameResult
from src.detection.haar.opencv_detector import HaarConfig
from src.detection.pedestrian.presets import PEDESTRIAN_PRESETS
from src.pipeline.runner import PipelineRunner
from src.preprocessing.third_party.gaussian import GaussianBlur
from src.sources.opencv_source import OpenCVVideoSource
from src.system import build_detection_system
from src.visualization.opencv_renderer import OpenCVRenderer
from src.visualization.presentation import draw_presentation
from src.web.live import LatestResultStream
from src.web.schemas import TaskRequest

logger = logging.getLogger(__name__)
ACTIVE = {"queued", "running", "stopping"}
PRESET_NAMES = {"baseline": "Baseline · OpenCV 免训练基线", "enhanced": "Enhanced · 双阶段增强"}


def now() -> str:
    return datetime.now(UTC).isoformat()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def jpeg_data(image: np.ndarray) -> str:
    height, width = image.shape[:2]
    if width > 1280:
        image = cv2.resize(image, (1280, max(1, round(height * 1280 / width))))
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise OSError("Cannot encode preview image")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


class StopRenderer:
    def __init__(self, stop: threading.Event, delegate: OpenCVRenderer | None) -> None:
        self.stop = stop
        self.delegate = delegate

    def render(self, result: FrameResult) -> bool:
        if self.delegate is not None:
            self.delegate.render(result)
        return not self.stop.is_set()

    def close(self) -> None:
        if self.delegate is not None:
            self.delegate.close()


class TaskService:
    def __init__(self, root: Path, models_dir: Path | None = None) -> None:
        self.root = root.resolve()
        self.models_dir = (
            models_dir or project_path(load_config("pedestrian")["artifacts"]["directory"])
        ).resolve()
        self.uploads = self.root / "uploads"
        self.runs = self.root / "runs"
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.runs.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._jobs: dict[str, dict] = {}
        self._latest: dict[str, dict] = {}
        self._stops: dict[str, threading.Event] = {}
        self._subscribers: dict[str, set[LatestResultStream]] = {}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cv-web")
        for path in self.runs.glob("*/run.json"):
            job = json.loads(path.read_text(encoding="utf-8"))
            if job["status"] in ACTIVE:
                job.update(
                    status="interrupted", error="服务上次退出时任务未完成", finished_at=now()
                )
                write_json(path, job)
            self._jobs[job["id"]] = job

    def close(self) -> None:
        with self._lock:
            for stop in self._stops.values():
                stop.set()
        self._pool.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            for subscribers in self._subscribers.values():
                for subscriber in subscribers:
                    subscriber.close()
            self._subscribers.clear()

    def capabilities(self) -> dict:
        presets = []
        for preset in PEDESTRIAN_PRESETS:
            manager = None
            try:
                manager, _, _ = build_detection_system(
                    "pedestrian", pedestrian_preset=preset, models_dir=self.models_dir
                )
                manager.load()
                available, reason = True, "资源已验证"
            except (OSError, ValueError, KeyError, cv2.error) as error:
                available, reason = False, str(error)
            finally:
                if manager is not None:
                    manager.release()
            presets.append(
                {
                    "id": preset,
                    "name": PRESET_NAMES[preset],
                    "available": available,
                    "reason": reason,
                    "status": "baseline" if preset == "baseline" else "trained",
                }
            )
        return {
            "pedestrian_presets": presets,
            "face_cascades": ["default", "alt"],
            "default_pedestrian_preset": load_config("pedestrian")["default_preset"],
            "default_config": TaskRequest().model_dump(),
            "face_score_threshold": load_config("face")["opencv"]["default_model_score_threshold"],
            "max_upload_mb": 512,
            "camera_scope": "backend",
            "environment": {
                "python": platform.python_version(),
                "opencv": cv2.__version__,
                "numpy": np.__version__,
                "platform": platform.platform(),
                "opencv_threads": cv2.getNumThreads(),
            },
        }

    def save_upload(self, upload_id: str, filename: str, path: Path) -> dict:
        source = OpenCVVideoSource(path)
        try:
            source.open()
            if source.read() is None:
                raise ValueError("视频没有可读取的帧")
        finally:
            source.close()
        capture = cv2.VideoCapture(str(path))
        try:
            frames = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            capture.release()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        info = {
            "id": upload_id,
            "name": filename,
            "filename": path.name,
            "sha256": digest,
            "frames": frames,
            "fps": fps if 0 < fps < 1000 else 25.0,
            "width": width,
            "height": height,
            "bytes": path.stat().st_size,
        }
        write_json(path.parent / "upload.json", info)
        return info

    def create(self, request: TaskRequest) -> dict:
        # Validate exact detector resources before accepting; never silently fall back.
        manager, _, _ = self._build(request)
        try:
            manager.load()
        finally:
            manager.release()
        if request.source_kind == "video":
            if request.upload_id is None:
                raise ValueError("请先上传视频")
            path = self.uploads / request.upload_id / "upload.json"
            if not path.is_file():
                raise FileNotFoundError("上传的视频不存在")
            source = json.loads(path.read_text(encoding="utf-8"))
        else:
            source = {"name": f"后端摄像头 {request.camera_index}", "frames": 0, "fps": 25.0}
        with self._lock:
            if any(job["status"] in ACTIVE for job in self._jobs.values()):
                raise RuntimeError("已有检测任务正在运行，请先停止当前任务")
            job_id = uuid4().hex
            job = {
                "id": job_id,
                "name": source["name"],
                "created_at": now(),
                "status": "queued",
                "config": request.model_dump(),
                "source": source,
                "frames_processed": 0,
                "models": [],
                "mean_stage_ms": {},
                "throughput_fps": None,
                "error": None,
            }
            directory = self.runs / job_id
            directory.mkdir()
            write_json(directory / "run.json", job)
            self._jobs[job_id] = job
            self._stops[job_id] = threading.Event()
            self._pool.submit(self._run, job_id, request)
            return self.get(job_id)

    def _build(self, request: TaskRequest):
        return build_detection_system(
            request.mode,
            pedestrian_preset=request.pedestrian_preset,
            models_dir=self.models_dir,
            face_config=HaarConfig(
                request.face_scale_factor,
                request.face_min_neighbors,
                (request.face_min_size,) * 2,
                request.face_equalize_hist,
            ),
            face_model=Path(cv2.data.haarcascades)
            / f"haarcascade_frontalface_{request.face_cascade}.xml",
            use_public_preprocessing=bool(request.blur_kernel),
        )

    def list(self) -> list[dict]:
        with self._lock:
            return [
                dict(job)
                for job in sorted(
                    self._jobs.values(), key=lambda job: job["created_at"], reverse=True
                )
            ]

    def get(self, job_id: str) -> dict:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError("检测任务不存在")
            return dict(self._jobs[job_id])

    def latest(self, job_id: str) -> dict | None:
        self.get(job_id)
        with self._lock:
            return self._latest.get(job_id)

    def subscribe(self, job_id: str) -> LatestResultStream:
        with self._lock:
            job = self.get(job_id)
            subscriber = LatestResultStream()
            self._subscribers.setdefault(job_id, set()).add(subscriber)
            subscriber.publish({"task": job, "frame": self._latest.get(job_id)})
            return subscriber

    def unsubscribe(self, job_id: str, subscriber: LatestResultStream) -> None:
        with self._lock:
            subscribers = self._subscribers.get(job_id)
            if subscribers is not None:
                subscribers.discard(subscriber)
                if not subscribers:
                    self._subscribers.pop(job_id, None)
            subscriber.close()

    def _notify(self, job_id: str) -> None:
        """Called under _lock; never waits for serialization, network or browser drawing."""
        subscribers = self._subscribers.get(job_id)
        if subscribers:
            message = {"task": dict(self._jobs[job_id]), "frame": self._latest.get(job_id)}
            for subscriber in subscribers:
                subscriber.publish(message)

    def stop(self, job_id: str) -> dict:
        with self._lock:
            job = self.get(job_id)
            if job["status"] in ACTIVE:
                self._stops[job_id].set()
                self._jobs[job_id]["status"] = "stopping"
                self._notify(job_id)
            return self.get(job_id)

    def artifact(self, job_id: str, name: str) -> Path:
        self.get(job_id)
        if name not in {"run.json", "frames.jsonl", "detections.mp4", "snapshot.jpg"}:
            raise KeyError("结果文件不存在")
        path = self.runs / job_id / name
        if not path.is_file():
            raise KeyError("结果文件尚未生成")
        if name in {"detections.mp4", "frames.jsonl"} and self.get(job_id)["status"] in ACTIVE:
            raise ValueError("请等待任务停止或完成后下载")
        return path

    def frame(self, job_id: str, index: int) -> dict:
        job = self.get(job_id)
        if job["status"] in ACTIVE:
            raise ValueError("请在任务结束后回看")
        if job["config"]["source_kind"] != "video":
            raise ValueError("摄像头任务只保留最终预览，可下载带框录像")
        if not 0 <= index < job["frames_processed"]:
            raise ValueError("帧号超出已处理范围")
        record = None
        with (self.runs / job_id / "frames.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if item["frame_index"] == index:
                    record = item
                    break
        if record is None:
            raise KeyError("帧记录不存在")
        path = self.uploads / job["config"]["upload_id"] / job["source"]["filename"]
        capture = cv2.VideoCapture(str(path))
        try:
            # Decode sequentially: seek accuracy varies by codec and could desync boxes.
            image = None
            for _ in range(index + 1):
                ok, image = capture.read()
                if not ok:
                    raise OSError("无法读取对应视频帧")
        finally:
            capture.release()
        return {**record, "image": jpeg_data(image)}

    def _run(self, job_id: str, request: TaskRequest) -> None:
        directory = self.runs / job_id
        stop = self._stops[job_id]
        totals: Counter = Counter()
        processing_times = []
        last_result = None
        outcome = {}
        checkpoint = monotonic()
        with self._lock:
            job = self._jobs[job_id]
            if not stop.is_set():
                job["status"] = "running"
        try:
            if stop.is_set():
                outcome = {"status": "stopped", "finished_at": now()}
                return
            manager, postprocessor, models = self._build(request)
            with self._lock:
                job["models"] = models
                job["environment"] = {
                    "python": platform.python_version(),
                    "opencv": cv2.__version__,
                    "numpy": np.__version__,
                    "platform": platform.platform(),
                    "opencv_threads": cv2.getNumThreads(),
                }
                write_json(directory / "run.json", job)
                self._notify(job_id)
            source = (
                self.uploads / request.upload_id / job["source"]["filename"]
                if request.source_kind == "video"
                else request.camera_index
            )
            delegate = (
                OpenCVRenderer(
                    video_path=directory / "detections.mp4",
                    video_fps=job["source"]["fps"],
                    presentation=True,
                )
                if request.save_video
                else None
            )
            with (directory / "frames.jsonl").open("w", encoding="utf-8") as records:

                def on_result(result: FrameResult) -> None:
                    nonlocal last_result, checkpoint
                    last_result = result
                    height, width = result.frame.image.shape[:2]
                    record = {
                        "task_id": job_id,
                        "frame_index": result.frame.frame_index,
                        "timestamp": result.frame.timestamp,
                        "width": width,
                        "height": height,
                        "timings_seconds": dict(result.timings),
                        "detections": [asdict(d) for d in result.detections],
                    }
                    records.write(json.dumps(record, ensure_ascii=False) + "\n")
                    totals.update(result.timings)
                    processing_times.append(result.timings["processing"])
                    preview = {**record, "image": jpeg_data(result.frame.image)}
                    with self._lock:
                        self._latest[job_id] = preview
                        job["frames_processed"] = result.frame.frame_index + 1
                        self._notify(job_id)
                        if monotonic() - checkpoint >= 2:
                            records.flush()
                            write_json(directory / "run.json", job)
                            checkpoint = monotonic()

                summary = PipelineRunner(
                    OpenCVVideoSource(source),
                    manager,
                    preprocessors=(GaussianBlur(request.blur_kernel),)
                    if request.blur_kernel
                    else (),
                    postprocessor=postprocessor,
                    renderer=StopRenderer(stop, delegate),
                ).run(max_frames=request.max_frames, on_result=on_result)
            if summary.frames_processed == 0:
                raise ValueError("输入未产生可处理的帧")
            with self._lock:
                outcome = dict(
                    status="stopped" if stop.is_set() else "complete",
                    finished_at=now(),
                    frames_processed=summary.frames_processed,
                    elapsed_seconds=summary.elapsed_seconds,
                    throughput_fps=summary.throughput_fps,
                    mean_stage_ms={
                        k: v * 1000 / summary.frames_processed for k, v in totals.items()
                    },
                    p95_processing_ms=float(np.percentile(processing_times, 95)) * 1000,
                    timing_scope="主循环含采集、处理、编码和预览回调；不含初始化、关闭或浏览器显示。",
                    playback_fps=job["source"]["fps"] if request.save_video else None,
                )
        except Exception as error:
            # Worker failures must reach the browser and persisted manifest, with a traceback.
            logger.exception("Detection job %s failed", job_id)
            with self._lock:
                outcome = dict(
                    status="failed", error=f"{type(error).__name__}: {error}", finished_at=now()
                )
        finally:
            if last_result is not None:
                try:
                    image = draw_presentation(
                        last_result.frame.image, [asdict(d) for d in last_result.detections]
                    )
                    ok, encoded = cv2.imencode(".jpg", image)
                    if not ok:
                        raise OSError("Cannot encode snapshot")
                    encoded.tofile(directory / "snapshot.jpg")
                except (OSError, cv2.error):
                    logger.exception("Cannot save final snapshot for %s", job_id)
            with self._lock:
                # A terminal status means encoders are closed and downloads are ready.
                completed = {**job, **outcome}
                write_json(directory / "run.json", completed)
                job.update(outcome)
                self._notify(job_id)
                # Keep only one live image across jobs. Historical frames come from source+JSONL.
                for old_id in list(self._latest):
                    if old_id != job_id:
                        self._latest.pop(old_id, None)
                self._stops.pop(job_id, None)
