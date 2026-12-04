"""FastAPI routes and optional built-Vue hosting for the local application."""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from cv_object_detection.web.schemas import TaskRequest
from cv_object_detection.web.service import ACTIVE, TaskService

logger = logging.getLogger(__name__)
UPLOAD_LIMIT = 512 * 1024 * 1024


def create_app(
    *,
    data_dir: Path | None = None,
    models_dir: Path | None = None,
    frontend_dir: Path | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = TaskService(
            data_dir or Path("data/processed/web_app"),
            models_dir or Path("data/processed/pedestrian_models"),
        )
        try:
            yield
        finally:
            app.state.service.close()

    app = FastAPI(title="行人与人脸检测 · 本地接口", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )

    @app.exception_handler(KeyError)
    async def missing_resource(_request, error):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=404, content={"detail": str(error.args[0])})

    @app.get("/api/health")
    def health():
        return {"status": "ok", "service": "cv-object-detection"}

    @app.get("/api/capabilities")
    def capabilities():
        return app.state.service.capabilities()

    @app.post("/api/uploads", status_code=201)
    async def upload(file: UploadFile):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
            await file.close()
            raise HTTPException(400, "请选择 MP4、AVI、MOV、MKV、WebM 或 M4V 视频")
        upload_id = uuid4().hex
        directory = app.state.service.uploads / upload_id
        directory.mkdir()
        path = directory / ("source" + suffix)
        saved = False
        try:
            size = 0
            with path.open("wb") as stream:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > UPLOAD_LIMIT:
                        raise HTTPException(413, "视频大小不能超过 512 MB")
                    stream.write(chunk)
            # Probe/hash outside the event loop so a large upload cannot block task controls.
            from starlette.concurrency import run_in_threadpool

            try:
                info = await run_in_threadpool(
                    app.state.service.save_upload, upload_id, Path(file.filename).name, path
                )
            except (OSError, ValueError) as error:
                raise HTTPException(400, f"视频读取失败：{error}") from error
            saved = True
            return info
        finally:
            await file.close()
            if not saved:
                for item in directory.iterdir():
                    item.unlink()
                directory.rmdir()

    @app.get("/api/tasks")
    def tasks():
        return app.state.service.list()

    @app.post("/api/tasks", status_code=201)
    def create_task(request: TaskRequest):
        try:
            return app.state.service.create(request)
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error
        except (OSError, ValueError) as error:
            raise HTTPException(400, str(error)) from error

    @app.get("/api/tasks/{task_id}")
    def task(task_id: str):
        return app.state.service.get(task_id)

    @app.get("/api/tasks/{task_id}/live")
    def live(task_id: str, after: int = Query(default=-1, ge=-1)):
        frame = app.state.service.latest(task_id)
        return {
            "task": app.state.service.get(task_id),
            "frame": frame if frame and frame["frame_index"] > after else None,
        }

    @app.get("/api/tasks/{task_id}/events")
    async def events(task_id: str):
        service = app.state.service
        service.get(task_id)  # Return 404 before response headers are sent.

        async def stream():
            subscriber = service.subscribe(task_id)
            try:
                yield "retry: 1000\n\n"
                while True:
                    try:
                        message = await asyncio.wait_for(subscriber.receive(), timeout=15)
                    except TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    if message is None:
                        break
                    yield "data: " + json.dumps(message, ensure_ascii=False) + "\n\n"
                    if message["task"]["status"] not in ACTIVE:
                        break
            finally:
                service.unsubscribe(task_id, subscriber)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/tasks/{task_id}/stop")
    def stop(task_id: str):
        return app.state.service.stop(task_id)

    @app.get("/api/tasks/{task_id}/frames/{index}")
    def frame(task_id: str, index: int):
        try:
            return app.state.service.frame(task_id, index)
        except (ValueError, OSError) as error:
            raise HTTPException(400, str(error)) from error

    @app.get("/api/tasks/{task_id}/files/{name}")
    def artifact(task_id: str, name: str):
        try:
            path = app.state.service.artifact(task_id, name)
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        return FileResponse(path, filename=name)

    # Hash routing lets one static index serve all Vue pages without a catch-all API route.
    frontend = frontend_dir if frontend_dir is not None else Path("App/dist")
    if (frontend / "index.html").is_file():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="vue")
    else:

        @app.get("/")
        def not_built():
            return {
                "message": "Vue 前端尚未构建，请在 App 中运行 npm ci 和 npm run build",
                "docs": "/docs",
            }

    return app
