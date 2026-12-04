"""Run from repository root: python -m cv_object_detection.web."""

import argparse
import logging
from pathlib import Path

import cv2
import uvicorn

from cv_object_detection.web.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="启动本地 Vue 检测应用服务")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/web_app"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/processed/pedestrian_models"))
    parser.add_argument("--frontend-dir", type=Path, default=Path("App/dist"))
    parser.add_argument("--opencv-threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.opencv_threads < 1:
        parser.error("端口应为 1–65535，线程数应为正整数")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cv2.setNumThreads(args.opencv_threads)
    uvicorn.run(
        create_app(
            data_dir=args.data_dir, models_dir=args.models_dir, frontend_dir=args.frontend_dir
        ),
        host="127.0.0.1",
        port=args.port,
    )


if __name__ == "__main__":
    main()
