"""基于仓库标准 Pipeline 的传统行人检测实时视频演示脚本。

本脚本遵循系统分层架构约定，通过 ``DetectionManager``、``PipelineRunner``、
``OpenCVVideoSource`` 与 ``OpenCVRenderer`` 串联运行 ``HogSvmPedestrianDetector``，
支持一键切换基线与多档优化预设，并将每阶段实测耗时与吞吐 FPS 以自然语言中文输出。

严禁使用时间戳命名输出目录；全部输出均采用固定语义化目录名。
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path

import cv2

from cv_object_detection.core.models import FrameResult
from cv_object_detection.datasets.inria_person import (
    load_inria_full_image_split,
    read_inria_image,
)
from cv_object_detection.detection.manager import DetectionManager
from cv_object_detection.detection.pedestrian_presets import (
    PEDESTRIAN_PRESETS,
    build_preset_detector_and_postprocessor,
)
from cv_object_detection.pipeline.runner import PipelineRunner
from cv_object_detection.preprocessing.third_party.gaussian import GaussianBlur
from cv_object_detection.sources.opencv_source import OpenCVVideoSource
from cv_object_detection.visualization.opencv_renderer import OpenCVRenderer

REPO_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)


def build_inria_demo_video(dataset_root: Path, output_video: Path, *, num_frames: int = 12) -> Path:
    """从 INRIA Test 正样本图片合成统一 640×480 演示视频，供联调与课堂展示验证。"""
    samples = load_inria_full_image_split(dataset_root, "Test", include_negatives=False)
    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"MJPG"), 4.0, (640, 480))
    if not writer.isOpened():
        raise OSError(f"无法创建演示视频：{output_video}")
    try:
        for sample in samples[:num_frames]:
            img = read_inria_image(sample.image_path)
            frame = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
            writer.write(frame)
    finally:
        writer.release()
    logger.info(
        "已合成 INRIA 测试演示视频（%d 帧，640×480）：%s",
        min(num_frames, len(samples)),
        output_video,
    )
    return output_video


def main() -> None:
    """行人检测实时管线演示脚本主入口。"""
    parser = argparse.ArgumentParser(description="运行传统视觉行人检测实时 Pipeline 演示")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--video", type=Path, help="本地视频文件路径")
    source_group.add_argument("--camera", type=int, help="本地摄像头设备编号（如 0）")
    source_group.add_argument(
        "--build-inria-video",
        action="store_true",
        help="自动从 INRIA Test 正样本生成 12 帧演示视频并立即运行检测",
    )
    parser.add_argument(
        "--preset",
        choices=PEDESTRIAN_PRESETS,
        default="hnm_single_stage",
        help="检测器配置预设档位",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=REPO_ROOT / "data/raw/INRIAPerson",
        help="INRIA 数据集根目录（仅 --build-inria-video 时使用）",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=REPO_ROOT / "data/processed/pedestrian_models",
        help="训练产出模型目录",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data/processed/pedestrian_demo_output",
        help="渲染结果帧保存目录（固定语义名）",
    )
    parser.add_argument("--display", action="store_true", help="是否弹出 OpenCV 实时预览窗口")
    parser.add_argument("--max-frames", type=int, default=60, help="最多处理帧数")
    parser.add_argument(
        "--blur-kernel",
        type=int,
        default=None,
        help="可选公共高斯滤波核大小（正奇数，默认关闭）",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.build_inria_video:
        video_path = build_inria_demo_video(
            args.dataset_root, REPO_ROOT / "data/processed/inria_demo_video.avi"
        )
        source_input: Path | int = video_path
    else:
        source_input = args.video if args.video is not None else args.camera

    detector, postprocessor = build_preset_detector_and_postprocessor(args.preset, args.models_dir)
    manager = DetectionManager()
    # 行人检测器默认不依赖公共高斯模糊，按需可切为 True 做公共滤波联调对比
    manager.register(detector, use_public_preprocessing=(args.blur_kernel is not None))
    preprocessing = () if args.blur_kernel is None else (GaussianBlur(args.blur_kernel),)

    runner = PipelineRunner(
        OpenCVVideoSource(source_input),
        manager,
        preprocessors=preprocessing,
        postprocessor=postprocessor,
        renderer=OpenCVRenderer(args.output, display=args.display),
    )

    totals: Counter[str] = Counter()
    total_detections = 0

    def on_frame(result: FrameResult) -> None:
        nonlocal total_detections
        totals.update(result.timings)
        total_detections += len(result.detections)

    summary = runner.run(max_frames=args.max_frames, on_result=on_frame)

    print("\n---------------- 行人检测实时管线运行总结 ----------------")
    print(f"- 使用预设档位：{args.preset}（检测器标识：{detector.detector_id}）")
    print(f"- 处理帧数：{summary.frames_processed} 帧，总检出目标框：{total_detections} 个")
    print(
        f"- 端到端主循环总耗时：{summary.elapsed_seconds:.3f} 秒，"
        f"主循环吞吐率：{summary.throughput_fps:.2f} FPS"
    )
    if summary.frames_processed > 0:
        for stage, secs in totals.items():
            print(
                f"  · 阶段 [{stage}] 平均耗时：{secs * 1000.0 / summary.frames_processed:.2f} ms/帧"
            )
    print(f"- 渲染帧已保存至：{args.output}")
    print("----------------------------------------------------------\n")


if __name__ == "__main__":
    main()
