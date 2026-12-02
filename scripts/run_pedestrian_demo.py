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
import numpy as np

from cv_object_detection.core.models import FrameResult
from cv_object_detection.datasets.inria_person import (
    load_inria_full_image_split,
    read_inria_image,
)
from cv_object_detection.detection.manager import DetectionManager
from cv_object_detection.detection.third_party.hog_svm_pedestrian import (
    HogSvmPedestrianConfig,
    HogSvmPedestrianDetector,
    create_opencv_default_baseline_config,
)
from cv_object_detection.pipeline.runner import PipelineRunner
from cv_object_detection.postprocessing.nms import ClassAwareNMSPostprocessor
from cv_object_detection.postprocessing.results import ValidateResults
from cv_object_detection.preprocessing.third_party.gaussian import GaussianBlur
from cv_object_detection.sources.opencv_source import OpenCVVideoSource
from cv_object_detection.visualization.opencv_renderer import OpenCVRenderer

REPO_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)


def _load_margins_if_exists(models_dir: Path) -> tuple[float, float, float, float]:
    """加载训练集标定紧致框收缩参数；若尚无标定文件则返回几何默认先验。"""
    calib_path = models_dir / "train_box_calibration.npz"
    if calib_path.is_file():
        with np.load(calib_path) as data:
            return (
                float(np.asarray(data["shrink_left"]).item()),
                float(np.asarray(data["shrink_right"]).item()),
                float(np.asarray(data["shrink_top"]).item()),
                float(np.asarray(data["shrink_bottom"]).item()),
            )
    return (0.20, 0.20, 0.08, 0.12)


def build_preset_detector_and_postprocessor(
    preset: str, models_dir: Path
) -> tuple[HogSvmPedestrianDetector, object]:
    """根据预设档位构造行人检测器与对应后处理器。"""
    if preset == "baseline":
        detector = HogSvmPedestrianDetector(
            create_opencv_default_baseline_config(detector_id="pedestrian_v0_baseline")
        )
        return detector, ValidateResults()

    s_left, s_right, s_top, s_bottom = _load_margins_if_exists(models_dir)
    v3_path = models_dir / "inria_hnm_linear_svm.npz"
    v4_path = models_dir / "inria_stage2_multifeature_svm.npz"

    if preset == "hnm_single_stage":
        cfg = HogSvmPedestrianConfig(
            detector_id="pedestrian_v3_hnm",
            model_source="custom_linear_svm" if v3_path.is_file() else "opencv_default",
            weights_path=v3_path if v3_path.is_file() else None,
            win_stride=(8, 8),
            padding=(8, 8),
            scale=1.03,
            hit_threshold=-0.2,
            final_threshold=0.0,
            preprocess_mode="gaussian",
            border_pad_ratio=0.06,
            shrink_left=s_left,
            shrink_right=s_right,
            shrink_top=s_top,
            shrink_bottom=s_bottom,
            nms_method="weighted_cluster",
            nms_iou_threshold=0.45,
        )
        return HogSvmPedestrianDetector(cfg), ClassAwareNMSPostprocessor(
            method="weighted_cluster", iou_threshold=0.45, score_threshold=0.0
        )

    if preset == "two_stage_best":
        alpha = 0.5
        if v4_path.is_file():
            with np.load(v4_path) as data:
                alpha = float(np.asarray(data["recommended_alpha"]).item())
        cfg = HogSvmPedestrianConfig(
            detector_id="pedestrian_v4_twostage",
            model_source="custom_linear_svm" if v3_path.is_file() else "opencv_default",
            weights_path=v3_path if v3_path.is_file() else None,
            win_stride=(8, 8),
            padding=(8, 8),
            scale=1.03,
            hit_threshold=-0.4,
            final_threshold=0.0,
            preprocess_mode="gaussian",
            border_pad_ratio=0.06,
            shrink_left=s_left,
            shrink_right=s_right,
            shrink_top=s_top,
            shrink_bottom=s_bottom,
            nms_method="weighted_cluster",
            nms_iou_threshold=0.45,
            stage2_verifier_path=v4_path if v4_path.is_file() else None,
            stage2_alpha=alpha,
            stage2_min_score=0.0,
        )
        return HogSvmPedestrianDetector(cfg), ClassAwareNMSPostprocessor(
            method="weighted_cluster", iou_threshold=0.45, score_threshold=0.0
        )

    if preset == "realtime_fast":
        cfg = HogSvmPedestrianConfig(
            detector_id="pedestrian_v5_realtime",
            model_source="custom_linear_svm" if v3_path.is_file() else "opencv_default",
            weights_path=v3_path if v3_path.is_file() else None,
            win_stride=(8, 8),
            padding=(8, 8),
            scale=1.05,
            hit_threshold=0.0,
            final_threshold=0.0,
            preprocess_mode="gaussian",
            max_image_width=640,
            border_pad_ratio=0.04,
            shrink_left=s_left,
            shrink_right=s_right,
            shrink_top=s_top,
            shrink_bottom=s_bottom,
            nms_method="weighted_cluster",
            nms_iou_threshold=0.45,
        )
        return HogSvmPedestrianDetector(cfg), ClassAwareNMSPostprocessor(
            method="weighted_cluster", iou_threshold=0.45, score_threshold=0.0
        )

    raise ValueError(f"未知预设档位：{preset!r}")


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
        choices=("baseline", "hnm_single_stage", "two_stage_best", "realtime_fast"),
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
        postprocessor=postprocessor,  # type: ignore[arg-type]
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
