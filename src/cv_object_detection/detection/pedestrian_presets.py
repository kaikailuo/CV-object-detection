"""共享行人演示预设；保留原数值与两级后处理，严格要求训练产物。"""

from pathlib import Path

import numpy as np

from cv_object_detection.detection.third_party.hog_svm_pedestrian import (
    HogSvmPedestrianConfig,
    HogSvmPedestrianDetector,
    create_opencv_default_baseline_config,
)
from cv_object_detection.postprocessing.nms import ClassAwareNMSPostprocessor
from cv_object_detection.postprocessing.results import Postprocessor, ValidateResults

PEDESTRIAN_PRESETS = ("baseline", "v1b", "hnm_single_stage", "two_stage_best", "realtime_fast")


def _load_margins(models_dir: Path) -> tuple[float, float, float, float]:
    """加载训练集标定参数；缺失时明确报错，不用几何先验冒充标定结果。"""
    calib_path = models_dir / "train_box_calibration.npz"
    if calib_path.is_file():
        with np.load(calib_path) as data:
            return (
                float(np.asarray(data["shrink_left"]).item()),
                float(np.asarray(data["shrink_right"]).item()),
                float(np.asarray(data["shrink_top"]).item()),
                float(np.asarray(data["shrink_bottom"]).item()),
            )
    raise FileNotFoundError(f"未找到训练集标定文件：{calib_path}")


def build_preset_detector_and_postprocessor(
    preset: str, models_dir: Path
) -> tuple[HogSvmPedestrianDetector, Postprocessor]:
    """根据预设档位构造行人检测器与对应后处理器。"""
    if preset == "baseline":
        detector = HogSvmPedestrianDetector(
            create_opencv_default_baseline_config(detector_id="pedestrian_v0_baseline")
        )
        return detector, ValidateResults()

    if preset not in PEDESTRIAN_PRESETS:
        raise ValueError(f"未知预设档位：{preset!r}")
    if preset == "v1b":
        left, right, top, bottom = _load_margins(models_dir)
        config = HogSvmPedestrianConfig(
            detector_id="pedestrian_v1b",
            hit_threshold=-0.8,
            final_threshold=0.0,
            shrink_left=left,
            shrink_right=right,
            shrink_top=top,
            shrink_bottom=bottom,
            nms_method="greedy",
            nms_iou_threshold=0.45,
        )
        # Internal greedy NMS has already run. Apply only the display threshold.
        return HogSvmPedestrianDetector(config), ClassAwareNMSPostprocessor(
            method="greedy", iou_threshold=1.0, score_threshold=0.0
        )
    required = ["inria_hnm_linear_svm.npz", "train_box_calibration.npz"]
    if preset == "two_stage_best":
        required.append("inria_stage2_multifeature_svm.npz")
    missing = [str(models_dir / name) for name in required if not (models_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"行人预设 {preset!r} 缺少资源：{', '.join(missing)}。"
            "请向模型提供者取得原训练产物，或显式选择 baseline；不会自动降级。"
        )
    s_left, s_right, s_top, s_bottom = _load_margins(models_dir)
    v3_path = models_dir / "inria_hnm_linear_svm.npz"
    v4_path = models_dir / "inria_stage2_multifeature_svm.npz"

    if preset == "hnm_single_stage":
        cfg = HogSvmPedestrianConfig(
            detector_id="pedestrian_v3_hnm",
            model_source="custom_linear_svm",
            weights_path=v3_path,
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
        with np.load(v4_path) as data:
            alpha = float(np.asarray(data["recommended_alpha"]).item())
        cfg = HogSvmPedestrianConfig(
            detector_id="pedestrian_v4_twostage",
            model_source="custom_linear_svm",
            weights_path=v3_path,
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
            stage2_verifier_path=v4_path,
            stage2_alpha=alpha,
            stage2_min_score=0.0,
        )
        return HogSvmPedestrianDetector(cfg), ClassAwareNMSPostprocessor(
            method="weighted_cluster", iou_threshold=0.45, score_threshold=0.0
        )

    if preset == "realtime_fast":
        cfg = HogSvmPedestrianConfig(
            detector_id="pedestrian_v5_realtime",
            model_source="custom_linear_svm",
            weights_path=v3_path,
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
