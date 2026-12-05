"""INRIA Train-only median box calibration; learned margins are model artifacts."""

import logging
from pathlib import Path

import numpy as np

from src.configuration import load_config
from src.datasets.inria_person import configured_full_images, read_inria_image
from src.detection.pedestrian.detector import HogSvmPedestrianDetector
from src.detection.pedestrian.presets import make_detector_config
from src.postprocessing.nms import compute_box_iou

logger = logging.getLogger(__name__)


def calibrate_box_margins_on_train(
    dataset_root: Path, output_dir: Path, settings: dict, dataset: dict | None = None
) -> tuple[float, float, float, float]:
    """仅使用 Train 正样本图像与标注，统计滑窗外边距的稳健中位数收缩比例。"""
    logger.info("步骤 1/3：开始在 INRIA Train 正样本上标定紧致框收缩比例...")
    dataset = dataset or load_config("dataset")["datasets"]["inria"]
    train_pos = configured_full_images(dataset_root, dataset, "Train", include_negatives=False)

    # 启用开放式候选检测（groupThreshold=0）并做 NMS，得到精确对应每个人的主滑窗
    options = settings["calibration"]
    detector = HogSvmPedestrianDetector(
        make_detector_config(settings, options["detector"], detector_id="train_margin_calibrator")
    )
    detector.load()

    left_ratios: list[float] = []
    right_ratios: list[float] = []
    top_ratios: list[float] = []
    bottom_ratios: list[float] = []
    matched_count = 0

    try:
        for sample in train_pos:
            image = read_inria_image(sample.image_path)
            preds = detector.detect(image)
            if not preds or not sample.ground_truth.objects:
                continue
            for gt_obj in sample.ground_truth.objects:
                best_iou = 0.0
                best_pred = None
                for pred in preds:
                    iou = compute_box_iou(pred.bbox, gt_obj.bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_pred = pred
                # 仅采纳定位有效对齐的匹配对（IoU >= 0.30），避免错配污染比例估计
                if best_pred is None or best_iou < options["match_iou"]:
                    continue
                pw = best_pred.bbox.x2 - best_pred.bbox.x1
                ph = best_pred.bbox.y2 - best_pred.bbox.y1
                if pw <= options["minimum_proposal_side"] or ph <= options["minimum_proposal_side"]:
                    continue
                l_r = (gt_obj.bbox.x1 - best_pred.bbox.x1) / pw
                r_r = (best_pred.bbox.x2 - gt_obj.bbox.x2) / pw
                t_r = (gt_obj.bbox.y1 - best_pred.bbox.y1) / ph
                b_r = (best_pred.bbox.y2 - gt_obj.bbox.y2) / ph
                left_ratios.append(l_r)
                right_ratios.append(r_r)
                top_ratios.append(t_r)
                bottom_ratios.append(b_r)
                matched_count += 1
    finally:
        detector.release()

    if matched_count < options["minimum_matches"]:
        raise RuntimeError(f"训练集标定匹配样本过少（仅 {matched_count} 对），无法可靠估计收缩比例")

    # 取中位数并限制在合理非负范围 [options["ratio_min"], options["ratio_max"]] 内
    shrink_left = float(np.clip(np.median(left_ratios), options["ratio_min"], options["ratio_max"]))
    shrink_right = float(
        np.clip(np.median(right_ratios), options["ratio_min"], options["ratio_max"])
    )
    shrink_top = float(np.clip(np.median(top_ratios), options["ratio_min"], options["ratio_max"]))
    shrink_bottom = float(
        np.clip(np.median(bottom_ratios), options["ratio_min"], options["ratio_max"])
    )

    # 水平方向对左右取对称均值（人体垂直轴对称，可消除样本拍摄偏斜噪声）
    sym_horiz = round(0.5 * (shrink_left + shrink_right), options["round_digits"])
    if options["symmetric_horizontal"]:
        shrink_left = sym_horiz
        shrink_right = sym_horiz
    shrink_top = round(shrink_top, options["round_digits"])
    shrink_bottom = round(shrink_bottom, options["round_digits"])

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / settings["artifacts"]["calibration"],
        shrink_left=np.float32(shrink_left),
        shrink_right=np.float32(shrink_right),
        shrink_top=np.float32(shrink_top),
        shrink_bottom=np.float32(shrink_bottom),
        matched_pairs=np.int32(matched_count),
    )

    logger.info(
        "标定完成（共 %d 组）：left/right=%.4f, top=%.4f, bottom=%.4f",
        matched_count,
        shrink_left,
        shrink_top,
        shrink_bottom,
    )
    return shrink_left, shrink_right, shrink_top, shrink_bottom
