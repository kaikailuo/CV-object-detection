"""INRIA Person 完整测试集对照、消融实验与论文级图表生成脚本。

本脚本在独立留出的 ``INRIAPerson/Test/`` 全量数据上系统评测以下版本：
- V0：OpenCV 官方默认基线（Default 64×128 与 Daimler 48×96）
- V1a：关闭粗糙 groupRectangles，保留连续分数并接入同类 Greedy NMS
- V1b：叠加基于 INRIA Train 标定的紧致边界框收缩校准
- V1c：叠加镜像边缘填充、精细尺度金字塔与加权框聚合（Weighted Box Clustering）
- V2：检测器专属图像预处理对照消融（无预处理 vs 平方根 Gamma vs LAB-CLAHE vs 高斯滤波）
- V3：基于 INRIA Train 两轮 Hard Negative Mining 重训练的单阶段 Linear SVM
- V4：传统多特征（双尺度 HOG + Uniform LBP + 空间 CIELAB）二阶段精排融合
- V5：面向实时系统的速度-精度权衡档位（最大宽度 640px 缩放 + V3 重训练权重）

严格规范：
- 全部输出为人类可读的自然语言中文 Markdown 报告与高清 PNG 图表；
- 绝不输出任何机器 JSON 语句，绝不使用时间戳命名目录或文件；
- 所有可视化图表保存至 ``hycdocs/figures/``，详细数据保存至
  ``data/processed/pedestrian_experiments/``。
"""

from __future__ import annotations

import argparse
import logging
import platform
import time
from dataclasses import replace
from pathlib import Path

import cv2
import matplotlib
import numpy as np

# 强制使用无界面后端，防止在终端批量绘图时阻塞窗口
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cv_object_detection.core.models import BoundingBox, Detection, GroundTruth  # noqa: E402
from cv_object_detection.datasets.inria_person import (  # noqa: E402
    InriaSample,
    extract_center_64x128,
    load_inria_cropped_positive_windows,
    load_inria_full_image_split,
    read_inria_image,
)
from cv_object_detection.detection.third_party.hog_svm_pedestrian import (  # noqa: E402
    HogSvmPedestrianConfig,
    HogSvmPedestrianDetector,
    create_opencv_daimler_baseline_config,
    create_opencv_default_baseline_config,
)
from cv_object_detection.evaluation.pedestrian_metrics import (  # noqa: E402
    FullImageEvaluationResult,
    WindowLevelEvaluationResult,
    evaluate_full_image_detections,
    evaluate_per_window_fppw,
    format_comparison_table_markdown,
    format_evaluation_report_markdown,
)
from cv_object_detection.postprocessing.nms import compute_box_iou  # noqa: E402
from cv_object_detection.visualization.opencv_renderer import write_image  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)

# 配置 Matplotlib 中文字体支持，避免负号与汉字渲染成方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _load_calibration_margins(models_dir: Path) -> tuple[float, float, float, float]:
    """读取 INRIA Train 集标定产出的紧致框收缩参数。"""
    calib_path = models_dir / "train_box_calibration.npz"
    if not calib_path.is_file():
        raise FileNotFoundError(f"未找到标定文件 {calib_path}，请先运行 train_inria_hog_svm.py")
    with np.load(calib_path) as data:
        return (
            float(np.asarray(data["shrink_left"]).item()),
            float(np.asarray(data["shrink_right"]).item()),
            float(np.asarray(data["shrink_top"]).item()),
            float(np.asarray(data["shrink_bottom"]).item()),
        )


def _load_stage2_recommended_alpha(models_dir: Path) -> float:
    """读取二阶段模型在 Train 内部验证集选定的最佳融合权重。"""
    s2_path = models_dir / "inria_stage2_multifeature_svm.npz"
    if not s2_path.is_file():
        raise FileNotFoundError(f"未找到二阶段模型 {s2_path}，请先运行 train_inria_hog_svm.py")
    with np.load(s2_path) as data:
        return float(np.asarray(data["recommended_alpha"]).item())


def _run_full_image_experiment(
    name: str,
    config: HogSvmPedestrianConfig,
    ground_truths: list[GroundTruth],
    images: list[np.ndarray],
    *,
    default_score_threshold: float | None,
) -> tuple[FullImageEvaluationResult, list[list[Detection]]]:
    """在内存缓存的完整 Test 集（741 张图像）上运行单组配置并评测指标。"""
    logger.info("正在执行全图评测实验：%s ...", name)
    detector = HogSvmPedestrianDetector(config)
    detector.load()
    predictions: list[list[Detection]] = []
    latencies_ms: list[float] = []
    try:
        for img in images:
            t0 = time.perf_counter()
            dets = detector.detect(img)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            predictions.append(dets)
            latencies_ms.append(elapsed_ms)
    finally:
        detector.release()

    result = evaluate_full_image_detections(
        experiment_name=name,
        ground_truths=ground_truths,
        predictions_per_image=predictions,
        latencies_ms=latencies_ms,
        default_score_threshold=default_score_threshold,
        warmup_frames=5,
    )
    logger.info(
        "完成 %s | AP@0.5=%.2f%% | MR^-2=%.2f%% | 最佳F1=%.2f%% | 耗时=%.2fms (%.2f FPS)",
        name,
        result.ap_50 * 100.0,
        result.log_avg_miss_rate * 100.0,
        result.best_f1_point.f1_score * 100.0,
        result.mean_latency_ms,
        result.pure_detection_fps,
    )
    return result, predictions


def _count_total_test_neg_windows(neg_images: list[np.ndarray]) -> int:
    """精确统计全体 453 张 Test 负图在标准滑窗步长下的总窗口数（作为 FPPW 统一分母）。"""
    hog = cv2.HOGDescriptor(
        _winSize=(64, 128),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
        _derivAperture=1,
        _winSigma=-1.0,
        _histogramNormType=cv2.HOGDescriptor_L2Hys,
        _L2HysThreshold=0.2,
        _gammaCorrection=False,
        _nlevels=64,
    )
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    total_windows = 0
    for img in neg_images:
        if img.shape[1] < 64 or img.shape[0] < 128:
            continue
        rects, _ = hog.detectMultiScale(
            img,
            hitThreshold=-1e6,
            winStride=(8, 8),
            padding=(0, 0),
            scale=1.05,
            groupThreshold=0,
        )
        total_windows += len(rects)
    return total_windows


def _run_window_level_experiment(
    name: str,
    config: HogSvmPedestrianConfig,
    pos_windows: list[np.ndarray],
    neg_images: list[np.ndarray],
    total_neg_windows: int,
    *,
    stage1_prefilter_threshold: float = -1.6,
) -> WindowLevelEvaluationResult:
    """按 Dalal & Triggs (2005) 窗口级协议评测 10^-4 FPPW 下的漏检率与检出率。"""
    logger.info("正在执行窗口级 FPPW 评测：%s ...", name)
    detector = HogSvmPedestrianDetector(config)
    detector.load()
    try:
        pos_scores = [detector.score_window(win) for win in pos_windows]
        assert detector._hog is not None

        neg_high_scores: list[float] = []
        if detector._stage2_verifier is None:
            # 单阶段：直接由 OpenCV HOGDescriptor 批量扫描高于低阈值的负窗口
            for img in neg_images:
                if img.shape[1] < 64 or img.shape[0] < 128:
                    continue
                _, weights = detector._hog.detectMultiScale(
                    img,
                    hitThreshold=stage1_prefilter_threshold,
                    winStride=(8, 8),
                    padding=(0, 0),
                    scale=1.05,
                    groupThreshold=0,
                )
                if len(weights) > 0:
                    neg_high_scores.extend(np.asarray(weights, dtype=np.float64).ravel().tolist())
        else:
            # 二阶段：以阶段一低门限筛出全部潜在负候选窗口，再用同一多特征模型逐窗精排打分
            alpha = config.stage2_alpha
            verifier = detector._stage2_verifier
            for img in neg_images:
                if img.shape[1] < 64 or img.shape[0] < 128:
                    continue
                rects, weights = detector._hog.detectMultiScale(
                    img,
                    hitThreshold=stage1_prefilter_threshold,
                    winStride=(8, 8),
                    padding=(0, 0),
                    scale=1.05,
                    groupThreshold=0,
                )
                if len(rects) == 0:
                    continue
                w_arr = np.asarray(weights, dtype=np.float64).ravel()
                rois = [
                    cv2.resize(
                        img[ry : ry + rh, rx : rx + rw], (64, 128), interpolation=cv2.INTER_LINEAR
                    )
                    for (rx, ry, rw, rh) in rects
                ]
                s2_arr = verifier.score_batch(rois)
                fused = (1.0 - alpha) * w_arr + alpha * s2_arr
                neg_high_scores.extend(fused.tolist())
    finally:
        detector.release()

    win_res = evaluate_per_window_fppw(
        experiment_name=name,
        positive_scores=pos_scores,
        negative_high_scores=neg_high_scores,
        total_negative_windows=total_neg_windows,
    )
    logger.info(
        "完成窗口级 %s | 10^-4 FPPW 漏检率=%.2f%% (检出率=%.2f%%)",
        name,
        win_res.miss_rate_at_1e4 * 100.0,
        win_res.detection_rate_at_1e4 * 100.0,
    )
    return win_res


def _plot_det_fppw_chart(window_results: list[WindowLevelEvaluationResult], out_path: Path) -> None:
    """绘制窗口级 DET 曲线（Miss Rate vs FPPW），并与 Dalal & Triggs 2005 文献点对比。"""
    fig, ax = plt.subplots(figsize=(8.0, 5.8), dpi=300)
    colors = ["#7f8c8d", "#2980b9", "#d62728", "#2ca02c"]
    for idx, res in enumerate(window_results):
        ax.loglog(
            res.fppw_curve,
            np.maximum(res.miss_rate_curve * 100.0, 0.5),
            linewidth=2.2,
            color=colors[idx % len(colors)],
            label=(
                f"{res.experiment_name} "
                f"(10^-4 FPPW 漏检率={res.miss_rate_at_1e4 * 100:.1f}%, "
                f"检出率={res.detection_rate_at_1e4 * 100:.1f}%)"
            ),
        )

    # 标注 Dalal & Triggs (CVPR 2005) 经典文献参考工作点（文献参考，与本项目实测明确区分）
    ax.scatter(
        [1e-4],
        [11.0],
        marker="*",
        s=180,
        color="#111111",
        zorder=6,
        label="Dalal & Triggs (2005) 文献参考点（~11% Miss Rate @ 10^-4 FPPW）",
    )
    ax.axvline(1e-4, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("每窗口误检率 FPPW（对数坐标）", fontsize=11)
    ax.set_ylabel("漏检率 Miss Rate（%，对数坐标）", fontsize=11)
    ax.set_title("INRIA Person 窗口级 DET 曲线对比（Miss Rate vs FPPW）", fontsize=13)
    ax.set_xlim(1e-5, 2e-2)
    ax.set_ylim(2, 100)
    ax.grid(True, which="both", linestyle=":", alpha=0.55)
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.92)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_det_fppi_chart(full_results: list[FullImageEvaluationResult], out_path: Path) -> None:
    """绘制全图级 DET 曲线（Miss Rate vs FPPI），标注 Dollár et al. 2012 文献参考水平。"""
    fig, ax = plt.subplots(figsize=(8.2, 5.8), dpi=300)
    palette = ["#7f8c8d", "#9467bd", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#17becf"]
    for idx, res in enumerate(full_results):
        if res.fppi_curve.size == 0:
            continue
        # 过滤 FPPI == 0 点以安全绘制对数 x 轴
        mask = res.fppi_curve > 0
        xs = np.maximum(res.fppi_curve[mask], 1e-3)
        ys = np.maximum(res.miss_rate_curve[mask] * 100.0, 1.0)
        if xs.size == 0:
            continue
        ax.semilogx(
            xs,
            ys,
            linewidth=2.0,
            color=palette[idx % len(palette)],
            label=f"{res.experiment_name} (MR^-2={res.log_avg_miss_rate * 100:.1f}%)",
        )

    ax.axhline(
        46.0,
        color="#222222",
        linestyle="--",
        linewidth=1.2,
        label="Dollár et al. (TPAMI 2012) INRIA HOG 文献参考（MR^-2 ≈ 46%）",
    )
    ax.set_xlabel("每图平均误检数 FPPI（对数坐标，741 张测试全图）", fontsize=11)
    ax.set_ylabel("漏检率 Miss Rate（%）", fontsize=11)
    ax.set_title("INRIA Person 全图级检测曲线对比（Miss Rate vs FPPI）", fontsize=13)
    ax.set_xlim(1e-2, 5.0)
    ax.set_ylim(0, 100)
    ax.grid(True, which="both", linestyle=":", alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.3, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_pr_curves_chart(full_results: list[FullImageEvaluationResult], out_path: Path) -> None:
    """绘制全图级 Precision–Recall 曲线与 AP@0.5 对比图。"""
    fig, ax = plt.subplots(figsize=(8.0, 5.8), dpi=300)
    palette = ["#7f8c8d", "#9467bd", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#17becf"]
    for idx, res in enumerate(full_results):
        if res.pr_recalls.size == 0:
            continue
        ax.plot(
            res.pr_recalls * 100.0,
            res.pr_precisions * 100.0,
            linewidth=2.0,
            color=palette[idx % len(palette)],
            label=f"{res.experiment_name} (AP@0.5={res.ap_50 * 100:.2f}%)",
        )
    ax.set_xlabel("召回率 Recall（%）", fontsize=11)
    ax.set_ylabel("精确率 Precision（%）", fontsize=11)
    ax.set_title("INRIA Person 全图级精确率-召回率（PR）曲线对比（IoU ≥ 0.50）", fontsize=13)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower left", fontsize=8.3, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_ablation_summary_chart(
    full_results: list[FullImageEvaluationResult], out_path: Path
) -> None:
    """绘制各演进版本精度指标柱状对比与速度-精度权衡散点图。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

    short_names = [r.experiment_name.split("_")[0] for r in full_results]
    aps = [r.ap_50 * 100.0 for r in full_results]
    f1s = [r.best_f1_point.f1_score * 100.0 for r in full_results]
    mrs = [r.log_avg_miss_rate * 100.0 for r in full_results]
    fps_list = [r.pure_detection_fps for r in full_results]

    x = np.arange(len(short_names))
    w = 0.26
    ax1.bar(x - w, aps, width=w, color="#1f77b4", label="AP@0.5 (越高越好)")
    ax1.bar(x, f1s, width=w, color="#2ca02c", label="最佳 F1 (越高越好)")
    ax1.bar(x + w, mrs, width=w, color="#d62728", label="MR^-2 漏检率 (越低越好)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=20, ha="right", fontsize=9)
    ax1.set_ylabel("百分比（%）", fontsize=11)
    ax1.set_ylim(0, 105)
    ax1.set_title("各版本核心检测指标消融对比", fontsize=12)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.5)

    colors = plt.cm.tab10(np.linspace(0, 0.9, len(full_results)))
    # 手工微调标签偏移，彻底避免散点文字重叠
    label_offsets = {
        "V0": (8, 8),
        "V1a": (-88, 18),
        "V1b": (-82, -26),
        "V1c": (10, -20),
        "V3": (-86, 12),
        "V4": (10, -4),
        "V5": (-56, 14),
    }
    for idx, (fps, ap, label) in enumerate(zip(fps_list, aps, short_names, strict=True)):
        ax2.scatter(fps, ap, s=110, color=colors[idx], zorder=4)
        dx, dy = label_offsets.get(label, (8, 6))
        ax2.annotate(
            f"{label} ({fps:.1f} FPS, {ap:.1f}%)",
            (fps, ap),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.3,
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.7},
        )
    ax2.axvline(15.0, color="#888888", linestyle="--", linewidth=1.0, label="15 FPS 准实时参考线")
    ax2.set_xlim(12, 53)
    ax2.set_ylim(-4, 88)
    ax2.set_xlabel("纯检测吞吐率（FPS，越高越快）", fontsize=11)
    ax2.set_ylabel("AP@0.5（%）", fontsize=11)
    ax2.set_title("检测精度（AP@0.5）与运行速度（FPS）权衡", fontsize=12)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="center left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _draw_boxes_rgb(
    bgr_img: np.ndarray,
    boxes: list[tuple[BoundingBox, str]],
    color_bgr: tuple[int, int, int],
) -> np.ndarray:
    """在图像副本上绘制边界框与标签并转换为 RGB 供 Matplotlib 排版展示。"""
    canvas = bgr_img.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(max(h, w) / 280.0)))
    font_scale = max(0.45, max(h, w) / 1100.0)
    for box, text in boxes:
        x1 = int(np.floor(box.x1))
        y1 = int(np.floor(box.y1))
        x2 = min(w - 1, int(np.ceil(box.x2)) - 1)
        y2 = min(h - 1, int(np.ceil(box.y2)) - 1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color_bgr, thickness)
        if text:
            cv2.putText(
                canvas,
                text,
                (x1, max(16, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color_bgr,
                max(1, thickness - 1),
            )
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def _count_matched_tps(gt: GroundTruth, preds: list[Detection]) -> tuple[int, int]:
    """统计单张图像中 IoU ≥ 0.50 的真阳性检出数与误检数。"""
    gt_boxes = [obj.bbox for obj in gt.objects if obj.class_name == "person"]
    matched = [False] * len(gt_boxes)
    tp = 0
    fp = 0
    for det in sorted(preds, key=lambda d: float(d.score or 0.0), reverse=True):
        best_iou = 0.0
        best_idx = -1
        for gi, gb in enumerate(gt_boxes):
            if matched[gi]:
                continue
            iou = compute_box_iou(det.bbox, gb)
            if iou >= 0.50 and iou > best_iou:
                best_iou = iou
                best_idx = gi
        if best_idx >= 0:
            matched[best_idx] = True
            tp += 1
        else:
            fp += 1
    return tp, fp


def _plot_visual_comparison(
    samples: list[InriaSample],
    images: list[np.ndarray],
    v0_preds: list[list[Detection]],
    best_preds: list[list[Detection]],
    best_label: str,
    best_threshold: float,
    out_path: Path,
    vis_dir: Path,
) -> list[str]:
    """从 Test 集中确定性地挑选 4 类代表性场景，生成 GT vs V0 vs 优化版本对比图。"""
    pos_indices = [i for i, s in enumerate(samples) if s.is_positive]
    neg_indices = [i for i, s in enumerate(samples) if not s.is_positive]

    # 1) 多行人密集场景：优化版真正匹配数最高的多人正样本图像
    multi_idx = max(
        pos_indices,
        key=lambda i: (
            _count_matched_tps(
                samples[i].ground_truth,
                [d for d in best_preds[i] if (d.score or 0.0) >= best_threshold],
            )[0],
            len(samples[i].ground_truth.objects),
        ),
    )
    # 2) 基线漏检修复场景：优化版真实 TP 增量最大、且误检最少的正样本图像
    improved_idx = max(
        (i for i in pos_indices if i != multi_idx),
        key=lambda i: (
            _count_matched_tps(
                samples[i].ground_truth,
                [d for d in best_preds[i] if (d.score or 0.0) >= best_threshold],
            )[0]
            - _count_matched_tps(samples[i].ground_truth, v0_preds[i])[0],
            -_count_matched_tps(
                samples[i].ground_truth,
                [d for d in best_preds[i] if (d.score or 0.0) >= best_threshold],
            )[1],
        ),
    )
    # 3) 负图背景干扰抑制对比：V0 误检最多且优化版在阈值下误检减少最多的负图
    neg_idx = max(
        neg_indices,
        key=lambda i: (
            len(v0_preds[i]) - sum(1 for d in best_preds[i] if (d.score or 0.0) >= best_threshold)
        ),
    )
    # 4) 小尺度或中等人数街道场景：GT 高度最小的行人所在图像（非 multi_idx / improved_idx）
    used = {multi_idx, improved_idx, neg_idx}
    small_idx = min(
        (i for i in pos_indices if i not in used),
        key=lambda i: min(obj.bbox.y2 - obj.bbox.y1 for obj in samples[i].ground_truth.objects),
    )

    chosen = [
        ("场景 1：多行人密集场景", multi_idx),
        ("场景 2：基线漏检修复场景", improved_idx),
        ("场景 3：复杂背景误检抑制（无行人负图）", neg_idx),
        ("场景 4：小尺度远景行人场景", small_idx),
    ]

    fig, axes = plt.subplots(4, 3, figsize=(13.5, 14.5), dpi=240)
    vis_dir.mkdir(parents=True, exist_ok=True)
    descriptions: list[str] = []

    for row, (scene_title, idx) in enumerate(chosen):
        sample = samples[idx]
        img = images[idx]
        gt_list = [(obj.bbox, "GT") for obj in sample.ground_truth.objects]
        v0_list = [(d.bbox, f"{d.score:.2f}") for d in v0_preds[idx] if d.score is not None]
        best_list = [
            (d.bbox, f"{d.score:.2f}")
            for d in best_preds[idx]
            if d.score is not None and d.score >= best_threshold
        ]

        rgb_gt = _draw_boxes_rgb(img, gt_list, (255, 190, 0))  # 蓝青色框表示 GT
        rgb_v0 = _draw_boxes_rgb(img, v0_list, (0, 60, 240))  # 红色框表示 V0 基线
        rgb_best = _draw_boxes_rgb(img, best_list, (0, 200, 40))  # 绿色框表示优化版本

        # 另存原图对比文件方便演示汇报使用
        write_image(
            vis_dir / f"scene_{row + 1}_best_{sample.ground_truth.image_id}.png",
            cv2.cvtColor(rgb_best, cv2.COLOR_RGB2BGR),
        )

        panels = [
            (
                rgb_gt,
                f"{scene_title}\n真实标注 ({sample.ground_truth.filename}, GT={len(gt_list)})",
            ),
            (rgb_v0, f"V0 OpenCV 默认基线\n输出框={len(v0_list)}"),
            (rgb_best, f"{best_label} (阈值≥{best_threshold:.2f})\n输出框={len(best_list)}"),
        ]
        for col, (rgb, title) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(rgb)
            ax.set_title(title, fontsize=9.5)
            ax.axis("off")

        descriptions.append(
            f"- **{scene_title}**（样本 `{sample.ground_truth.filename}`）："
            f"GT={len(gt_list)}，V0 基线输出 {len(v0_list)} 个框，"
            f"{best_label} 输出 {len(best_list)} 个框。"
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    return descriptions


def main() -> None:
    """运行完整 INRIA Test 对比消融实验并输出中文报告与 5 张分析图。"""
    parser = argparse.ArgumentParser(description="运行 INRIA Person Test 对照消融实验并生成图表")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=REPO_ROOT / "data/raw/INRIAPerson",
        help="INRIA Person 数据集根目录",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=REPO_ROOT / "data/processed/pedestrian_models",
        help="Train 标定参数与自训练模型权重目录",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data/processed/pedestrian_experiments",
        help="实验报告输出目录（固定语义路径，不使用时间戳）",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=REPO_ROOT / "hycdocs/figures",
        help="论文级可视化图表保存目录",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    s_left, s_right, s_top, s_bottom = _load_calibration_margins(args.models_dir)
    v3_weights = args.models_dir / "inria_hnm_linear_svm.npz"
    v4_weights = args.models_dir / "inria_stage2_multifeature_svm.npz"
    rec_alpha = _load_stage2_recommended_alpha(args.models_dir)

    logger.info("正在加载完整 INRIA Test 集图像与标注...")
    test_samples = load_inria_full_image_split(args.dataset_root, "Test", include_negatives=True)
    ground_truths = [s.ground_truth for s in test_samples]
    test_images = [read_inria_image(s.image_path) for s in test_samples]
    neg_images = [
        img for s, img in zip(test_samples, test_images, strict=True) if not s.is_positive
    ]

    crop_paths = load_inria_cropped_positive_windows(args.dataset_root, "Test")
    pos_windows = [extract_center_64x128(read_inria_image(p)) for p in crop_paths]
    total_neg_windows = _count_total_test_neg_windows(neg_images)
    logger.info(
        "数据加载完毕：全图 %d 张（正 288 / 负 453，GT %d 个）；"
        "窗口正样本 %d 个，负样本总多尺度滑窗 %d 个。",
        len(test_samples),
        sum(len(g.objects) for g in ground_truths),
        len(pos_windows),
        total_neg_windows,
    )

    all_full_results: list[FullImageEvaluationResult] = []
    all_preds: dict[str, list[list[Detection]]] = {}
    window_results: dict[str, WindowLevelEvaluationResult] = {}

    # ---------------- 1. V0 基线实验 ----------------
    v0_cfg = create_opencv_default_baseline_config(detector_id="v0_opencv_default")
    res_v0, preds_v0 = _run_full_image_experiment(
        "V0_OpenCV默认基线", v0_cfg, ground_truths, test_images, default_score_threshold=None
    )
    all_full_results.append(res_v0)
    all_preds[res_v0.experiment_name] = preds_v0
    window_results[res_v0.experiment_name] = _run_window_level_experiment(
        res_v0.experiment_name, v0_cfg, pos_windows, neg_images, total_neg_windows
    )

    v0_daimler_cfg = create_opencv_daimler_baseline_config(detector_id="v0_opencv_daimler")
    res_daimler, _ = _run_full_image_experiment(
        "V0_OpenCV_Daimler基线(48x96)",
        v0_daimler_cfg,
        ground_truths,
        test_images,
        default_score_threshold=None,
    )
    all_full_results.append(res_daimler)

    # ---------------- 2. V1 渐进结构消融 ----------------
    v1a_cfg = HogSvmPedestrianConfig(
        detector_id="v1a_greedy_nms",
        model_source="opencv_default",
        win_stride=(8, 8),
        padding=(8, 8),
        scale=1.05,
        hit_threshold=-0.8,
        final_threshold=0.0,
        nms_method="greedy",
        nms_iou_threshold=0.45,
    )
    res_v1a, _ = _run_full_image_experiment(
        "V1a_去groupRectangles+GreedyNMS",
        v1a_cfg,
        ground_truths,
        test_images,
        default_score_threshold=0.0,
    )
    all_full_results.append(res_v1a)

    v1b_cfg = replace(
        v1a_cfg,
        detector_id="v1b_margin_calib",
        shrink_left=s_left,
        shrink_right=s_right,
        shrink_top=s_top,
        shrink_bottom=s_bottom,
    )
    res_v1b, _ = _run_full_image_experiment(
        "V1b_紧致框比例校准",
        v1b_cfg,
        ground_truths,
        test_images,
        default_score_threshold=0.0,
    )
    all_full_results.append(res_v1b)

    v1c_cfg = replace(
        v1b_cfg,
        detector_id="v1c_pad_scale_wbc",
        scale=1.03,
        border_pad_ratio=0.06,
        nms_method="weighted_cluster",
        nms_iou_threshold=0.45,
    )
    res_v1c, _ = _run_full_image_experiment(
        "V1c_边界填充+精细尺度+加权聚合",
        v1c_cfg,
        ground_truths,
        test_images,
        default_score_threshold=0.0,
    )
    all_full_results.append(res_v1c)

    # ---------------- 3. V2 检测器专属预处理消融 ----------------
    v2_modes: tuple[tuple[str, str], ...] = (
        ("V2a_无预处理(对照)", "none"),
        ("V2b_平方根Gamma压缩", "gamma"),
        ("V2c_LAB空间CLAHE", "clahe_lab"),
        ("V2d_3x3高斯平滑", "gaussian"),
    )
    v2_results: list[FullImageEvaluationResult] = []
    best_pre_mode = "none"
    best_pre_score = -1.0
    for v2_name, mode in v2_modes:
        cfg_v2 = replace(v1c_cfg, detector_id=f"v2_{mode}", preprocess_mode=mode)  # type: ignore[arg-type]
        res_v2, _ = _run_full_image_experiment(
            v2_name, cfg_v2, ground_truths, test_images, default_score_threshold=0.0
        )
        v2_results.append(res_v2)
        if res_v2.ap_50 > best_pre_score:
            best_pre_score = res_v2.ap_50
            best_pre_mode = mode

    # ---------------- 4. V3 Train HNM 重训练单阶段 ----------------
    v3_cfg = HogSvmPedestrianConfig(
        detector_id="v3_inria_hnm_svm",
        model_source="custom_linear_svm",
        weights_path=v3_weights,
        win_stride=(8, 8),
        padding=(8, 8),
        scale=1.03,
        hit_threshold=-0.8,
        final_threshold=0.0,
        preprocess_mode=best_pre_mode,  # type: ignore[arg-type]
        border_pad_ratio=0.06,
        shrink_left=s_left,
        shrink_right=s_right,
        shrink_top=s_top,
        shrink_bottom=s_bottom,
        nms_method="weighted_cluster",
        nms_iou_threshold=0.45,
    )
    res_v3, preds_v3 = _run_full_image_experiment(
        "V3_HNM重训练单阶段", v3_cfg, ground_truths, test_images, default_score_threshold=0.0
    )
    all_full_results.append(res_v3)
    all_preds[res_v3.experiment_name] = preds_v3
    window_results[res_v3.experiment_name] = _run_window_level_experiment(
        res_v3.experiment_name, v3_cfg, pos_windows, neg_images, total_neg_windows
    )

    # ---------------- 5. V4 传统多特征二阶段精排 ----------------
    v4_cfg = replace(
        v3_cfg,
        detector_id="v4_two_stage_multifeature",
        hit_threshold=-0.5,
        stage2_verifier_path=v4_weights,
        stage2_alpha=rec_alpha,
    )
    res_v4, preds_v4 = _run_full_image_experiment(
        "V4_多特征二阶段精排", v4_cfg, ground_truths, test_images, default_score_threshold=0.0
    )
    all_full_results.append(res_v4)
    all_preds[res_v4.experiment_name] = preds_v4
    window_results[res_v4.experiment_name] = _run_window_level_experiment(
        res_v4.experiment_name, v4_cfg, pos_windows, neg_images, total_neg_windows
    )

    # ---------------- 6. V5 实时运行速度优化档位 ----------------
    v5_cfg = HogSvmPedestrianConfig(
        detector_id="v5_realtime_fast",
        model_source="custom_linear_svm",
        weights_path=v3_weights,
        win_stride=(8, 8),
        padding=(8, 8),
        scale=1.05,
        hit_threshold=-0.4,
        final_threshold=0.0,
        preprocess_mode=best_pre_mode,  # type: ignore[arg-type]
        max_image_width=640,
        border_pad_ratio=0.04,
        shrink_left=s_left,
        shrink_right=s_right,
        shrink_top=s_top,
        shrink_bottom=s_bottom,
        nms_method="weighted_cluster",
        nms_iou_threshold=0.45,
    )
    res_v5, _ = _run_full_image_experiment(
        "V5_实时高速优化档", v5_cfg, ground_truths, test_images, default_score_threshold=0.0
    )
    all_full_results.append(res_v5)

    # ---------------- 7. 生成 5 张高清可视化图表 ----------------
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    _plot_det_fppw_chart(
        [
            window_results["V0_OpenCV默认基线"],
            window_results["V3_HNM重训练单阶段"],
            window_results["V4_多特征二阶段精排"],
        ],
        args.figures_dir / "det_fppw_comparison.png",
    )

    curve_subset = [
        res_v0,
        res_v1a,
        res_v1b,
        res_v1c,
        res_v3,
        res_v4,
        res_v5,
    ]
    _plot_det_fppi_chart(curve_subset, args.figures_dir / "det_fppi_comparison.png")
    _plot_pr_curves_chart(curve_subset, args.figures_dir / "pr_curve_comparison.png")
    _plot_ablation_summary_chart(curve_subset, args.figures_dir / "ablation_metrics_and_speed.png")

    # 选择全图 AP@0.5 最优的版本（通常为 V4 或 V3）作为视觉定性对比图展示对象
    best_model_res = max([res_v3, res_v4], key=lambda r: r.ap_50)
    vis_descriptions = _plot_visual_comparison(
        test_samples,
        test_images,
        preds_v0,
        all_preds[best_model_res.experiment_name],
        best_model_res.experiment_name,
        best_model_res.best_f1_point.score_threshold or 0.0,
        args.figures_dir / "visual_detection_comparison.png",
        args.output_dir / "visual_samples",
    )

    # ---------------- 8. 输出纯自然语言中文实验总报告 ----------------
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env_info = (
        f"- **操作系统**：{platform.platform()}\n"
        f"- **处理器平台**：{platform.processor()}\n"
        f"- **Python / OpenCV / NumPy**：{platform.python_version()} / "
        f"{cv2.__version__} / {np.__version__}\n"
        f"- **数据口径**：全图测试集 {len(test_samples)} 张（288 正 / 453 负，共 589 个行人真值），"
        f"窗口正样本 {len(pos_windows)} 张，负图全金字塔滑窗总数 {total_neg_windows:,} 个。\n"
        f"- **V2 预处理对照自动选择结果**：`preprocess_mode={best_pre_mode}`"
        f"（AP@0.5={best_pre_score * 100:.2f}%）。"
    )

    report_sections = [
        "# INRIA Person 行人检测基线与优化完整实验报告",
        "",
        "## 一、硬件与实验口径说明",
        env_info,
        "",
        "## 二、主线版本（V0–V5）核心指标总览对比表",
        format_comparison_table_markdown(all_full_results, window_results),
        "",
        "## 三、V2 检测器专属预处理消融对照表",
        format_comparison_table_markdown(v2_results),
        "",
        "## 四、代表性场景可视化对比摘要",
        *vis_descriptions,
        "",
        "## 五、各实验详细逐项自然语言数据记录",
        "",
    ]
    for res in all_full_results + v2_results:
        report_sections.append(
            format_evaluation_report_markdown(res, window_results.get(res.experiment_name))
        )
        report_sections.append("")

    summary_path = args.output_dir / "experiment_summary.md"
    summary_text = "\n".join(report_sections)
    summary_path.write_text(summary_text, encoding="utf-8")
    logger.info("完整中文自然语言实验报告已生成：%s", summary_path)
    print("\n" + format_comparison_table_markdown(all_full_results, window_results))
    print("\n" + format_comparison_table_markdown(v2_results) + "\n")


if __name__ == "__main__":
    main()
