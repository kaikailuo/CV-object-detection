"""行人检测统一评价指标计算与自然语言中文报告生成模块。

本模块同时支持两套国际权威行人检测评价口径，确保本项目结果既能与团队仓库统一指标对齐，
又能严格对照原论文历史基准：
1. **全图级评价（Dollár et al., IEEE TPAMI 2012 & PASCAL VOC 口径）**：
   - 基于 IoU >= 0.50 的每图得分降序一对一贪心匹配；
   - 计算精确率-召回率（PR）曲线与全点连续插值 **AP@0.5**；
   - 计算 **Miss Rate vs FPPI** 曲线与对数平均漏检率 **Log-Average Miss Rate ($MR^{-2}$)**；
   - 报告预设工作点及最佳 F1 工作点的 TP、FP、FN、Precision、Recall（Detection Rate）、F1、FPPI；
   - 统计排除预热帧后的纯检测耗时（均值、中位数 P50、P95、标准差与纯检测 FPS）。
2. **窗口级评价（Dalal & Triggs, CVPR 2005 原论文 $10^{-4}$ FPPW 口径）**：
   - 在 INRIA 测试正样本裁剪窗口（1,126 张 64×128）与测试负图多尺度密集滑窗上
     计算 DET（Miss Rate vs FPPW）曲线，提取 **$10^{-4}$ FPPW 下的漏检率与检出率**。
3. **纯自然语言中文输出**：所有报告格式化函数均生成结构化中文 Markdown，绝不输出机器 JSON。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from cv_object_detection.core.models import BoundingBox, Detection, GroundTruth
from cv_object_detection.postprocessing.nms import compute_box_iou


@dataclass(frozen=True)
class OperatingPointMetrics:
    """单一决策阈值工作点下的检测分类与误检统计指标。"""

    label: str
    score_threshold: float | None
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    detection_rate: float
    f1_score: float
    fppi_all: float
    fppi_neg_only: float


@dataclass(frozen=True)
class FullImageEvaluationResult:
    """全图级行人检测完整评价结果，含曲线序列、核心汇总指标及耗时统计。"""

    experiment_name: str
    num_images: int
    num_positive_images: int
    num_negative_images: int
    total_ground_truths: int
    iou_threshold: float
    ap_50: float
    log_avg_miss_rate: float
    miss_rate_at_fppi_0_1: float
    miss_rate_at_fppi_1_0: float
    default_point: OperatingPointMetrics
    best_f1_point: OperatingPointMetrics
    # 曲线采样数据（供可视化绘图使用）
    pr_recalls: np.ndarray
    pr_precisions: np.ndarray
    fppi_curve: np.ndarray
    miss_rate_curve: np.ndarray
    # 性能耗时统计（毫秒与纯检测 FPS）
    warmup_frames_skipped: int
    mean_latency_ms: float
    median_latency_ms: float
    p95_latency_ms: float
    std_latency_ms: float
    pure_detection_fps: float


@dataclass(frozen=True)
class WindowLevelEvaluationResult:
    """窗口级（Per-Window FPPW）评价结果，直接对应 Dalal & Triggs (CVPR 2005) 协议。"""

    experiment_name: str
    num_positive_windows: int
    total_negative_windows: int
    miss_rate_at_1e4: float
    detection_rate_at_1e4: float
    threshold_at_1e4: float
    miss_rate_at_1e3: float
    detection_rate_at_1e3: float
    fppw_curve: np.ndarray
    miss_rate_curve: np.ndarray


def _safe_divide(numerator: float, denominator: float) -> float:
    """安全除法，分母为零时按约定返回 0.0。"""
    return float(numerator) / float(denominator) if denominator > 0 else 0.0


def _compute_operating_point(
    label: str,
    score_threshold: float | None,
    ground_truths: Sequence[GroundTruth],
    predictions_per_image: Sequence[Sequence[Detection]],
    *,
    target_class: str,
    iou_threshold: float,
) -> OperatingPointMetrics:
    """在指定分数阈值下统计全体图像的 TP、FP、FN 及衍生指标。"""
    tp = 0
    fp = 0
    neg_fp = 0
    total_gt = 0
    num_neg_images = 0

    for gt, preds in zip(ground_truths, predictions_per_image, strict=True):
        gt_boxes = [obj.bbox for obj in gt.objects if obj.class_name == target_class]
        total_gt += len(gt_boxes)
        is_neg_img = len(gt_boxes) == 0
        if is_neg_img:
            num_neg_images += 1

        filtered = [
            d
            for d in preds
            if d.class_name == target_class
            and (score_threshold is None or (d.score is not None and d.score >= score_threshold))
        ]
        # 每张图内按分数降序排列，执行严格一对一贪心匹配
        filtered.sort(key=lambda d: float(d.score) if d.score is not None else 0.0, reverse=True)
        matched = [False] * len(gt_boxes)

        for pred in filtered:
            best_iou = 0.0
            best_idx = -1
            for gt_idx, gt_box in enumerate(gt_boxes):
                if matched[gt_idx]:
                    continue
                iou = compute_box_iou(pred.bbox, gt_box)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_idx = gt_idx
            if best_idx >= 0:
                matched[best_idx] = True
                tp += 1
            else:
                fp += 1
                if is_neg_img:
                    neg_fp += 1

    fn = total_gt - tp
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, total_gt)
    f1 = _safe_divide(2 * precision * recall, precision + recall)
    fppi_all = _safe_divide(fp, len(ground_truths))
    fppi_neg_only = _safe_divide(neg_fp, num_neg_images)
    return OperatingPointMetrics(
        label=label,
        score_threshold=score_threshold,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        detection_rate=recall,
        f1_score=f1,
        fppi_all=fppi_all,
        fppi_neg_only=fppi_neg_only,
    )


def _compute_voc_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """按 PASCAL VOC 2010+ 全点连续单调包络法计算 Average Precision (AP)。"""
    if recalls.size == 0 or precisions.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for idx in range(mpre.size - 2, -1, -1):
        if mpre[idx] < mpre[idx + 1]:
            mpre[idx] = mpre[idx + 1]
    changed = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[changed + 1] - mrec[changed]) * mpre[changed + 1]))


def _miss_rate_at_fppi(fppi_curve: np.ndarray, miss_rate_curve: np.ndarray, target: float) -> float:
    """在单调非降 FPPI 曲线上读取不超过 ``target`` FPPI 的最低漏检率。"""
    if fppi_curve.size == 0:
        return 1.0
    valid = np.where(fppi_curve <= target)[0]
    if valid.size == 0:
        return 1.0
    return float(miss_rate_curve[int(valid[-1])])


def evaluate_full_image_detections(
    experiment_name: str,
    ground_truths: Sequence[GroundTruth],
    predictions_per_image: Sequence[Sequence[Detection]],
    latencies_ms: Sequence[float],
    *,
    target_class: str = "person",
    iou_threshold: float = 0.50,
    default_score_threshold: float | None = None,
    warmup_frames: int = 5,
) -> FullImageEvaluationResult:
    """执行 INRIA 全图级完整评测，计算 AP@0.5、Log-Average Miss Rate、工作点及耗时指标。"""
    if len(ground_truths) != len(predictions_per_image):
        raise ValueError("ground_truths 与 predictions_per_image 数量必须一致")
    if len(ground_truths) == 0:
        raise ValueError("评价样本集合不能为空")

    num_images = len(ground_truths)
    gt_boxes_by_img: list[list[BoundingBox]] = []
    num_pos_images = 0
    num_neg_images = 0
    total_gt = 0
    for gt in ground_truths:
        boxes = [obj.bbox for obj in gt.objects if obj.class_name == target_class]
        gt_boxes_by_img.append(boxes)
        total_gt += len(boxes)
        if boxes:
            num_pos_images += 1
        else:
            num_neg_images += 1

    # 汇总所有预测框并按分数全局降序排序，用于构造严格连续的 PR 与 DET-FPPI 曲线
    flat_preds: list[tuple[float, int, BoundingBox]] = []
    for img_idx, preds in enumerate(predictions_per_image):
        for det in preds:
            if det.class_name != target_class:
                continue
            score = float(det.score) if det.score is not None else 0.0
            flat_preds.append((score, img_idx, det.bbox))

    flat_preds.sort(key=lambda item: item[0], reverse=True)
    matched_flags = [[False] * len(boxes) for boxes in gt_boxes_by_img]

    tp_flags = np.zeros(len(flat_preds), dtype=np.float64)
    fp_flags = np.zeros(len(flat_preds), dtype=np.float64)
    scores_sorted = np.zeros(len(flat_preds), dtype=np.float64)

    for idx, (score, img_idx, pred_box) in enumerate(flat_preds):
        scores_sorted[idx] = score
        gt_boxes = gt_boxes_by_img[img_idx]
        best_iou = 0.0
        best_gt_idx = -1
        for gt_idx, gt_box in enumerate(gt_boxes):
            if matched_flags[img_idx][gt_idx]:
                continue
            iou = compute_box_iou(pred_box, gt_box)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        if best_gt_idx >= 0:
            matched_flags[img_idx][best_gt_idx] = True
            tp_flags[idx] = 1.0
        else:
            fp_flags[idx] = 1.0

    if flat_preds and total_gt > 0:
        cum_tp = np.cumsum(tp_flags)
        cum_fp = np.cumsum(fp_flags)
        # 在相同得分处合并末端点，消除并列分数带来的局部伪波动
        keep_mask = np.ones(len(scores_sorted), dtype=bool)
        if len(scores_sorted) > 1:
            keep_mask[:-1] = scores_sorted[:-1] != scores_sorted[1:]
        cum_tp_u = cum_tp[keep_mask]
        cum_fp_u = cum_fp[keep_mask]
        scores_u = scores_sorted[keep_mask]

        recalls = cum_tp_u / float(total_gt)
        precisions = cum_tp_u / np.maximum(cum_tp_u + cum_fp_u, 1e-12)
        miss_rates = 1.0 - recalls
        fppis = cum_fp_u / float(num_images)
        ap_50 = _compute_voc_ap(recalls, precisions)

        # Dollár et al. TPAMI 2012 标准：在 [10^-2, 10^0] 对数空间均匀取 9 个 FPPI 参考点求几何平均
        ref_fppis = np.logspace(-2.0, 0.0, 9)
        sampled_mrs = np.array(
            [_miss_rate_at_fppi(fppis, miss_rates, float(f)) for f in ref_fppis],
            dtype=np.float64,
        )
        log_avg_mr = float(np.exp(np.mean(np.log(np.maximum(sampled_mrs, 1e-6)))))
        mr_0_1 = _miss_rate_at_fppi(fppis, miss_rates, 0.1)
        mr_1_0 = _miss_rate_at_fppi(fppis, miss_rates, 1.0)

        # 扫描全部唯一分数阈值寻找最佳 F1 工作点
        f1_all = (2.0 * cum_tp_u) / np.maximum(cum_tp_u + cum_fp_u + float(total_gt), 1e-12)
        best_idx = int(np.argmax(f1_all))
        best_threshold = float(scores_u[best_idx])
        best_f1_point = _compute_operating_point(
            "最佳 F1 工作点",
            best_threshold,
            ground_truths,
            predictions_per_image,
            target_class=target_class,
            iou_threshold=iou_threshold,
        )
    else:
        recalls = np.empty(0, dtype=np.float64)
        precisions = np.empty(0, dtype=np.float64)
        fppis = np.empty(0, dtype=np.float64)
        miss_rates = np.empty(0, dtype=np.float64)
        ap_50 = 0.0
        log_avg_mr = 1.0
        mr_0_1 = 1.0
        mr_1_0 = 1.0
        best_f1_point = _compute_operating_point(
            "最佳 F1 工作点",
            None,
            ground_truths,
            predictions_per_image,
            target_class=target_class,
            iou_threshold=iou_threshold,
        )

    default_point = _compute_operating_point(
        "默认工作点",
        default_score_threshold,
        ground_truths,
        predictions_per_image,
        target_class=target_class,
        iou_threshold=iou_threshold,
    )

    # 耗时统计：在样本量足够时跳过前 warmup_frames 帧预热缓存开销
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    if lat_arr.size > warmup_frames and warmup_frames > 0:
        effective_lat = lat_arr[warmup_frames:]
        skipped = warmup_frames
    else:
        effective_lat = lat_arr
        skipped = 0

    if effective_lat.size > 0:
        mean_ms = float(np.mean(effective_lat))
        median_ms = float(np.median(effective_lat))
        p95_ms = float(np.percentile(effective_lat, 95))
        std_ms = float(np.std(effective_lat))
        pure_fps = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0
    else:
        mean_ms = median_ms = p95_ms = std_ms = pure_fps = 0.0

    return FullImageEvaluationResult(
        experiment_name=experiment_name,
        num_images=num_images,
        num_positive_images=num_pos_images,
        num_negative_images=num_neg_images,
        total_ground_truths=total_gt,
        iou_threshold=iou_threshold,
        ap_50=ap_50,
        log_avg_miss_rate=log_avg_mr,
        miss_rate_at_fppi_0_1=mr_0_1,
        miss_rate_at_fppi_1_0=mr_1_0,
        default_point=default_point,
        best_f1_point=best_f1_point,
        pr_recalls=recalls,
        pr_precisions=precisions,
        fppi_curve=fppis,
        miss_rate_curve=miss_rates,
        warmup_frames_skipped=skipped,
        mean_latency_ms=mean_ms,
        median_latency_ms=median_ms,
        p95_latency_ms=p95_ms,
        std_latency_ms=std_ms,
        pure_detection_fps=pure_fps,
    )


def evaluate_per_window_fppw(
    experiment_name: str,
    positive_scores: Sequence[float],
    negative_high_scores: Sequence[float],
    total_negative_windows: int,
) -> WindowLevelEvaluationResult:
    """按 Dalal & Triggs (CVPR 2005) 窗口级口径计算 Miss Rate vs FPPW DET 曲线。

    参数：
        experiment_name: 实验名称。
        positive_scores: 全部标准测试正样本窗口（如 1,126 个 64×128 裁剪图）的检测得分。
        negative_high_scores: 全部测试负图多尺度滑窗中高于低阈值的窗口得分列表。
        total_negative_windows: 全体测试负图多尺度滑窗的真实总窗口数（作为 FPPW 分母）。
    """
    if len(positive_scores) == 0:
        raise ValueError("positive_scores 不能为空")
    if total_negative_windows <= 0:
        raise ValueError("total_negative_windows 必须为正整数")

    pos_arr = np.sort(np.asarray(positive_scores, dtype=np.float64))
    neg_desc = np.sort(np.asarray(negative_high_scores, dtype=np.float64))[::-1]
    num_pos = float(pos_arr.size)

    def _stats_at_fppw(target_fppw: float) -> tuple[float, float]:
        max_fp = int(np.floor(target_fppw * total_negative_windows))
        if max_fp <= 0:
            threshold = float(np.nextafter(neg_desc[0], np.inf)) if neg_desc.size > 0 else 0.0
        elif max_fp <= neg_desc.size:
            threshold = float(neg_desc[max_fp - 1])
            if int(np.sum(neg_desc >= threshold)) > max_fp:
                threshold = float(np.nextafter(threshold, np.inf))
        else:
            # 若收集的负样本得分低于该 FPPW 对应窗口数，取最后一个分数作为保守估计
            threshold = float(neg_desc[-1]) if neg_desc.size > 0 else -10.0
        missed = int(np.sum(pos_arr < threshold))
        return missed / num_pos, threshold

    mr_1e4, thr_1e4 = _stats_at_fppw(1e-4)
    mr_1e3, _ = _stats_at_fppw(1e-3)

    # 构造覆盖 [1e-5, max_achievable_fppw] 的对数间隔 DET 曲线
    max_fppw = min(1e-1, max(1e-3, neg_desc.size / float(total_negative_windows)))
    fppw_grid = np.logspace(-5.0, np.log10(max_fppw), 60)
    mr_grid = np.array([_stats_at_fppw(float(f))[0] for f in fppw_grid], dtype=np.float64)

    return WindowLevelEvaluationResult(
        experiment_name=experiment_name,
        num_positive_windows=len(positive_scores),
        total_negative_windows=total_negative_windows,
        miss_rate_at_1e4=mr_1e4,
        detection_rate_at_1e4=1.0 - mr_1e4,
        threshold_at_1e4=thr_1e4,
        miss_rate_at_1e3=mr_1e3,
        detection_rate_at_1e3=1.0 - mr_1e3,
        fppw_curve=fppw_grid,
        miss_rate_curve=mr_grid,
    )


def format_evaluation_report_markdown(
    full_result: FullImageEvaluationResult,
    window_result: WindowLevelEvaluationResult | None = None,
) -> str:
    """将单次实验的评价结果格式化为人类可读的中文 Markdown 报告（不含 JSON）。"""
    dp = full_result.default_point
    bp = full_result.best_f1_point
    thr_desc = str(dp.score_threshold) if dp.score_threshold is not None else "原始全部输出"
    lines = [
        f"### 实验结果：{full_result.experiment_name}",
        "",
        f"- **全图评价数据集规模**：共 {full_result.num_images} 张图像"
        f"（正 {full_result.num_positive_images} 张、负 {full_result.num_negative_images} 张），"
        f"共 {full_result.total_ground_truths} 个行人真值框，"
        f"匹配条件 IoU ≥ {full_result.iou_threshold:.2f}。",
        f"- **核心综合指标**：AP@0.5 = **{full_result.ap_50 * 100:.2f}%**，"
        f"Log-Average Miss Rate ($MR^{{-2}}$) = **{full_result.log_avg_miss_rate * 100:.2f}%**，"
        f"FPPI=0.1 漏检率 = **{full_result.miss_rate_at_fppi_0_1 * 100:.2f}%**，"
        f"FPPI=1.0 漏检率 = **{full_result.miss_rate_at_fppi_1_0 * 100:.2f}%**。",
        f"- **预设工作点表现**（阈值={thr_desc}）："
        f"TP={dp.tp}，FP={dp.fp}，FN={dp.fn}；"
        f"Precision={dp.precision * 100:.2f}%，"
        f"Recall（即 Detection Rate）={dp.recall * 100:.2f}%，"
        f"F1={dp.f1_score * 100:.2f}%，全集 FPPI={dp.fppi_all:.3f}，"
        f"纯负图 FPPI={dp.fppi_neg_only:.3f}。",
        f"- **最佳 F1 工作点表现**（最优阈值={bp.score_threshold:.4f}）："
        f"TP={bp.tp}，FP={bp.fp}，FN={bp.fn}；"
        f"Precision={bp.precision * 100:.2f}%，Recall={bp.recall * 100:.2f}%，"
        f"最佳 F1={bp.f1_score * 100:.2f}%，全集 FPPI={bp.fppi_all:.3f}。",
        f"- **纯检测运行效率**（跳过前 {full_result.warmup_frames_skipped} 帧预热）："
        f"单帧平均耗时 **{full_result.mean_latency_ms:.2f} ms**"
        f"（中位数 {full_result.median_latency_ms:.2f} ms，"
        f"P95 {full_result.p95_latency_ms:.2f} ms，"
        f"标准差 {full_result.std_latency_ms:.2f} ms），"
        f"纯检测吞吐约 **{full_result.pure_detection_fps:.2f} FPS**。",
    ]
    if window_result is not None:
        lines.append(
            f"- **窗口级评价（对齐 Dalal & Triggs 2005 协议）**："
            f"基于 {window_result.num_positive_windows} 个正窗口与 "
            f"{window_result.total_negative_windows:,} 个多尺度负窗口，"
            f"在 $10^{{-4}}$ FPPW 处 Miss Rate = **{window_result.miss_rate_at_1e4 * 100:.2f}%**"
            f"（检出率 **{window_result.detection_rate_at_1e4 * 100:.2f}%**，"
            f"对应决策阈值 {window_result.threshold_at_1e4:.4f}）；"
            f"在 $10^{{-3}}$ FPPW 处 Miss Rate = **{window_result.miss_rate_at_1e3 * 100:.2f}%**"
            f"（检出率 **{window_result.detection_rate_at_1e3 * 100:.2f}%**）。"
        )
    return "\n".join(lines)


def format_comparison_table_markdown(
    full_results: Sequence[FullImageEvaluationResult],
    window_results: dict[str, WindowLevelEvaluationResult] | None = None,
) -> str:
    """将多组实验结果汇总为自然语言中文 Markdown 对比总表。"""
    headers = [
        "实验版本",
        "AP@0.5",
        "MR^-2 (越低越好)",
        "最佳 F1",
        "默认 Precision / Recall",
        "默认 FPPI",
        "10^-4 FPPW 漏检率(检出率)",
        "单帧耗时 (ms)",
        "纯检测 FPS",
    ]
    rows = [
        "| " + " | ".join(headers) + " |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for res in full_results:
        dp = res.default_point
        bp = res.best_f1_point
        win_str = "—"
        if window_results and res.experiment_name in window_results:
            wr = window_results[res.experiment_name]
            win_str = f"{wr.miss_rate_at_1e4 * 100:.2f}% ({wr.detection_rate_at_1e4 * 100:.2f}%)"
        row = [
            res.experiment_name,
            f"{res.ap_50 * 100:.2f}%",
            f"{res.log_avg_miss_rate * 100:.2f}%",
            f"{bp.f1_score * 100:.2f}%",
            f"{dp.precision * 100:.1f}% / {dp.recall * 100:.1f}%",
            f"{dp.fppi_all:.3f}",
            win_str,
            f"{res.mean_latency_ms:.2f}",
            f"{res.pure_detection_fps:.2f}",
        ]
        rows.append("| " + " | ".join(row) + " |")
    return "\n".join(rows)
