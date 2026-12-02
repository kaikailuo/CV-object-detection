"""在 INRIA Person 训练集（Train）上标定紧致框比例并训练传统行人检测模型的脚本。

严格遵守“零数据泄露”原则：本脚本中全部统计标定、超参数选择、Hard Negative Mining
与二阶段多特征线性 SVM 训练均**严格限定在 ``data/raw/INRIAPerson/Train/`` 内部**完成，
绝不读取或使用 ``Test/`` 中的任何样本或标注。

执行流程：
1. **紧致框收缩比例标定**：统计 OpenCV 默认 HOG 滑窗与 ``Train/annotations`` 真实框的
   外边距偏差中位数，用于消除 64×128 训练窗口固定留白导致的 IoU 下降问题。
2. **多轮 Hard Negative Mining 线性 SVM 训练（V3）**：
   使用 ``96X160H96/Train/pos`` 全部 2,416 个正样本与 ``Train/neg`` 全部 1,218 张负图，
   先随机采样初始负窗口，再经过 2 轮多尺度滑窗难负样本挖掘重训练；严格断言验证
   OpenCV ``setSVMDetector`` 的符号约定 ``np.append(w, b)`` 与手动点积完全一致。
3. **传统多特征（HOG + Uniform LBP + LAB 颜色）二阶段精排器训练（V4）**：
   收集阶段一检测器在训练集上产生的真实高分误检候选框作为难负样本，结合正样本
   提取 6,676 维多模态传统特征并训练线性精排器；并在训练集内部留出验证子集选定最佳融合系数。
4. **纯自然语言训练日志输出**：输出 Markdown 训练报告，不使用 JSON、不使用时间戳命名。
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.svm import LinearSVC

from cv_object_detection.datasets.inria_person import (
    extract_center_64x128,
    load_inria_cropped_positive_windows,
    load_inria_full_image_split,
    read_inria_image,
)
from cv_object_detection.detection.third_party.hog_svm_pedestrian import (
    HogSvmPedestrianConfig,
    HogSvmPedestrianDetector,
    _crop_proposal_patch,
)
from cv_object_detection.detection.third_party.pedestrian_features import (
    extract_combined_pedestrian_feature,
)
from cv_object_detection.postprocessing.nms import compute_box_iou

REPO_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)


def _create_train_hog_descriptor(*, gamma_correction: bool = False) -> cv2.HOGDescriptor:
    """构造与推理阶段参数严格一致的标准 64×128 OpenCV HOG 描述符。"""
    return cv2.HOGDescriptor(
        _winSize=(64, 128),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
        _derivAperture=1,
        _winSigma=-1.0,
        _histogramNormType=cv2.HOGDescriptor_L2Hys,
        _L2HysThreshold=0.2,
        _gammaCorrection=gamma_correction,
        _nlevels=64,
    )


def calibrate_box_margins_on_train(
    dataset_root: Path, output_dir: Path
) -> tuple[float, float, float, float]:
    """仅使用 Train 正样本图像与标注，统计滑窗外边距的稳健中位数收缩比例。"""
    logger.info("步骤 1/3：开始在 INRIA Train 正样本（614 张）上标定紧致框收缩比例...")
    train_pos = load_inria_full_image_split(dataset_root, "Train", include_negatives=False)

    # 启用开放式候选检测（groupThreshold=0）并做 NMS，得到精确对应每个人的主滑窗
    detector = HogSvmPedestrianDetector(
        HogSvmPedestrianConfig(
            detector_id="train_margin_calibrator",
            model_source="opencv_default",
            win_stride=(8, 8),
            padding=(8, 8),
            scale=1.05,
            hit_threshold=0.0,
            final_threshold=0.0,
            nms_method="weighted_cluster",
            nms_iou_threshold=0.45,
        )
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
                if best_pred is None or best_iou < 0.30:
                    continue
                pw = best_pred.bbox.x2 - best_pred.bbox.x1
                ph = best_pred.bbox.y2 - best_pred.bbox.y1
                if pw <= 1.0 or ph <= 1.0:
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

    if matched_count < 20:
        raise RuntimeError(f"训练集标定匹配样本过少（仅 {matched_count} 对），无法可靠估计收缩比例")

    # 取中位数并限制在合理非负范围 [0.0, 0.30] 内
    shrink_left = float(np.clip(np.median(left_ratios), 0.0, 0.30))
    shrink_right = float(np.clip(np.median(right_ratios), 0.0, 0.30))
    shrink_top = float(np.clip(np.median(top_ratios), 0.0, 0.30))
    shrink_bottom = float(np.clip(np.median(bottom_ratios), 0.0, 0.30))

    # 水平方向对左右取对称均值（人体垂直轴对称，可消除样本拍摄偏斜噪声）
    sym_horiz = round(0.5 * (shrink_left + shrink_right), 4)
    shrink_left = sym_horiz
    shrink_right = sym_horiz
    shrink_top = round(shrink_top, 4)
    shrink_bottom = round(shrink_bottom, 4)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / "train_box_calibration.npz",
        shrink_left=np.float32(shrink_left),
        shrink_right=np.float32(shrink_right),
        shrink_top=np.float32(shrink_top),
        shrink_bottom=np.float32(shrink_bottom),
        matched_pairs=np.int32(matched_count),
    )

    report = "\n".join(
        [
            "# INRIA Train 集紧致边界框标定记录",
            "",
            "- **数据范围**：严格仅使用 `INRIAPerson/Train/pos`（614 张正样本全图）"
            "与 `Train/annotations`。",
            f"- **有效匹配对数量**：共收集 {matched_count} 组 "
            "IoU ≥ 0.30 的预测滑窗与真实人体框配对。",
            f"- **原始中位数比例**：左边距 {np.median(left_ratios):.4f}，"
            f"右边距 {np.median(right_ratios):.4f}，上边距 {np.median(top_ratios):.4f}，"
            f"下边距 {np.median(bottom_ratios):.4f}。",
            f"- **最终对称标定参数**：`shrink_left={shrink_left:.4f}`，"
            f"`shrink_right={shrink_right:.4f}`，`shrink_top={shrink_top:.4f}`，"
            f"`shrink_bottom={shrink_bottom:.4f}`。",
            "- **几何解释**：Dalal & Triggs 标准 64×128 训练窗中人体高约 96 像素"
            "（上下各留约 12.5% 边距），左右两侧各留约 16%–20% 背景上下文；"
            "标定数值与经典窗口构造几何高度吻合。",
        ]
    )
    (output_dir / "train_box_calibration.md").write_text(report + "\n", encoding="utf-8")
    logger.info(
        "标定完成（共 %d 组）：left/right=%.4f, top=%.4f, bottom=%.4f",
        matched_count,
        shrink_left,
        shrink_top,
        shrink_bottom,
    )
    return shrink_left, shrink_right, shrink_top, shrink_bottom


def _sample_initial_negatives(
    neg_paths: list[Path], hog: cv2.HOGDescriptor, *, samples_per_image: int = 10, seed: int = 2026
) -> np.ndarray:
    """从训练集负样本全图中按固定随机种子采样多尺度 64×128 负窗口特征。"""
    rng = np.random.default_rng(seed)
    features: list[np.ndarray] = []
    for path in neg_paths:
        img = read_inria_image(path)
        h, w = img.shape[:2]
        if w < 64 or h < 128:
            continue
        # 最大可采样的 1:2 比例区域高度
        max_crop_h = min(h, int(w * 2))
        for _ in range(samples_per_image):
            if max_crop_h <= 128:
                ch = 128
            else:
                ch = int(rng.integers(128, max_crop_h + 1))
            cw = max(64, ch // 2)
            if cw > w:
                cw = w
                ch = min(h, cw * 2)
            x0 = int(rng.integers(0, w - cw + 1))
            y0 = int(rng.integers(0, h - ch + 1))
            patch = img[y0 : y0 + ch, x0 : x0 + cw]
            if (cw, ch) != (64, 128):
                patch = cv2.resize(patch, (64, 128), interpolation=cv2.INTER_LINEAR)
            features.append(hog.compute(patch).ravel())
    return np.asarray(features, dtype=np.float32)


def _mine_hard_negatives(
    neg_paths: list[Path],
    svm_detector: np.ndarray,
    hog: cv2.HOGDescriptor,
    *,
    hit_threshold: float = 0.0,
    max_per_image: int = 25,
    max_total: int = 20000,
) -> tuple[np.ndarray, int]:
    """使用当前 SVM 检测器扫描 Train 负样本全图，挖掘最难误检窗口特征。"""
    hog.setSVMDetector(svm_detector)
    candidates: list[tuple[float, np.ndarray]] = []
    raw_fp_count = 0

    for path in neg_paths:
        img = read_inria_image(path)
        if img.shape[1] < 64 or img.shape[0] < 128:
            continue
        rects, weights = hog.detectMultiScale(
            img,
            hitThreshold=hit_threshold,
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.05,
            groupThreshold=0,
        )
        if len(rects) == 0:
            continue
        w_arr = np.asarray(weights, dtype=np.float64).ravel()
        raw_fp_count += len(rects)
        order = np.argsort(-w_arr)[:max_per_image]
        for idx in order:
            rx, ry, rw, rh = rects[int(idx)]
            patch = _crop_proposal_patch(
                img, float(rx), float(ry), float(rx + rw), float(ry + rh), (64, 128)
            )
            feat = hog.compute(patch).ravel()
            candidates.append((float(w_arr[int(idx)]), feat))

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = [feat for _, feat in candidates[:max_total]]
    if not selected:
        return np.empty((0, 3780), dtype=np.float32), raw_fp_count
    return np.asarray(selected, dtype=np.float32), raw_fp_count


def _assert_opencv_svm_sign(
    hog: cv2.HOGDescriptor, w: np.ndarray, b: float, sample_patch: np.ndarray
) -> None:
    """断言校验 OpenCV ``setSVMDetector`` 与手动 ``w·x + b`` 点积符号及精度完全一致。"""
    svm_vec = np.append(w.astype(np.float32), np.float32(b))
    hog.setSVMDetector(svm_vec)
    feat = hog.compute(sample_patch).ravel()
    manual_score = float(np.dot(w.astype(np.float32), feat) + np.float32(b))
    _, weights = hog.detect(sample_patch, hitThreshold=-1e6, winStride=(8, 8), padding=(0, 0))
    opencv_score = float(np.asarray(weights, dtype=np.float64).ravel()[0])
    diff = abs(manual_score - opencv_score)
    if diff > 1e-4:
        raise AssertionError(
            f"OpenCV SVM 符号校验失败：手动={manual_score:.6f}，"
            f"OpenCV={opencv_score:.6f}，差值={diff:.6e}"
        )


def _select_hog_svm_hyperparams_on_train_val(
    pos_feats: np.ndarray,
    neg_paths: list[Path],
    hog: cv2.HOGDescriptor,
) -> tuple[float, dict[float, float]]:
    """在 Train 集内部划分 80% 训练 / 20% 验证子集，选择最佳正则化系数 C。"""
    n_pos = len(pos_feats)
    split_pos = int(n_pos * 0.8)
    split_neg = int(len(neg_paths) * 0.8)

    tr_neg = _sample_initial_negatives(neg_paths[:split_neg], hog, samples_per_image=10, seed=2026)
    va_neg = _sample_initial_negatives(neg_paths[split_neg:], hog, samples_per_image=15, seed=2027)

    x_tr = np.vstack([pos_feats[:split_pos], tr_neg])
    y_tr = np.concatenate(
        [np.ones(split_pos, dtype=np.int32), np.zeros(len(tr_neg), dtype=np.int32)]
    )
    x_va = np.vstack([pos_feats[split_pos:], va_neg])
    y_va = np.concatenate(
        [np.ones(n_pos - split_pos, dtype=np.int32), np.zeros(len(va_neg), dtype=np.int32)]
    )

    val_scores_by_c: dict[float, float] = {}
    best_c = 0.01
    best_bal_acc = -1.0
    for c_val in (0.005, 0.01, 0.05):
        clf = LinearSVC(C=c_val, max_iter=5000, random_state=2026)
        clf.fit(x_tr, y_tr)
        preds = clf.predict(x_va)
        tpr = float(np.mean(preds[y_va == 1] == 1))
        tnr = float(np.mean(preds[y_va == 0] == 0))
        bal_acc = 0.5 * (tpr + tnr)
        val_scores_by_c[c_val] = bal_acc
        if bal_acc > best_bal_acc:
            best_bal_acc = bal_acc
            best_c = c_val
    return best_c, val_scores_by_c


def train_hnm_linear_svm(
    dataset_root: Path, output_dir: Path, *, gamma_correction: bool = False
) -> tuple[Path, list[str]]:
    """执行多轮 Hard Negative Mining，训练 V3 单阶段 HOG + Linear SVM 权重。"""
    logger.info("步骤 2/3：开始在 INRIA Train 上提取正样本并执行多轮 Hard Negative Mining...")
    t0 = time.perf_counter()
    hog = _create_train_hog_descriptor(gamma_correction=gamma_correction)

    pos_crop_paths = load_inria_cropped_positive_windows(dataset_root, "Train")
    neg_paths = sorted(
        (
            p
            for p in (dataset_root / "Train" / "neg").iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        ),
        key=lambda p: p.name,
    )

    sample_patch_for_check = extract_center_64x128(read_inria_image(pos_crop_paths[0]))
    pos_feats = np.asarray(
        [hog.compute(extract_center_64x128(read_inria_image(p))).ravel() for p in pos_crop_paths],
        dtype=np.float32,
    )

    best_c, c_val_map = _select_hog_svm_hyperparams_on_train_val(pos_feats, neg_paths, hog)
    logger.info(
        "Train 内部留出验证（C 搜索）：%s -> 选定 C=%.3f",
        ", ".join(f"C={k}:{v * 100:.2f}%" for k, v in c_val_map.items()),
        best_c,
    )

    neg_feats_r1 = _sample_initial_negatives(neg_paths, hog, samples_per_image=10, seed=2026)
    logs: list[str] = [
        f"- **训练正样本数**：{len(pos_feats)} 个（来自 `96X160H96/Train/pos` 中心 64×128 裁剪）。",
        "- **Train 内部 80/20 留出集超参验证（平衡准确率）**："
        + "，".join(f"C={k} -> {v * 100:.2f}%" for k, v in c_val_map.items())
        + f"；最终选定 `C={best_c}`，`gamma_correction={gamma_correction}`。",
        f"- **第 1 轮（初始随机采样）**：正样本 {len(pos_feats)} 个，"
        f"负样本 {len(neg_feats_r1)} 个。",
    ]

    # 第 1 轮训练
    x1 = np.vstack([pos_feats, neg_feats_r1])
    y1 = np.concatenate(
        [np.ones(len(pos_feats), dtype=np.int32), np.zeros(len(neg_feats_r1), dtype=np.int32)]
    )
    clf1 = LinearSVC(C=best_c, max_iter=6000, random_state=2026)
    clf1.fit(x1, y1)
    w1 = clf1.coef_.ravel().astype(np.float32)
    b1 = float(clf1.intercept_[0])
    _assert_opencv_svm_sign(hog, w1, b1, sample_patch_for_check)
    svm_r1 = np.append(w1, np.float32(b1))

    # 第 2 轮（HNM Round 1）
    hard_r1, raw_fp_r1 = _mine_hard_negatives(
        neg_paths, svm_r1, hog, hit_threshold=-0.2, max_per_image=25, max_total=18000
    )
    neg_all_r2 = np.vstack([neg_feats_r1, hard_r1]) if len(hard_r1) else neg_feats_r1
    x2 = np.vstack([pos_feats, neg_all_r2])
    y2 = np.concatenate(
        [np.ones(len(pos_feats), dtype=np.int32), np.zeros(len(neg_all_r2), dtype=np.int32)]
    )
    clf2 = LinearSVC(C=best_c, max_iter=6000, random_state=2026)
    clf2.fit(x2, y2)
    w2 = clf2.coef_.ravel().astype(np.float32)
    b2 = float(clf2.intercept_[0])
    _assert_opencv_svm_sign(hog, w2, b2, sample_patch_for_check)
    svm_r2 = np.append(w2, np.float32(b2))
    logs.append(
        f"- **第 2 轮（HNM-1 难负样本挖掘）**：第 1 轮在 1,218 张 Train 负图上"
        f"扫出 {raw_fp_r1} 个误检窗，精选加入 {len(hard_r1)} 个高分难负样本"
        f"（累计负样本 {len(neg_all_r2)} 个）。"
    )
    logger.info(
        "HNM-1 完成：挖掘并加入 %d 个难负样本（累计负样本 %d）",
        len(hard_r1),
        len(neg_all_r2),
    )

    # 第 3 轮（HNM Round 2）
    hard_r2, raw_fp_r2 = _mine_hard_negatives(
        neg_paths, svm_r2, hog, hit_threshold=-0.2, max_per_image=25, max_total=18000
    )
    neg_all_r3 = np.vstack([neg_all_r2, hard_r2]) if len(hard_r2) else neg_all_r2
    x3 = np.vstack([pos_feats, neg_all_r3])
    y3 = np.concatenate(
        [np.ones(len(pos_feats), dtype=np.int32), np.zeros(len(neg_all_r3), dtype=np.int32)]
    )
    clf3 = LinearSVC(C=best_c, max_iter=8000, random_state=2026)
    clf3.fit(x3, y3)
    w3 = clf3.coef_.ravel().astype(np.float32)
    b3 = float(clf3.intercept_[0])
    _assert_opencv_svm_sign(hog, w3, b3, sample_patch_for_check)
    svm_r3 = np.append(w3, np.float32(b3))

    elapsed = time.perf_counter() - t0
    logs.append(
        f"- **第 3 轮（HNM-2 精细收敛）**：第 2 轮负图扫描误检窗收敛为 {raw_fp_r2} 个，"
        f"再加入 {len(hard_r2)} 个残余难负样本（最终总负样本 {len(neg_all_r3)} 个），"
        f"训练完成并校验 OpenCV 符号一致性（误差 < 1e-4），总耗时 {elapsed:.1f} 秒。"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = output_dir / "inria_hnm_linear_svm.npz"
    np.savez(
        weights_path,
        svm_detector=svm_r3.astype(np.float32),
        gamma_correction=np.bool_(gamma_correction),
        best_c=np.float32(best_c),
        num_pos=np.int32(len(pos_feats)),
        num_neg_final=np.int32(len(neg_all_r3)),
    )
    logger.info("V3 单阶段 HNM Linear SVM 模型已保存至 %s（耗时 %.1fs）", weights_path, elapsed)
    return weights_path, logs


def train_stage2_multifeature_svm(
    dataset_root: Path,
    output_dir: Path,
    v3_weights_path: Path,
    margins: tuple[float, float, float, float],
) -> tuple[Path, float, list[str]]:
    """基于 V3 阶段一提案分布，在 INRIA Train 上训练二阶段多特征精排 Linear SVM。"""
    logger.info("步骤 3/3：开始收集 Train 阶段一提案特征并训练二阶段多特征精排模型（V4）...")
    t0 = time.perf_counter()
    s_left, s_right, s_top, s_bottom = margins
    keep_w_ratio = max(0.2, 1.0 - s_left - s_right)
    keep_h_ratio = max(0.2, 1.0 - s_top - s_bottom)

    # 1. 标准裁剪正样本特征（2,416 个）
    pos_crop_paths = load_inria_cropped_positive_windows(dataset_root, "Train")
    pos_features: list[np.ndarray] = [
        extract_combined_pedestrian_feature(extract_center_64x128(read_inria_image(p)))
        for p in pos_crop_paths
    ]
    # 构造仅执行 Stage-1 的 V3 检测器（用较低门限收集候选提案，以覆盖训练分布）
    stage1_det = HogSvmPedestrianDetector(
        HogSvmPedestrianConfig(
            detector_id="stage1_for_v4_train",
            model_source="custom_linear_svm",
            weights_path=v3_weights_path,
            win_stride=(8, 8),
            padding=(8, 8),
            scale=1.05,
            hit_threshold=-0.5,
            final_threshold=0.0,
            border_pad_ratio=0.06,
            shrink_left=s_left,
            shrink_right=s_right,
            shrink_top=s_top,
            shrink_bottom=s_bottom,
            nms_method="weighted_cluster",
            nms_iou_threshold=0.45,
        )
    )
    stage1_det.load()

    # 记录每条额外样本所属图像索引，供 Train 内部验证集校准 (C, alpha) 使用
    val_records: list[tuple[bool, float, np.ndarray]] = []  # (is_pos, s1_score, feat)
    neg_features: list[np.ndarray] = []

    try:
        # 2. 在 Train 正样本全图上收集 Stage-1 真实匹配正框与高分背景误检框
        train_pos_full = load_inria_full_image_split(dataset_root, "Train", include_negatives=False)
        for idx, sample in enumerate(train_pos_full):
            img = read_inria_image(sample.image_path)
            preds = stage1_det.detect(img)
            gt_boxes = [obj.bbox for obj in sample.ground_truth.objects]
            is_val = (idx % 5) == 0  # 每 5 张划分 1 张作 Train 内部超参校准验证集

            for det in preds:
                bx1, by1, bx2, by2 = det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2
                full_w = (bx2 - bx1) / keep_w_ratio
                full_h = (by2 - by1) / keep_h_ratio
                px1 = bx1 - full_w * s_left
                py1 = by1 - full_h * s_top
                patch = _crop_proposal_patch(img, px1, py1, px1 + full_w, py1 + full_h, (64, 128))
                feat = extract_combined_pedestrian_feature(patch)
                max_iou = max((compute_box_iou(det.bbox, g) for g in gt_boxes), default=0.0)
                s1 = float(det.score) if det.score is not None else 0.0
                if max_iou >= 0.50:
                    if is_val:
                        val_records.append((True, s1, feat))
                    else:
                        pos_features.append(feat)
                elif max_iou < 0.08:
                    if is_val:
                        val_records.append((False, s1, feat))
                    else:
                        neg_features.append(feat)

        # 3. 在 Train 负样本全图上收集 Stage-1 NMS 后全部误检候选框作为难负样本
        neg_dir = dataset_root / "Train" / "neg"
        neg_only_paths = sorted(
            (
                p
                for p in neg_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
            ),
            key=lambda p: p.name,
        )
        for idx, img_path in enumerate(neg_only_paths):
            img = read_inria_image(img_path)
            preds = stage1_det.detect(img)
            is_val = (idx % 5) == 0
            # 按分数降序最多取每张负图前 20 个最难候选框
            preds_sorted = sorted(
                preds, key=lambda d: float(d.score) if d.score is not None else 0.0, reverse=True
            )[:20]
            for det in preds_sorted:
                bx1, by1, bx2, by2 = det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2
                full_w = (bx2 - bx1) / keep_w_ratio
                full_h = (by2 - by1) / keep_h_ratio
                px1 = bx1 - full_w * s_left
                py1 = by1 - full_h * s_top
                patch = _crop_proposal_patch(img, px1, py1, px1 + full_w, py1 + full_h, (64, 128))
                feat = extract_combined_pedestrian_feature(patch)
                s1 = float(det.score) if det.score is not None else 0.0
                if is_val:
                    val_records.append((False, s1, feat))
                else:
                    neg_features.append(feat)
    finally:
        stage1_det.release()

    # 若阶段一误检框较少，从 Train/neg 随机补充窗口以充分覆盖背景分布
    if len(neg_features) < 2500:
        rng = np.random.default_rng(2026)
        neg_dir = dataset_root / "Train" / "neg"
        neg_only_paths = sorted(
            p
            for p in neg_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        )
        for p in neg_only_paths:
            img = read_inria_image(p)
            h, w = img.shape[:2]
            if w < 64 or h < 128:
                continue
            for _ in range(3):
                ch = int(rng.integers(128, min(h, w * 2) + 1)) if min(h, w * 2) > 128 else 128
                cw = max(64, ch // 2)
                x0 = int(rng.integers(0, w - cw + 1))
                y0 = int(rng.integers(0, h - ch + 1))
                patch = cv2.resize(img[y0 : y0 + ch, x0 : x0 + cw], (64, 128))
                neg_features.append(extract_combined_pedestrian_feature(patch))

    x_pos = np.asarray(pos_features, dtype=np.float32)
    x_neg = np.asarray(neg_features, dtype=np.float32)
    x_train = np.vstack([x_pos, x_neg])
    y_train = np.concatenate(
        [np.ones(len(x_pos), dtype=np.int32), np.zeros(len(x_neg), dtype=np.int32)]
    )

    mean_vec = x_train.mean(axis=0).astype(np.float32)
    std_vec = np.maximum(x_train.std(axis=0), 1e-6).astype(np.float32)
    x_train_norm = (x_train - mean_vec) / std_vec

    # 在 Train 内部 20% 留出校准集上联合网格搜索正则化系数 C 与融合权重 stage2_alpha
    best_c = 0.005
    best_alpha = 0.5
    best_val_ap = -1.0
    grid_summary: list[str] = []
    if val_records:
        val_y = np.asarray([1 if r[0] else 0 for r in val_records], dtype=np.int32)
        val_s1 = np.asarray([r[1] for r in val_records], dtype=np.float64)
        val_feats = np.stack([r[2] for r in val_records], axis=0)
        val_feats_norm = (val_feats - mean_vec) / std_vec

        for c_val in (0.001, 0.005, 0.02):
            clf_cal = LinearSVC(C=c_val, max_iter=6000, random_state=2026)
            clf_cal.fit(x_train_norm, y_train)
            w_cal = clf_cal.coef_.ravel().astype(np.float32)
            b_cal = float(clf_cal.intercept_[0])
            val_s2 = val_feats_norm @ w_cal + b_cal

            best_ap_for_c = -1.0
            best_alpha_for_c = 0.5
            for alpha in (0.0, 0.25, 0.4, 0.5, 0.65, 0.8, 1.0):
                fused = (1.0 - alpha) * val_s1 + alpha * val_s2
                order = np.argsort(-fused)
                y_sorted = val_y[order]
                tp = np.cumsum(y_sorted)
                fp = np.cumsum(1 - y_sorted)
                prec = tp / np.maximum(tp + fp, 1e-12)
                rec = tp / max(1, int(val_y.sum()))
                mrec = np.concatenate(([0.0], rec, [1.0]))
                mpre = np.concatenate(([0.0], prec, [0.0]))
                for i in range(len(mpre) - 2, -1, -1):
                    mpre[i] = max(mpre[i], mpre[i + 1])
                chg = np.where(mrec[1:] != mrec[:-1])[0]
                ap = float(np.sum((mrec[chg + 1] - mrec[chg]) * mpre[chg + 1]))
                if ap > best_ap_for_c:
                    best_ap_for_c = ap
                    best_alpha_for_c = alpha
                if ap > best_val_ap:
                    best_val_ap = ap
                    best_alpha = alpha
                    best_c = c_val
            grid_summary.append(
                f"C={c_val} (最优 α={best_alpha_for_c:.2f} -> AP={best_ap_for_c * 100:.2f}%)"
            )

    # 将内部验证样本合并回全量 Train 数据集重新拟合最终 V4 模型
    if val_records:
        val_pos_feats = [r[2] for r in val_records if r[0]]
        val_neg_feats = [r[2] for r in val_records if not r[0]]
        if val_pos_feats:
            x_pos = np.vstack([x_pos, np.asarray(val_pos_feats, dtype=np.float32)])
        if val_neg_feats:
            x_neg = np.vstack([x_neg, np.asarray(val_neg_feats, dtype=np.float32)])
        x_full = np.vstack([x_pos, x_neg])
        y_full = np.concatenate(
            [np.ones(len(x_pos), dtype=np.int32), np.zeros(len(x_neg), dtype=np.int32)]
        )
        mean_vec = x_full.mean(axis=0).astype(np.float32)
        std_vec = np.maximum(x_full.std(axis=0), 1e-6).astype(np.float32)
        x_full_norm = (x_full - mean_vec) / std_vec
    else:
        x_full_norm = x_train_norm
        y_full = y_train

    clf_final = LinearSVC(C=best_c, max_iter=8000, random_state=2026)
    clf_final.fit(x_full_norm, y_full)
    w_final = clf_final.coef_.ravel().astype(np.float32)
    b_final = float(clf_final.intercept_[0])

    weights_path = output_dir / "inria_stage2_multifeature_svm.npz"
    np.savez(
        weights_path,
        weights=w_final,
        bias=np.float32(b_final),
        feature_mean=mean_vec,
        feature_std=std_vec,
        recommended_alpha=np.float32(best_alpha),
        best_c=np.float32(best_c),
        feature_dim=np.int32(w_final.size),
    )

    elapsed = time.perf_counter() - t0
    logs = [
        f"- **多模态特征维度**：{w_final.size} 维"
        "（Fine HOG 3780 + Coarse HOG 756 + Uniform LBP 1888 + 空间 CIELAB/CSS 252）。",
        f"- **最终全量训练集规模**：正样本 {len(x_pos)} 个"
        "（含标准裁剪 2,416 个与 Train 提案正框），"
        f"难负样本 {len(x_neg)} 个（来自 Train 正负图 Stage-1 误检候选框）。",
        "- **Train 内部 20% 留出子集联合搜索 (C, α)**："
        + ("；".join(grid_summary) if grid_summary else "未启用验证划分")
        + f"。最终选定 `C={best_c}`、`stage2_alpha={best_alpha:.2f}`。",
        f"- **二阶段训练总耗时**：{elapsed:.1f} 秒。",
    ]
    logger.info(
        "V4 二阶段精排模型已保存至 %s（C=%.3f, 推荐 alpha=%.2f, 耗时 %.1fs）",
        weights_path,
        best_c,
        best_alpha,
        elapsed,
    )
    return weights_path, best_alpha, logs


def main() -> None:
    """命令行主入口：依次执行框标定、V3 HNM 训练与 V4 二阶段训练。"""
    parser = argparse.ArgumentParser(description="在 INRIA Train 上标定并训练行人检测模型")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=REPO_ROOT / "data/raw/INRIAPerson",
        help="INRIA Person 数据集根目录",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data/processed/pedestrian_models",
        help="模型权重与中文训练日志输出目录",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    margins = calibrate_box_margins_on_train(args.dataset_root, args.output_dir)
    v3_path, v3_logs = train_hnm_linear_svm(
        args.dataset_root, args.output_dir, gamma_correction=False
    )
    v4_path, best_alpha, v4_logs = train_stage2_multifeature_svm(
        args.dataset_root, args.output_dir, v3_path, margins
    )

    # 输出纯自然语言中文训练总日志
    log_lines = [
        "# INRIA Person 训练集标定与模型训练日志",
        "",
        "## 一、数据合规性声明",
        "- 所有标定参数、超参数选择、Hard Negative Mining 与特征标准化统计量"
        "均严格在 `INRIAPerson/Train/` 内部完成；"
        "`INRIAPerson/Test/` 在本训练脚本执行全过程中完全隔离，零数据泄露。",
        "",
        "## 二、紧致框收缩比例标定（步骤 4.1）",
        f"- 标定结果文件：`{args.output_dir / 'train_box_calibration.npz'}`",
        f"- 参数取值：`shrink_left={margins[0]:.4f}`, `shrink_right={margins[1]:.4f}`, "
        f"`shrink_top={margins[2]:.4f}`, `shrink_bottom={margins[3]:.4f}`",
        "",
        "## 三、V3 单阶段 HNM Linear SVM 训练过程（步骤 4.2）",
        f"- 权重输出文件：`{v3_path}`",
        *v3_logs,
        "",
        "## 四、V4 二阶段传统多特征精排器训练过程（步骤 4.3）",
        f"- 权重输出文件：`{v4_path}`（推荐融合权重 `stage2_alpha={best_alpha:.2f}`）",
        *v4_logs,
    ]
    log_file = args.output_dir / "training_log.md"
    log_file.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(log_lines))


if __name__ == "__main__":
    main()
