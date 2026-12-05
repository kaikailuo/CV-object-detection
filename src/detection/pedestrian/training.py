"""INRIA Train stage1/HNM and HOG+LBP+LAB stage2 training; no bundled weights."""

import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.svm import LinearSVC

from src.configuration import load_config
from src.datasets.inria_person import (
    configured_full_images,
    configured_positive_crops,
    extract_center_64x128,
    read_inria_image,
)
from src.detection.pedestrian.detector import HogSvmPedestrianDetector, _crop_proposal_patch
from src.detection.pedestrian.features import FeatureExtractor, create_hog
from src.detection.pedestrian.presets import make_detector_config
from src.postprocessing.nms import compute_box_iou

logger = logging.getLogger(__name__)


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
    scan: dict | None = None,
) -> tuple[np.ndarray, int]:
    """使用当前 SVM 检测器扫描 Train 负样本全图，挖掘最难误检窗口特征。"""
    if scan is None:
        raise ValueError("HNM scan configuration is required")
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
            winStride=tuple(scan["win_stride"]),
            padding=tuple(scan["padding"]),
            scale=scan["scale"],
            groupThreshold=scan["group_threshold"],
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
    options: dict,
    seed: int,
    solver: dict,
) -> tuple[float, dict[float, float]]:
    """在 Train 集内部划分 80% 训练 / 20% 验证子集，选择最佳正则化系数 C。"""
    n_pos = len(pos_feats)
    split_pos = int(n_pos * options["train_fraction"])
    split_neg = int(len(neg_paths) * options["train_fraction"])

    tr_neg = _sample_initial_negatives(
        neg_paths[:split_neg],
        hog,
        samples_per_image=options["initial_samples_per_image"],
        seed=seed,
    )
    va_neg = _sample_initial_negatives(
        neg_paths[split_neg:],
        hog,
        samples_per_image=options["validation_samples_per_image"],
        seed=options["validation_seed"],
    )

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
    for c_val in options["c_candidates"]:
        clf = LinearSVC(
            **solver, C=c_val, max_iter=options["validation_max_iter"], random_state=seed
        )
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
    dataset_root: Path, output_dir: Path, settings: dict, dataset: dict | None = None
):
    dataset = dataset or load_config("dataset")["datasets"]["inria"]
    options = settings["training"]["stage1"]
    seed = settings["training"]["seed"]
    gamma = settings["hog"]["gamma_correction"]
    hog = create_hog(settings["hog"], gamma_correction=gamma)
    pos_paths = configured_positive_crops(dataset_root, dataset, "Train")
    neg_paths = sorted(
        p
        for p in (dataset_root / dataset["train_negative"]).iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )
    if not pos_paths or not neg_paths:
        raise ValueError("Stage1 requires INRIA Train positive crops and negative images")
    sample_patch = extract_center_64x128(read_inria_image(pos_paths[0]))
    pos = np.asarray(
        [hog.compute(extract_center_64x128(read_inria_image(p))).ravel() for p in pos_paths],
        dtype=np.float32,
    )
    best_c, validation = _select_hog_svm_hyperparams_on_train_val(
        pos, neg_paths, hog, options, seed, settings["training"]["linear_svc"]
    )
    negatives = _sample_initial_negatives(
        neg_paths, hog, samples_per_image=options["initial_samples_per_image"], seed=seed
    )
    if not len(negatives):
        raise ValueError("Stage1 sampled no negative windows")
    mining = []
    vector = None
    for index, iterations in enumerate(options["fit_max_iter"]):
        if index:
            assert vector is not None
            spec = options["hnm"]
            hard, raw_count = _mine_hard_negatives(
                neg_paths,
                vector,
                hog,
                hit_threshold=spec["hit_threshold"],
                max_per_image=spec["max_per_image"],
                max_total=spec["max_total"],
                scan=spec,
            )
            if len(hard):
                negatives = np.vstack([negatives, hard])
            mining.append({"round": index, "raw_candidates": raw_count, "selected": len(hard)})
        x = np.vstack([pos, negatives])
        y = np.concatenate(
            [np.ones(len(pos), dtype=np.int32), np.zeros(len(negatives), dtype=np.int32)]
        )
        classifier = LinearSVC(
            **settings["training"]["linear_svc"], C=best_c, max_iter=iterations, random_state=seed
        )
        classifier.fit(x, y)
        weights = classifier.coef_.ravel().astype(np.float32)
        bias = float(classifier.intercept_[0])
        _assert_opencv_svm_sign(hog, weights, bias, sample_patch)
        vector = np.append(weights, np.float32(bias))
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / settings["artifacts"]["stage1"]
    np.savez(
        path,
        svm_detector=vector.astype(np.float32),
        gamma_correction=np.bool_(gamma),
        best_c=np.float32(best_c),
        num_pos=np.int32(len(pos)),
        num_neg_final=np.int32(len(negatives)),
        hog_schema=json.dumps(settings["hog"], sort_keys=True),
    )
    return path, {
        "selected_c": best_c,
        "validation_balanced_accuracy": validation,
        "mining": mining,
    }


def train_stage2_multifeature_svm(
    dataset_root: Path,
    output_dir: Path,
    stage1_weights_path: Path,
    margins: tuple[float, float, float, float],
    settings: dict,
    dataset: dict | None = None,
) -> tuple[Path, float, list[str]]:
    """基于 第一阶段 阶段一提案分布，在 INRIA Train 上训练二阶段多特征精排 Linear SVM。"""
    logger.info("步骤 3/3：开始收集 Train 阶段一提案特征并训练二阶段多特征精排模型（enhanced）...")
    dataset = dataset or load_config("dataset")["datasets"]["inria"]
    options = settings["training"]["stage2"]
    seed = settings["training"]["seed"]
    extract_feature = FeatureExtractor(settings["features"]).extract
    t0 = time.perf_counter()
    s_left, s_right, s_top, s_bottom = margins
    keep_w_ratio = max(options["minimum_retained_ratio"], 1.0 - s_left - s_right)
    keep_h_ratio = max(options["minimum_retained_ratio"], 1.0 - s_top - s_bottom)

    # 1. 标准裁剪正样本特征（2,416 个）
    pos_crop_paths = configured_positive_crops(dataset_root, dataset, "Train")
    pos_features: list[np.ndarray] = [
        extract_feature(extract_center_64x128(read_inria_image(p))) for p in pos_crop_paths
    ]
    # 构造仅执行 Stage-1 的 第一阶段 检测器（用较低门限收集候选提案，以覆盖训练分布）
    stage1_det = HogSvmPedestrianDetector(
        make_detector_config(
            settings,
            options["proposal_detector"],
            detector_id="stage1_for_enhanced_train",
            model_source="custom_linear_svm",
            weights_path=stage1_weights_path,
            shrink_left=s_left,
            shrink_right=s_right,
            shrink_top=s_top,
            shrink_bottom=s_bottom,
        )
    )
    stage1_det.load()

    # 记录每条额外样本所属图像索引，供 Train 内部验证集校准 (C, alpha) 使用
    val_records: list[tuple[bool, float, np.ndarray]] = []  # (is_pos, s1_score, feat)
    neg_features: list[np.ndarray] = []

    try:
        # 2. 在 Train 正样本全图上收集 Stage-1 真实匹配正框与高分背景误检框
        train_pos_full = configured_full_images(
            dataset_root, dataset, "Train", include_negatives=False
        )
        for idx, sample in enumerate(train_pos_full):
            img = read_inria_image(sample.image_path)
            preds = stage1_det.detect(img)
            gt_boxes = [obj.bbox for obj in sample.ground_truth.objects]
            is_val = (
                idx % options["validation_every_n_images"]
            ) == 0  # 每 5 张划分 1 张作 Train 内部超参校准验证集

            for det in preds:
                bx1, by1, bx2, by2 = det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2
                full_w = (bx2 - bx1) / keep_w_ratio
                full_h = (by2 - by1) / keep_h_ratio
                px1 = bx1 - full_w * s_left
                py1 = by1 - full_h * s_top
                patch = _crop_proposal_patch(img, px1, py1, px1 + full_w, py1 + full_h, (64, 128))
                feat = extract_feature(patch)
                max_iou = max((compute_box_iou(det.bbox, g) for g in gt_boxes), default=0.0)
                s1 = float(det.score) if det.score is not None else 0.0
                if max_iou >= options["positive_iou"]:
                    if is_val:
                        val_records.append((True, s1, feat))
                    else:
                        pos_features.append(feat)
                elif max_iou < options["negative_iou"]:
                    if is_val:
                        val_records.append((False, s1, feat))
                    else:
                        neg_features.append(feat)

        # 3. 在 Train 负样本全图上收集 Stage-1 NMS 后全部误检候选框作为难负样本
        neg_dir = dataset_root / dataset["train_negative"]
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
            is_val = (idx % options["validation_every_n_images"]) == 0
            # 按分数降序最多取每张负图前 20 个最难候选框
            preds_sorted = sorted(
                preds, key=lambda d: float(d.score) if d.score is not None else 0.0, reverse=True
            )[: options["max_negative_proposals_per_image"]]
            for det in preds_sorted:
                bx1, by1, bx2, by2 = det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2
                full_w = (bx2 - bx1) / keep_w_ratio
                full_h = (by2 - by1) / keep_h_ratio
                px1 = bx1 - full_w * s_left
                py1 = by1 - full_h * s_top
                patch = _crop_proposal_patch(img, px1, py1, px1 + full_w, py1 + full_h, (64, 128))
                feat = extract_feature(patch)
                s1 = float(det.score) if det.score is not None else 0.0
                if is_val:
                    val_records.append((False, s1, feat))
                else:
                    neg_features.append(feat)
    finally:
        stage1_det.release()

    # 若阶段一误检框较少，从 Train/neg 随机补充窗口以充分覆盖背景分布
    if len(neg_features) < options["fallback_when_negatives_below"]:
        rng = np.random.default_rng(seed)
        neg_dir = dataset_root / dataset["train_negative"]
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
            for _ in range(options["fallback_samples_per_image"]):
                ch = int(rng.integers(128, min(h, w * 2) + 1)) if min(h, w * 2) > 128 else 128
                cw = max(64, ch // 2)
                x0 = int(rng.integers(0, w - cw + 1))
                y0 = int(rng.integers(0, h - ch + 1))
                patch = cv2.resize(img[y0 : y0 + ch, x0 : x0 + cw], (64, 128))
                neg_features.append(extract_feature(patch))

    x_pos = np.asarray(pos_features, dtype=np.float32)
    x_neg = np.asarray(neg_features, dtype=np.float32)
    x_train = np.vstack([x_pos, x_neg])
    y_train = np.concatenate(
        [np.ones(len(x_pos), dtype=np.int32), np.zeros(len(x_neg), dtype=np.int32)]
    )

    mean_vec = x_train.mean(axis=0).astype(np.float32)
    std_vec = np.maximum(x_train.std(axis=0), settings["features"]["standardization_floor"]).astype(
        np.float32
    )
    x_train_norm = (x_train - mean_vec) / std_vec

    # 在 Train 内部 20% 留出校准集上联合网格搜索正则化系数 C 与融合权重 stage2_alpha
    best_c = options["fallback_c"]
    best_alpha = options["fallback_alpha"]
    best_val_ap = -1.0
    grid_summary: list[str] = []
    if val_records and len({r[0] for r in val_records}) < 2:
        raise ValueError("Stage2 internal calibration requires positive and negative proposals")
    if val_records:
        val_y = np.asarray([1 if r[0] else 0 for r in val_records], dtype=np.int32)
        val_s1 = np.asarray([r[1] for r in val_records], dtype=np.float64)
        val_feats = np.stack([r[2] for r in val_records], axis=0)
        val_feats_norm = (val_feats - mean_vec) / std_vec

        for c_val in options["c_candidates"]:
            clf_cal = LinearSVC(
                **settings["training"]["linear_svc"],
                C=c_val,
                max_iter=options["validation_max_iter"],
                random_state=seed,
            )
            clf_cal.fit(x_train_norm, y_train)
            w_cal = clf_cal.coef_.ravel().astype(np.float32)
            b_cal = float(clf_cal.intercept_[0])
            val_s2 = val_feats_norm @ w_cal + b_cal

            best_ap_for_c = -1.0
            best_alpha_for_c = 0.5
            for alpha in options["alpha_candidates"]:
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

    # 将内部验证样本合并回全量 Train 数据集重新拟合最终 enhanced 模型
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
        std_vec = np.maximum(
            x_full.std(axis=0), settings["features"]["standardization_floor"]
        ).astype(np.float32)
        x_full_norm = (x_full - mean_vec) / std_vec
    else:
        x_full_norm = x_train_norm
        y_full = y_train

    clf_final = LinearSVC(
        **settings["training"]["linear_svc"],
        C=best_c,
        max_iter=options["final_max_iter"],
        random_state=seed,
    )
    clf_final.fit(x_full_norm, y_full)
    w_final = clf_final.coef_.ravel().astype(np.float32)
    b_final = float(clf_final.intercept_[0])

    weights_path = output_dir / settings["artifacts"]["stage2"]
    np.savez(
        weights_path,
        weights=w_final,
        bias=np.float32(b_final),
        feature_mean=mean_vec,
        feature_std=std_vec,
        recommended_alpha=np.float32(best_alpha),
        best_c=np.float32(best_c),
        feature_dim=np.int32(w_final.size),
        feature_schema=json.dumps(settings["features"], sort_keys=True),
        fusion_calibrated=np.bool_(bool(val_records)),
    )

    elapsed = time.perf_counter() - t0
    logs = [
        f"Feature dimension: {w_final.size}; positive samples: {len(x_pos)}; "
        f"negative samples: {len(x_neg)}",
        f"Standard cropped positives: {len(pos_crop_paths)}; internal calibration: {grid_summary}",
        f"C={best_c}; alpha={best_alpha}; proposal calibration used={bool(val_records)}; "
        f"seconds={elapsed}",
    ]
    logger.info(
        "enhanced 二阶段精排模型已保存至 %s（C=%.3f, 推荐 alpha=%.2f, 耗时 %.1fs）",
        weights_path,
        best_c,
        best_alpha,
        elapsed,
    )
    return weights_path, best_alpha, logs
