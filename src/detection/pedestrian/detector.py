"""基于 HOG + Linear SVM 的传统行人检测器适配器（OpenCV 实现封装）。

本模块将 OpenCV ``cv2.HOGDescriptor`` 及线性 SVM 行人分类器封装为符合仓库
``Detector`` 协议的组件，支持：
1. 第三方预训练基线（OpenCV Default 64×128 / Daimler 48×96）；
2. 自训练 INRIA 线性 SVM 权重加载（保持 OpenCV C++ 滑窗与金字塔加速推理）；
3. 内部专属图像预处理（Gamma 压缩 / LAB-CLAHE / 高斯对比，默认关闭，不污染公共帧）；
4. 分辨率自适应缩放与图像边缘反射填充，并在返回前严格还原至原图半开像素坐标；
5. 基于训练集标定的滑窗外边距紧致收缩校准；
6. 同类内部 NMS / 加权框聚合以及可选的传统多特征（HOG+LBP+LAB）二阶段精排。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from src.core.models import BoundingBox, Detection, Image, validate_image
from src.detection.pedestrian.features import LinearSVMVerifier, create_hog
from src.postprocessing.nms import greedy_nms, weighted_box_cluster_nms

ModelSource = Literal["opencv_default", "opencv_daimler", "custom_linear_svm"]
PreprocessMode = Literal["none", "gamma", "clahe_lab", "gaussian"]
InternalNmsMethod = Literal["none", "greedy", "weighted_cluster"]

# 预先构造平方根 Gamma 压缩查找表，加速 8 位灰度/BGR 亮度压缩
_SQRT_GAMMA_LUT = np.clip(
    np.round(255.0 * np.power(np.arange(256, dtype=np.float32) / 255.0, 0.5)),
    0,
    255,
).astype(np.uint8)


@dataclass(frozen=True)
class HogSvmPedestrianConfig:
    """HOG + Linear SVM 行人检测器配置参数。"""

    detector_id: str = "hog_svm_pedestrian"
    model_source: ModelSource = "opencv_default"
    weights_path: Path | None = None
    hog_config: dict | None = None
    feature_config: dict | None = None

    # OpenCV HOG 多尺度滑窗搜索参数
    win_stride: tuple[int, int] = (8, 8)
    padding: tuple[int, int] = (8, 8)
    scale: float = 1.05
    hit_threshold: float = 0.0
    final_threshold: float = 2.0
    use_meanshift_grouping: bool = False
    gamma_correction: bool = False
    minimum_retained_ratio: float = 0.2
    l2_hys_threshold: float = 0.2

    # 检测器专属预处理与几何输入控制（内部完成，输出还原原图坐标）
    preprocess_mode: PreprocessMode = "none"
    upsample_min_height: int | None = None
    max_image_width: int | None = None
    border_pad_ratio: float = 0.0

    # 紧致边界框收缩校准比例（针对 64×128 含留白训练窗口映射到真实紧致人体框）
    shrink_left: float = 0.0
    shrink_right: float = 0.0
    shrink_top: float = 0.0
    shrink_bottom: float = 0.0

    # 候选框后处理与可选二阶段多特征精排
    nms_method: InternalNmsMethod = "none"
    nms_iou_threshold: float = 0.45
    stage2_verifier_path: Path | None = None
    stage2_alpha: float = 0.5
    stage2_min_score: float | None = None


def create_opencv_default_baseline_config(
    *, detector_id: str = "hog_svm_baseline"
) -> HogSvmPedestrianConfig:
    """创建 免训练 OpenCV 官方默认基线配置（关闭一切自定义校准与专属预处理）。"""
    return HogSvmPedestrianConfig(
        detector_id=detector_id,
        model_source="opencv_default",
        win_stride=(8, 8),
        padding=(8, 8),
        scale=1.05,
        hit_threshold=0.0,
        final_threshold=2.0,
        use_meanshift_grouping=False,
        gamma_correction=False,
        preprocess_mode="none",
        nms_method="none",
    )


def create_opencv_daimler_baseline_config(
    *, detector_id: str = "hog_svm_daimler"
) -> HogSvmPedestrianConfig:
    """创建 OpenCV Daimler 48×96 第三方对照基线配置。"""
    return HogSvmPedestrianConfig(
        detector_id=detector_id,
        model_source="opencv_daimler",
        win_stride=(8, 8),
        padding=(8, 8),
        scale=1.05,
        hit_threshold=0.0,
        final_threshold=2.0,
        use_meanshift_grouping=False,
        gamma_correction=False,
        preprocess_mode="none",
        nms_method="none",
    )


def _apply_detector_preprocessing(image: Image, mode: PreprocessMode) -> Image:
    """对检测器内部工作副本执行专属像素预处理，不修改调用方传入的原图。"""
    if mode == "none":
        return image
    if mode == "gamma":
        return cv2.LUT(image, _SQRT_GAMMA_LUT)
    if mode == "clahe_lab":
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_chan)
        return cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    if mode == "gaussian":
        return cv2.GaussianBlur(image, (3, 3), 0)
    raise ValueError(f"不支持的预处理模式：{mode!r}")


def _crop_proposal_patch(
    image: Image, x1: float, y1: float, x2: float, y2: float, target_size: tuple[int, int]
) -> Image:
    """从原图中按浮点提案坐标裁剪窗口并缩放到 ``target_size``（支持越界镜像填充）。"""
    img_h, img_w = image.shape[:2]
    ix1 = int(np.floor(x1))
    iy1 = int(np.floor(y1))
    ix2 = int(np.ceil(x2))
    iy2 = int(np.ceil(y2))

    # 若候选滑窗在图像边缘略微越界，采用镜像填充补齐上下文，避免几何畸变
    pad_left = max(0, -ix1)
    pad_top = max(0, -iy1)
    pad_right = max(0, ix2 - img_w)
    pad_bottom = max(0, iy2 - img_h)

    if pad_left or pad_top or pad_right or pad_bottom:
        bordered = cv2.copyMakeBorder(
            image,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_REFLECT_101,
        )
        cx1 = ix1 + pad_left
        cy1 = iy1 + pad_top
        cx2 = ix2 + pad_left
        cy2 = iy2 + pad_top
        patch = bordered[cy1:cy2, cx1:cx2]
    else:
        patch = image[iy1:iy2, ix1:ix2]

    if patch.size == 0:
        return np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
    return cv2.resize(patch, target_size, interpolation=cv2.INTER_LINEAR)


class HogSvmPedestrianDetector:
    """实现仓库 ``Detector`` 协议的 HOG + Linear SVM 行人检测器。"""

    def __init__(self, config: HogSvmPedestrianConfig | None = None) -> None:
        self.config = config if config is not None else create_opencv_default_baseline_config()
        if not self.config.detector_id:
            raise ValueError("detector_id 不能为空")
        self.detector_id = self.config.detector_id
        self._hog: cv2.HOGDescriptor | None = None
        self._stage2_verifier: LinearSVMVerifier | None = None
        self._win_size: tuple[int, int] = (64, 128)
        self._loaded = False

    def load(self) -> None:
        """初始化 OpenCV HOG 描述符、加载 Linear SVM 检测权重及可选二阶段验证器。"""
        cfg = self.config
        if cfg.model_source == "opencv_default":
            win_size = (64, 128)
            hog = cv2.HOGDescriptor(
                _winSize=win_size,
                _blockSize=(16, 16),
                _blockStride=(8, 8),
                _cellSize=(8, 8),
                _nbins=9,
                _derivAperture=1,
                _winSigma=-1.0,
                _histogramNormType=cv2.HOGDescriptor_L2Hys,
                _L2HysThreshold=cfg.l2_hys_threshold,
                _gammaCorrection=cfg.gamma_correction,
                _nlevels=64,
            )
            if cfg.hog_config is not None:
                hog = create_hog(cfg.hog_config, gamma_correction=cfg.gamma_correction)
            hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        elif cfg.model_source == "opencv_daimler":
            win_size = (48, 96)
            hog = cv2.HOGDescriptor(
                _winSize=win_size,
                _blockSize=(16, 16),
                _blockStride=(8, 8),
                _cellSize=(8, 8),
                _nbins=9,
                _derivAperture=1,
                _winSigma=-1.0,
                _histogramNormType=cv2.HOGDescriptor_L2Hys,
                _L2HysThreshold=cfg.l2_hys_threshold,
                _gammaCorrection=cfg.gamma_correction,
                _nlevels=64,
            )
            if cfg.hog_config is not None:
                hog = create_hog(cfg.hog_config, gamma_correction=cfg.gamma_correction)
            hog.setSVMDetector(cv2.HOGDescriptor_getDaimlerPeopleDetector())
        elif cfg.model_source == "custom_linear_svm":
            if cfg.weights_path is None or not cfg.weights_path.is_file():
                raise FileNotFoundError(f"未找到自定义 SVM 权重文件：{cfg.weights_path}")
            with np.load(cfg.weights_path) as data:
                svm_vec = np.asarray(data["svm_detector"], dtype=np.float32).ravel()
                gamma_flag = (
                    bool(np.asarray(data["gamma_correction"]).item())
                    if "gamma_correction" in data
                    else cfg.gamma_correction
                )
            win_size = (64, 128)
            if svm_vec.shape != (3781,):
                raise ValueError(f"自定义 HOG SVM 向量维度应为 3781，实际为 {svm_vec.shape}")
            hog = cv2.HOGDescriptor(
                _winSize=win_size,
                _blockSize=(16, 16),
                _blockStride=(8, 8),
                _cellSize=(8, 8),
                _nbins=9,
                _derivAperture=1,
                _winSigma=-1.0,
                _histogramNormType=cv2.HOGDescriptor_L2Hys,
                _L2HysThreshold=cfg.l2_hys_threshold,
                _gammaCorrection=gamma_flag,
                _nlevels=64,
            )
            if cfg.hog_config is not None:
                hog = create_hog(cfg.hog_config, gamma_correction=gamma_flag)
            hog.setSVMDetector(svm_vec)
        else:
            raise ValueError(f"不支持的模型来源：{cfg.model_source!r}")

        verifier: LinearSVMVerifier | None = None
        if cfg.stage2_verifier_path is not None:
            verifier = LinearSVMVerifier(cfg.stage2_verifier_path, cfg.feature_config)
            verifier.load()

        self._win_size = win_size
        self._hog = hog
        self._stage2_verifier = verifier
        self._loaded = True

    def score_window(self, window_image: Image) -> float:
        """对已裁剪至标准检测窗口大小（如 64×128）的图像块计算决策分数（用于窗口级 FPPW 评测）。"""
        if not self._loaded or self._hog is None:
            raise RuntimeError("HogSvmPedestrianDetector 尚未加载，请先调用 load()")
        validate_image(window_image)
        work = window_image
        if (work.shape[1], work.shape[0]) != self._win_size:
            work = cv2.resize(work, self._win_size, interpolation=cv2.INTER_LINEAR)
        proposal = work
        work = _apply_detector_preprocessing(work, self.config.preprocess_mode)

        # OpenCV detect() 返回 (foundLocations, weights)，传入极低阈值确保返回当前窗口的原始得分
        _, weights = self._hog.detect(
            work,
            hitThreshold=-1e6,
            winStride=(8, 8),
            padding=(0, 0),
        )
        stage1_score = float(np.asarray(weights, dtype=np.float64).ravel()[0])
        if self._stage2_verifier is None:
            return stage1_score
        # Production refinement samples the original proposal before preprocessing.
        stage2_score = self._stage2_verifier.score(proposal)
        alpha = self.config.stage2_alpha
        return (1.0 - alpha) * stage1_score + alpha * stage2_score

    def _calibrate_and_clamp_box(
        self, x1: float, y1: float, x2: float, y2: float, orig_w: int, orig_h: int
    ) -> BoundingBox | None:
        """应用紧致边距收缩并将坐标安全裁剪到 ``[0, orig_w) × [0, orig_h)``。"""
        cfg = self.config
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0.0 or bh <= 0.0:
            return None

        nx1 = x1 + bw * cfg.shrink_left
        nx2 = x2 - bw * cfg.shrink_right
        ny1 = y1 + bh * cfg.shrink_top
        ny2 = y2 - bh * cfg.shrink_bottom

        cx1 = max(0.0, min(float(orig_w), nx1))
        cy1 = max(0.0, min(float(orig_h), ny1))
        cx2 = max(0.0, min(float(orig_w), nx2))
        cy2 = max(0.0, min(float(orig_h), ny2))
        if cx2 - cx1 < 1.0 or cy2 - cy1 < 1.0:
            return None
        return BoundingBox(cx1, cy1, cx2, cy2)

    def detect(self, image: Image) -> list[Detection]:
        """对输入 BGR 图像执行多尺度行人检测，返回原图坐标系下的统一 ``Detection`` 列表。"""
        if not self._loaded or self._hog is None:
            raise RuntimeError("HogSvmPedestrianDetector 尚未加载，请先调用 load()")
        validate_image(image)
        cfg = self.config
        orig_h, orig_w = image.shape[:2]

        # 1. 检测器专属像素级预处理（若模式为 none 则零拷贝）
        work = _apply_detector_preprocessing(image, cfg.preprocess_mode)

        # 2. 可选尺度适配（例如实时模式限制最大宽度，或对低分辨率图上采样）
        resize_scale = 1.0
        if cfg.upsample_min_height is not None and orig_h < cfg.upsample_min_height:
            resize_scale = cfg.upsample_min_height / float(orig_h)
        if cfg.max_image_width is not None and (orig_w * resize_scale) > cfg.max_image_width:
            resize_scale = cfg.max_image_width / float(orig_w)

        if abs(resize_scale - 1.0) > 1e-6:
            target_w = max(self._win_size[0], int(round(orig_w * resize_scale)))
            target_h = max(self._win_size[1], int(round(orig_h * resize_scale)))
            interp = cv2.INTER_LINEAR if resize_scale > 1.0 else cv2.INTER_AREA
            work = cv2.resize(work, (target_w, target_h), interpolation=interp)

        scale_x = float(orig_w) / float(work.shape[1])
        scale_y = float(orig_h) / float(work.shape[0])

        # 3. 可选边缘反射填充，提升贴近画面边缘行人的检出率
        pad_x = 0
        pad_y = 0
        if cfg.border_pad_ratio > 0.0:
            pad_x = int(round(work.shape[1] * cfg.border_pad_ratio))
            pad_y = int(round(work.shape[0] * cfg.border_pad_ratio))
            if pad_x > 0 or pad_y > 0:
                work = cv2.copyMakeBorder(work, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REFLECT_101)

        # 若当前图像尺寸仍小于滑窗大小，无法滑窗检测，直接安全返回空列表
        if work.shape[1] < self._win_size[0] or work.shape[0] < self._win_size[1]:
            return []

        # 4. OpenCV 原生多尺度滑窗与线性 SVM 评分（Python 接口参数名为 groupThreshold）
        rects, weights = self._hog.detectMultiScale(
            work,
            hitThreshold=cfg.hit_threshold,
            winStride=cfg.win_stride,
            padding=cfg.padding,
            scale=cfg.scale,
            groupThreshold=cfg.final_threshold,
            useMeanshiftGrouping=cfg.use_meanshift_grouping,
        )
        if len(rects) == 0:
            return []

        weights_arr = np.asarray(weights, dtype=np.float64).ravel()

        # 5. 将工作空间候选框还原回原图坐标，同时保留未收缩提案框用于可选二阶段裁剪
        raw_proposals: list[tuple[float, float, float, float]] = []
        stage1_detections: list[Detection] = []
        for idx, (rx, ry, rw, rh) in enumerate(rects):
            ox1 = (float(rx) - pad_x) * scale_x
            oy1 = (float(ry) - pad_y) * scale_y
            ox2 = (float(rx + rw) - pad_x) * scale_x
            oy2 = (float(ry + rh) - pad_y) * scale_y
            calibrated = self._calibrate_and_clamp_box(ox1, oy1, ox2, oy2, orig_w, orig_h)
            if calibrated is None:
                continue
            raw_proposals.append((ox1, oy1, ox2, oy2))
            stage1_detections.append(
                Detection(
                    class_name="person",
                    bbox=calibrated,
                    score=float(weights_arr[idx]),
                    score_type="svm_decision",
                    detector_id=self.detector_id,
                )
            )

        if not stage1_detections:
            return []

        # 6. 可选内部同类去重（NMS / 加权框聚合）
        # 当后续开启二阶段精排时，先做去重可将昂贵的多特征提取限制在少量候选框内，兼顾精度与速度
        if cfg.nms_method == "greedy":
            if self._stage2_verifier is None:
                return greedy_nms(stage1_detections, iou_threshold=cfg.nms_iou_threshold)
            return self._refine_with_stage2(
                image, stage1_detections, raw_proposals, iou_threshold=cfg.nms_iou_threshold
            )
        if cfg.nms_method == "weighted_cluster":
            if self._stage2_verifier is None:
                return weighted_box_cluster_nms(
                    stage1_detections, iou_threshold=cfg.nms_iou_threshold
                )
            return self._refine_with_stage2(
                image,
                stage1_detections,
                raw_proposals,
                iou_threshold=cfg.nms_iou_threshold,
                use_weighted_cluster=True,
            )

        if self._stage2_verifier is not None:
            return self._refine_with_stage2(
                image,
                stage1_detections,
                raw_proposals,
                iou_threshold=cfg.nms_iou_threshold,
                skip_nms=True,
            )
        return stage1_detections

    def _refine_with_stage2(
        self,
        orig_image: Image,
        stage1_detections: list[Detection],
        raw_proposals: list[tuple[float, float, float, float]],
        *,
        iou_threshold: float,
        use_weighted_cluster: bool = False,
        skip_nms: bool = False,
    ) -> list[Detection]:
        """对阶段一去重后的候选框执行二阶段多特征（HOG+LBP+LAB）线性 SVM 精排融合。"""
        assert self._stage2_verifier is not None
        cfg = self.config

        # 将未收缩提案框与阶段一检测同步保留对应关系：先做阶段一 NMS（若启用），
        # 并反向按锚点/逆收缩恢复对应的未收缩提案窗口用于对齐 64x128 裁剪
        if skip_nms:
            candidates = stage1_detections
        elif use_weighted_cluster:
            candidates = weighted_box_cluster_nms(stage1_detections, iou_threshold=iou_threshold)
        else:
            candidates = greedy_nms(stage1_detections, iou_threshold=iou_threshold)

        if not candidates:
            return []

        # 将校准后（已收缩）或未收缩的框逆推回 64x128 窗口几何，保证与训练集 96x160 中心裁剪分布一致
        keep_w_ratio = max(cfg.minimum_retained_ratio, 1.0 - cfg.shrink_left - cfg.shrink_right)
        keep_h_ratio = max(cfg.minimum_retained_ratio, 1.0 - cfg.shrink_top - cfg.shrink_bottom)
        rois: list[Image] = []
        for idx, det in enumerate(candidates):
            if skip_nms and idx < len(raw_proposals):
                px1, py1, px2, py2 = raw_proposals[idx]
            else:
                bx1, by1, bx2, by2 = det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2
                full_w = (bx2 - bx1) / keep_w_ratio
                full_h = (by2 - by1) / keep_h_ratio
                px1 = bx1 - full_w * cfg.shrink_left
                px2 = px1 + full_w
                py1 = by1 - full_h * cfg.shrink_top
                py2 = py1 + full_h
            rois.append(_crop_proposal_patch(orig_image, px1, py1, px2, py2, (64, 128)))

        stage2_scores = self._stage2_verifier.score_batch(rois)
        alpha = cfg.stage2_alpha
        refined: list[Detection] = []
        for det, s2_score in zip(candidates, stage2_scores, strict=True):
            s1_score = float(det.score) if det.score is not None else 0.0
            fused = (1.0 - alpha) * s1_score + alpha * float(s2_score)
            if cfg.stage2_min_score is not None and fused < cfg.stage2_min_score:
                continue
            refined.append(
                replace(
                    det,
                    score=fused,
                    score_type="hog_multifeature_svm_fusion",
                )
            )
        return refined

    def release(self) -> None:
        """释放检测器持有的底层对象引用（支持幂等重复调用）。"""
        self._hog = None
        if self._stage2_verifier is not None:
            self._stage2_verifier.release()
            self._stage2_verifier = None
        self._loaded = False
