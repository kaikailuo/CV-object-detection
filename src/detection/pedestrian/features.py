"""传统多特征提取与二阶段线性 SVM 验证组件（纯 NumPy + OpenCV 实现）。

本模块严格限定在传统计算机视觉特征范畴（零深度学习依赖），用于为阶段一 HOG
行人候选框提供互补的纹理与色彩判别能力，对应经典行人检测文献中的多特征融合思路
（如 Walk et al., CVPR 2010 的 HOG + Color Self-Similarity 以及局部纹理特征）：
1. 多尺度方向梯度直方图（Fine HOG 8x8 Cell + Coarse HOG 16x16 Cell）；
2. 空间网格 Uniform LBP（``LBP_{8,1}^{u2}``，59 维等价模式纹理直方图）；
3. 空间 CIELAB 色彩分布与前景/背景对比及左右对称性特征（CSS 思想简化版）。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from src.core.models import Image


def _build_uniform_lbp_lut() -> np.ndarray:
    """构建 8 邻域 Uniform LBP（256 -> 59 类）查表数组。

    循环二进制跳变次数 <= 2 的 58 种模式按顺序映射为 0..57，
    其余非均匀噪声模式统一归入第 58 号混合桶。
    """
    lut = np.full(256, 58, dtype=np.uint8)
    uniform_index = 0
    for code in range(256):
        transitions = 0
        for bit in range(8):
            cur = (code >> bit) & 1
            nxt = (code >> ((bit + 1) % 8)) & 1
            if cur != nxt:
                transitions += 1
        if transitions <= 2:
            lut[code] = uniform_index
            uniform_index += 1
    return lut


# 模块级预计算查找表，避免重复构造开销
_UNIFORM_LBP_LUT = _build_uniform_lbp_lut()

# 缓存标准 64x128 多尺度 OpenCV HOGDescriptor 实例（仅用于只读特征计算，线程安全）
_FINE_HOG = cv2.HOGDescriptor(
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
_COARSE_HOG = cv2.HOGDescriptor(
    _winSize=(64, 128),
    _blockSize=(32, 32),
    _blockStride=(16, 16),
    _cellSize=(16, 16),
    _nbins=9,
    _derivAperture=1,
    _winSigma=-1.0,
    _histogramNormType=cv2.HOGDescriptor_L2Hys,
    _L2HysThreshold=0.2,
    _gammaCorrection=False,
    _nlevels=64,
)


def _l2_normalize(vector: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """对一维特征向量执行稳定 L2 归一化，防止零向量除零。"""
    norm = float(np.linalg.norm(vector))
    if norm < eps:
        return vector.astype(np.float32, copy=False)
    return (vector / norm).astype(np.float32, copy=False)


def _ensure_roi_64x128(bgr_image: Image) -> Image:
    """将任意尺寸 BGR 候选图像块规整为标准的 64x128（高 128、宽 64）。"""
    if bgr_image.shape[0] == 128 and bgr_image.shape[1] == 64:
        return bgr_image
    return cv2.resize(bgr_image, (64, 128), interpolation=cv2.INTER_LINEAR)


def extract_uniform_lbp_histogram(gray_64x128: np.ndarray, cell_size: int = 16) -> np.ndarray:
    """提取 64x128 灰度窗口的空间分块 Uniform LBP（59 bins/cell）特征向量。

    采用纯 NumPy 向量化邻域比较与 ``np.bincount`` 联合索引统计，
    默认 ``cell_size=16`` 时输出 ``(128/16) * (64/16) * 59 = 1888`` 维 L2 归一化向量。
    """
    if gray_64x128.shape != (128, 64):
        gray_64x128 = cv2.resize(gray_64x128, (64, 128), interpolation=cv2.INTER_LINEAR)

    # 在四周各填充 1 像素镜像边界，保持完整 128x64 输出尺寸
    padded = cv2.copyMakeBorder(gray_64x128, 1, 1, 1, 1, cv2.BORDER_REFLECT_101)
    center = padded[1:-1, 1:-1]

    # 按顺时针方向编码 8 邻域阈值比较结果
    neighbors = (
        padded[0:-2, 0:-2],  # 左上 (bit 7)
        padded[0:-2, 1:-1],  # 正上 (bit 6)
        padded[0:-2, 2:],  # 右上 (bit 5)
        padded[1:-1, 2:],  # 正右 (bit 4)
        padded[2:, 2:],  # 右下 (bit 3)
        padded[2:, 1:-1],  # 正下 (bit 2)
        padded[2:, 0:-2],  # 左下 (bit 1)
        padded[1:-1, 0:-2],  # 正左 (bit 0)
    )
    codes = np.zeros_like(center, dtype=np.uint8)
    for shift, nbr in zip((7, 6, 5, 4, 3, 2, 1, 0), neighbors, strict=True):
        codes |= ((nbr >= center).astype(np.uint8)) << shift

    lbp_bins = _UNIFORM_LBP_LUT[codes]  # (128, 64), 值域 0..58
    rows_grid = 128 // cell_size
    cols_grid = 64 // cell_size
    num_cells = rows_grid * cols_grid

    # 通过整数整除快速计算每个像素所属网格索引，并用单次 bincount 完成全图直方图统计
    yy = (np.arange(128, dtype=np.int32) // cell_size)[:, None]
    xx = (np.arange(64, dtype=np.int32) // cell_size)[None, :]
    cell_ids = yy * cols_grid + xx
    combined_idx = (cell_ids * 59 + lbp_bins.astype(np.int32)).ravel()
    hist = np.bincount(combined_idx, minlength=num_cells * 59).reshape(num_cells, 59)
    hist_f = hist.astype(np.float32)

    # 按单元局部 L2 归一化，再整体串联并做块级 L2 归一化
    norms = np.linalg.norm(hist_f, axis=1, keepdims=True)
    hist_f = hist_f / np.maximum(norms, 1e-6)
    return _l2_normalize(hist_f.ravel())


def extract_spatial_lab_color_features(
    bgr_64x128: np.ndarray, grid_rows: int = 8, grid_cols: int = 4
) -> np.ndarray:
    """提取空间 CIELAB 颜色分布与人体部位/背景自相似性对比特征。

    特征组成：
    1. 8×4 空间网格各单元的 L、A、B 均值与标准差（192 维）；
    2. 前景躯干中心区与左右背景边缘区、头/躯干/下肢三段之间的 LAB 色彩对比与左右对称性（12 维）；
    3. 中心前景区域与四周背景区域的 8-bin 边缘通道直方图（48 维）。
    """
    roi = _ensure_roi_64x128(bgr_64x128)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0

    # 1. 空间网格 LAB 统计量
    cell_h = 128 // grid_rows
    cell_w = 64 // grid_cols
    grid = lab.reshape(grid_rows, cell_h, grid_cols, cell_w, 3)
    means = grid.mean(axis=(1, 3)).ravel()  # (grid_rows * grid_cols * 3)
    stds = grid.std(axis=(1, 3)).ravel()

    # 2. 部位与背景自相似性对比特征（对应 64x128 窗口中人体高约 96px、居中的几何先验）
    head_patch = lab[12:38, 20:44]
    torso_patch = lab[38:76, 16:48]
    legs_patch = lab[76:116, 16:48]
    left_bg = lab[12:116, 0:14]
    right_bg = lab[12:116, 50:64]
    left_fg = lab[38:116, 16:32]
    right_fg = lab[38:116, 32:48]

    torso_mean = torso_patch.mean(axis=(0, 1))
    legs_mean = legs_patch.mean(axis=(0, 1))
    head_mean = head_patch.mean(axis=(0, 1))
    bg_mean = 0.5 * (left_bg.mean(axis=(0, 1)) + right_bg.mean(axis=(0, 1)))

    # 前景各部位与背景色差、躯干与下肢色差、人体左右对称色差
    torso_bg_diff = np.abs(torso_mean - bg_mean)
    legs_bg_diff = np.abs(legs_mean - bg_mean)
    head_torso_diff = np.abs(head_mean - torso_mean)
    lr_sym_diff = np.abs(left_fg.mean(axis=(0, 1)) - right_fg.mean(axis=(0, 1)))

    # 3. 中心前景与边缘背景各自的 8-bin LAB 直方图（捕捉服饰色彩与自然背景色彩差异）
    fg_crop = np.clip((lab[16:112, 16:48] * 7.999).astype(np.int32), 0, 7)
    bg_crop = np.clip((np.concatenate([left_bg, right_bg], axis=1) * 7.999).astype(np.int32), 0, 7)
    fg_size = float(fg_crop[:, :, 0].size)
    bg_size = float(bg_crop[:, :, 0].size)
    fg_hists = [
        np.bincount(fg_crop[:, :, ch].ravel(), minlength=8).astype(np.float32) / fg_size
        for ch in range(3)
    ]
    bg_hists = [
        np.bincount(bg_crop[:, :, ch].ravel(), minlength=8).astype(np.float32) / bg_size
        for ch in range(3)
    ]

    raw = np.concatenate(
        [
            means,
            stds,
            torso_bg_diff,
            legs_bg_diff,
            head_torso_diff,
            lr_sym_diff,
            *fg_hists,
            *bg_hists,
        ]
    ).astype(np.float32)
    return _l2_normalize(raw)


def extract_multiscale_hog_features(bgr_64x128: np.ndarray) -> np.ndarray:
    """提取精细（8×8 cell）与粗粒度（16×16 cell）双尺度 HOG 描述符。"""
    roi = _ensure_roi_64x128(bgr_64x128)
    fine_vec = _l2_normalize(_FINE_HOG.compute(roi).ravel())
    coarse_vec = _l2_normalize(_COARSE_HOG.compute(roi).ravel())
    return _l2_normalize(np.concatenate([fine_vec, coarse_vec]))


def extract_combined_pedestrian_feature(bgr_image: Image) -> np.ndarray:
    """提取面向二阶段行人验证的多模态传统视觉拼接特征。

    将双尺度 HOG（轮廓梯度）、Uniform LBP（服装与背景微观纹理）与
    空间 CIELAB 颜色自相似性（色彩与对称性）在各自模态内 L2 归一化后拼接，
    总维度为 3780 + 756 + 1888 + 252 = 6676 维 float32 向量。
    """
    roi = _ensure_roi_64x128(bgr_image)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hog_feat = extract_multiscale_hog_features(roi)
    lbp_feat = extract_uniform_lbp_histogram(gray, cell_size=16)
    color_feat = extract_spatial_lab_color_features(roi, grid_rows=8, grid_cols=4)
    return np.concatenate([hog_feat, lbp_feat, color_feat]).astype(np.float32)


class LinearSVMVerifier:
    """纯 NumPy 实现的二阶段多特征 Linear SVM 精排评分器。

    从训练产出的 ``.npz`` 文件加载线性超平面权重 ``weights``、偏置 ``bias``
    及特征标准化参数（``feature_mean``、``feature_std``），不依赖 ``scikit-learn``。
    """

    def __init__(self, weights_path: Path, feature_config: dict | None = None) -> None:
        self.extractor = FeatureExtractor(feature_config) if feature_config is not None else None
        self.weights_path = weights_path
        self._weights: np.ndarray | None = None
        self._bias: float = 0.0
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    def load(self) -> None:
        """从 ``.npz`` 文件加载二阶段线性分类器参数。"""
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"未找到二阶段精排模型文件：{self.weights_path}")
        with np.load(self.weights_path) as data:
            self._weights = np.asarray(data["weights"], dtype=np.float32).ravel()
            self._bias = float(np.asarray(data["bias"]).item())
            self._mean = np.asarray(data["feature_mean"], dtype=np.float32).ravel()
            self._std = np.asarray(data["feature_std"], dtype=np.float32).ravel()

        arrays = (self._weights, self._mean, self._std)
        if len({a.shape for a in arrays}) != 1 or not self._weights.size:
            raise ValueError("Stage2 weights/mean/std dimensions differ")
        if any(not np.isfinite(a).all() for a in arrays) or not np.isfinite(self._bias):
            raise ValueError("Non-finite stage2 model parameters")
        if np.any(self._std <= 0):
            raise ValueError("Stage2 feature standard deviations must be positive")
        if self.extractor and self._weights.size != self.extractor.config["expected_dimension"]:
            raise ValueError("Stage2 model dimension differs from feature configuration")

    def score_features(self, features: np.ndarray) -> np.ndarray:
        """批量计算多特征向量的线性 SVM 决策得分。"""
        if self._weights is None or self._mean is None or self._std is None:
            raise RuntimeError("LinearSVMVerifier 尚未加载，请先调用 load()")
        floor = self.extractor.config["standardization_floor"] if self.extractor else 1e-6
        normed = (features - self._mean) / np.maximum(self._std, floor)
        return (normed @ self._weights + self._bias).astype(np.float64)

    def score_batch(self, rois: Sequence[Image]) -> np.ndarray:
        """提取一批候选框的多模态特征并输出对应的线性决策得分。"""
        if not rois:
            return np.empty(0, dtype=np.float64)
        extract = self.extractor.extract if self.extractor else extract_combined_pedestrian_feature
        feats = np.stack([extract(roi) for roi in rois], axis=0)
        return self.score_features(feats)

    def score(self, roi: Image) -> float:
        """对单个候选框图像块执行二阶段精排打分。"""
        return float(self.score_batch([roi])[0])

    def release(self) -> None:
        """释放已加载的权重数组引用（幂等操作）。"""
        self._weights = None
        self._mean = None
        self._std = None
        self._bias = 0.0


def create_hog(spec: dict, *, gamma_correction: bool | None = None) -> cv2.HOGDescriptor:
    """Build the descriptor used by both configured training and inference."""
    return cv2.HOGDescriptor(
        _winSize=tuple(spec["win_size"]),
        _blockSize=tuple(spec["block_size"]),
        _blockStride=tuple(spec["block_stride"]),
        _cellSize=tuple(spec["cell_size"]),
        _nbins=spec["nbins"],
        _derivAperture=spec["deriv_aperture"],
        _winSigma=spec["win_sigma"],
        _histogramNormType=spec["histogram_norm_type"],
        _L2HysThreshold=spec["l2_hys_threshold"],
        _gammaCorrection=spec["gamma_correction"] if gamma_correction is None else gamma_correction,
        _nlevels=spec["nlevels"],
    )


class FeatureExtractor:
    """Configured composition of the existing HOG/LBP/LAB numerical routines."""

    def __init__(self, config: dict):
        self.config = config
        if config["fine_hog"]["win_size"] != [64, 128] or config["coarse_hog"]["win_size"] != [
            64,
            128,
        ]:
            raise ValueError("Stage2 feature layout requires 64x128 windows")
        cell = config["lbp_cell_size"]
        if cell < 1 or 128 % cell or 64 % cell:
            raise ValueError("LBP cell must divide 64 and 128")
        if (
            config["lab_grid_rows"] < 1
            or config["lab_grid_cols"] < 1
            or 128 % config["lab_grid_rows"]
            or 64 % config["lab_grid_cols"]
        ):
            raise ValueError("LAB grid must divide the feature window")
        self.fine = create_hog(config["fine_hog"])
        self.coarse = create_hog(config["coarse_hog"])

    def extract(self, image: Image) -> np.ndarray:
        roi = _ensure_roi_64x128(image)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        fine = _l2_normalize(self.fine.compute(roi).ravel())
        coarse = _l2_normalize(self.coarse.compute(roi).ravel())
        hog = _l2_normalize(np.concatenate([fine, coarse]))
        lbp = extract_uniform_lbp_histogram(gray, cell_size=self.config["lbp_cell_size"])
        color = extract_spatial_lab_color_features(
            roi, grid_rows=self.config["lab_grid_rows"], grid_cols=self.config["lab_grid_cols"]
        )
        vector = np.concatenate([hog, lbp, color]).astype(np.float32)
        if vector.size != self.config["expected_dimension"]:
            raise ValueError("Configured feature dimension differs from generated features")
        return vector
