"""HOG + Linear SVM 行人检测器单元测试与 Pipeline 集成测试。

本测试文件完全基于内存合成图像与临时 `.npz` 模型文件运行，不依赖外部 INRIA 数据集，
重点校验检测器生命周期、输入不可变性、坐标还原、边界裁剪、SVM 符号约定及管线集成。
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from cv_object_detection.core.models import FramePacket
from cv_object_detection.detection.manager import DetectionManager
from cv_object_detection.detection.third_party.hog_svm_pedestrian import (
    HogSvmPedestrianConfig,
    HogSvmPedestrianDetector,
    create_opencv_daimler_baseline_config,
    create_opencv_default_baseline_config,
)
from cv_object_detection.detection.third_party.pedestrian_features import (
    extract_combined_pedestrian_feature,
)
from cv_object_detection.pipeline.runner import PipelineRunner
from cv_object_detection.postprocessing.nms import ClassAwareNMSPostprocessor


def _make_synthetic_pedestrian_scene(width: int = 320, height: int = 240) -> np.ndarray:
    """构造含明暗人体剪影轮廓的合成测试场景，用于验证端到端推理与坐标合法性。"""
    rng = np.random.default_rng(123)
    img = rng.integers(30, 60, size=(height, width, 3), dtype=np.uint8)
    # 绘制高对比度垂直人形剪影（头 + 躯干 + 双腿）
    cv2.circle(img, (160, 68), 14, (220, 210, 200), -1)
    cv2.rectangle(img, (142, 84), (178, 148), (200, 215, 230), -1)
    cv2.rectangle(img, (144, 148), (158, 204), (180, 190, 210), -1)
    cv2.rectangle(img, (162, 148), (176, 204), (180, 190, 210), -1)
    return img


def test_detector_lifecycle_and_input_immutability():
    """验证未加载禁止检测、幂等释放、不修改输入图像以及默认基线与 Daimler 均可运行。"""
    scene = _make_synthetic_pedestrian_scene()
    snapshot = scene.copy()

    det = HogSvmPedestrianDetector(create_opencv_default_baseline_config())
    with pytest.raises(RuntimeError):
        det.detect(scene)
    with pytest.raises(RuntimeError):
        det.score_window(np.zeros((128, 64, 3), dtype=np.uint8))

    det.load()
    results = det.detect(scene)
    assert np.array_equal(scene, snapshot)
    for d in results:
        assert d.class_name == "person"
        assert d.detector_id == "hog_svm_baseline"
        assert d.score_type == "svm_decision"
        assert d.score is not None
        d.bbox.validate_bounds(scene.shape[1], scene.shape[0])

    det.release()
    det.release()
    with pytest.raises(RuntimeError):
        det.detect(scene)

    # Daimler 48x96 变体同样应可正常加载与推理
    daimler = HogSvmPedestrianDetector(create_opencv_daimler_baseline_config())
    daimler.load()
    try:
        daimler_out = daimler.detect(scene)
        for d in daimler_out:
            d.bbox.validate_bounds(scene.shape[1], scene.shape[0])
    finally:
        daimler.release()


def test_custom_svm_sign_and_coordinate_rescaling_with_padding(tmp_path):
    """验证自定义 .npz 权重符号（+b）、缩放/反射填充坐标还原、紧致框校准及二阶段融合。"""
    scene = _make_synthetic_pedestrian_scene(width=400, height=300)
    patch = np.full((128, 64, 3), 120, dtype=np.uint8)
    patch[20:108, 16:48] = 220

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
    feat = hog.compute(patch).ravel()
    w = np.ones(3780, dtype=np.float32) * 0.005
    b = np.float32(0.25)
    svm_path = tmp_path / "custom_svm.npz"
    np.savez(svm_path, svm_detector=np.append(w, b), gamma_correction=np.bool_(False))

    # 构造带二阶段精排的多模态权重文件
    s2_feat = extract_combined_pedestrian_feature(patch)
    s2_path = tmp_path / "stage2_svm.npz"
    np.savez(
        s2_path,
        weights=np.zeros(s2_feat.shape[0], dtype=np.float32),
        bias=np.float32(1.0),
        feature_mean=np.zeros(s2_feat.shape[0], dtype=np.float32),
        feature_std=np.ones(s2_feat.shape[0], dtype=np.float32),
    )

    cfg = HogSvmPedestrianConfig(
        detector_id="custom_test",
        model_source="custom_linear_svm",
        weights_path=svm_path,
        win_stride=(8, 8),
        padding=(8, 8),
        scale=1.05,
        hit_threshold=-0.5,
        final_threshold=0.0,
        preprocess_mode="none",
        max_image_width=240,
        border_pad_ratio=0.05,
        shrink_left=0.15,
        shrink_right=0.15,
        shrink_top=0.10,
        shrink_bottom=0.10,
        nms_method="weighted_cluster",
        nms_iou_threshold=0.45,
        stage2_verifier_path=s2_path,
        stage2_alpha=0.5,
    )
    det = HogSvmPedestrianDetector(cfg)
    det.load()
    try:
        # 1. 严格验证 OpenCV 窗口打分与手动 w·x + b 以及二阶段融合完全一致
        expected_s1 = float(np.dot(w, feat) + b)
        expected_fused = 0.5 * expected_s1 + 0.5 * 1.0
        # 单独关闭 stage2 时 score_window 必须精确等于 expected_s1
        det_s1 = HogSvmPedestrianDetector(
            HogSvmPedestrianConfig(
                detector_id="s1_only",
                model_source="custom_linear_svm",
                weights_path=svm_path,
            )
        )
        det_s1.load()
        try:
            assert det_s1.score_window(patch) == pytest.approx(expected_s1, abs=1e-4)
        finally:
            det_s1.release()

        assert det.score_window(patch) == pytest.approx(expected_fused, abs=1e-4)

        # 2. 验证缩放 + 边缘反射填充 + 紧致框校准后的全部边界框严格落在原图 [0, 400) x [0, 300)
        preds = det.detect(scene)
        assert len(preds) > 0
        for p in preds:
            p.bbox.validate_bounds(400, 300)
            assert p.score_type == "hog_multifeature_svm_fusion"
            assert p.detector_id == "custom_test"
    finally:
        det.release()

    # 3. 验证检测器专属预处理模式（clahe_lab / gamma / gaussian）均保持输入不变并合法输出
    for mode in ("gamma", "clahe_lab", "gaussian"):
        snap = scene.copy()
        det_pre = HogSvmPedestrianDetector(
            HogSvmPedestrianConfig(
                detector_id=f"pre_{mode}",
                model_source="custom_linear_svm",
                weights_path=svm_path,
                hit_threshold=-0.5,
                final_threshold=0.0,
                preprocess_mode=mode,  # type: ignore[arg-type]
                nms_method="greedy",
            )
        )
        det_pre.load()
        try:
            out_pre = det_pre.detect(scene)
            assert np.array_equal(scene, snap)
            for p in out_pre:
                p.bbox.validate_bounds(400, 300)
        finally:
            det_pre.release()


def test_pipeline_integration_with_detection_manager_and_nms():
    """验证行人检测器通过 DetectionManager 与 NMS 后处理器接入 PipelineRunner。"""
    scene = _make_synthetic_pedestrian_scene()

    class SingleFrameSource:
        source_id = "synthetic_scene"

        def __init__(self) -> None:
            self._done = False

        def open(self) -> None:
            self._done = False

        def read(self):
            if self._done:
                return None
            self._done = True
            return scene, 0.0

        def close(self) -> None:
            pass

    manager = DetectionManager()
    manager.register(
        HogSvmPedestrianDetector(create_opencv_default_baseline_config()),
        use_public_preprocessing=False,
    )
    captured = []
    runner = PipelineRunner(
        SingleFrameSource(),
        manager,
        postprocessor=ClassAwareNMSPostprocessor(method="weighted_cluster", iou_threshold=0.45),
    )
    summary = runner.run(on_result=captured.append)
    assert summary.frames_processed == 1
    assert len(captured) == 1
    assert isinstance(captured[0].frame, FramePacket)
    assert "detector:hog_svm_baseline" in captured[0].timings
