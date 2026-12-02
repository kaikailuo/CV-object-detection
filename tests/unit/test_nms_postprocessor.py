"""同类非极大值抑制（NMS）与加权框聚合后处理器单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from cv_object_detection.core.models import BoundingBox, Detection, FramePacket
from cv_object_detection.postprocessing.nms import (
    ClassAwareNMSPostprocessor,
    compute_box_iou,
    compute_iou_matrix,
    greedy_nms,
    weighted_box_cluster_nms,
)


def test_iou_computation_exact():
    """验证单对框 IoU 与向量化 IoU 矩阵计算的数学准确性。"""
    a = BoundingBox(0, 0, 10, 10)
    b = BoundingBox(5, 0, 15, 10)
    c = BoundingBox(20, 20, 30, 30)
    assert compute_box_iou(a, a) == pytest.approx(1.0)
    assert compute_box_iou(a, b) == pytest.approx(50.0 / 150.0)
    assert compute_box_iou(a, c) == pytest.approx(0.0)

    mat = compute_iou_matrix(
        np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float64),
        np.array([[5, 0, 15, 10]], dtype=np.float64),
    )
    assert mat.shape == (2, 1)
    assert mat[0, 0] == pytest.approx(50.0 / 150.0)
    assert mat[1, 0] == pytest.approx(0.0)


def test_greedy_and_weighted_cluster_nms():
    """验证贪心 NMS 与加权框聚合（含负 SVM 决策值兼容）。"""
    d_high = Detection("person", BoundingBox(10, 10, 50, 90), 1.5, "svm_decision", "hog")
    d_low = Detection("person", BoundingBox(14, 10, 54, 90), 0.5, "svm_decision", "hog")
    d_far = Detection("person", BoundingBox(100, 10, 140, 90), 1.0, "svm_decision", "hog")

    kept = greedy_nms([d_low, d_high, d_far], iou_threshold=0.5)
    assert kept == [d_high, d_far]

    # 加权聚合时主框坐标应向重叠次框方向微调，且保留主框最高得分
    clustered = weighted_box_cluster_nms([d_low, d_high, d_far], iou_threshold=0.5)
    assert len(clustered) == 2
    assert clustered[0].score == 1.5
    assert clustered[0].bbox.x1 == pytest.approx((10 * 1.5 + 14 * 0.5) / 2.0)

    # 负分数同样可安全加权（不应产生除零或反向坐标）
    n1 = Detection("person", BoundingBox(10, 10, 50, 90), -0.1, "svm_decision", "hog")
    n2 = Detection("person", BoundingBox(14, 10, 54, 90), -0.5, "svm_decision", "hog")
    neg_clustered = weighted_box_cluster_nms([n1, n2], iou_threshold=0.5)
    assert len(neg_clustered) == 1
    assert 10.0 < neg_clustered[0].bbox.x1 < 14.0


def test_class_and_detector_isolation_and_bounds_check(image):
    """验证跨类别不互相抑制、跨检测器不混排，且保留无分数检测框并拦截越界框。"""
    # image 尺寸为 48x64 (H=48, W=64)
    frame = FramePacket(0, 0.0, image, "test")

    person_hog = Detection("person", BoundingBox(10, 5, 40, 45), 1.2, "svm_decision", "hog")
    # 同一位置但来自另一检测器（如未来自研检测器），因得分语义不同不得相互抑制
    person_other = Detection("person", BoundingBox(10, 5, 40, 45), 9.0, "custom_score", "other")
    # 人脸框完全被行人框包含，不同类别不得相互抑制
    face_haar = Detection("face", BoundingBox(12, 6, 36, 40), 5.0, "haar_neighbors", "haar")
    # 无分数测试框原样保留
    dummy = Detection("dummy_object", BoundingBox(10, 5, 40, 45), None, "synthetic", "dummy")

    post = ClassAwareNMSPostprocessor(method="greedy", iou_threshold=0.3, score_threshold=0.5)
    out = post.process([person_hog, person_other, face_haar, dummy], frame)
    assert len(out) == 4

    # 验证阈值过滤仅作用在带分数的检测结果上
    post_strict = ClassAwareNMSPostprocessor(
        method="greedy", iou_threshold=0.3, score_threshold=2.0
    )
    out_strict = post_strict.process([person_hog, person_other, face_haar, dummy], frame)
    assert person_hog not in out_strict
    assert {d.detector_id for d in out_strict} == {"other", "haar", "dummy"}

    # 验证越界框立即触发异常
    bad_det = Detection("person", BoundingBox(10, 5, 80, 45), 1.0, "svm_decision", "hog")
    with pytest.raises(ValueError, match="dimensions"):
        post.process([bad_det], frame)
