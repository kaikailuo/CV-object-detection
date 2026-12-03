"""按类别与检测器来源分组的非极大值抑制（NMS）与加权框聚合后处理模块。

严格遵循项目规范 ``PROJECT_SPEC_V1.md`` 第 5.4 节要求：
1. 不同检测器输出的得分语义可能截然不同（如 SVM 决策值、Haar 邻居数、概率），
   严禁跨检测器直接比较分数或互相抑制；
2. 不同类别（如 ``face`` 与 ``person``）存在合法包含关系，严禁跨类别抑制；
3. 无分数的检测结果（``score is None``，如 ``DummyDetector``）保留原样，不参与分数排序；
4. 所有检测框在抑制前均需通过原图边界合法性检查。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from cv_object_detection.core.models import BoundingBox, Detection, FramePacket


def compute_box_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """计算两个半开区间边界框的交并比（Intersection over Union, IoU）。"""
    inter_x1 = max(box_a.x1, box_b.x1)
    inter_y1 = max(box_a.y1, box_b.y1)
    inter_x2 = min(box_a.x2, box_b.x2)
    inter_y2 = min(box_a.y2, box_b.y2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = (box_a.x2 - box_a.x1) * (box_a.y2 - box_a.y1)
    area_b = (box_b.x2 - box_b.x1) * (box_b.y2 - box_b.y1)
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area > 0.0 else 0.0


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """向量化计算两组边界框之间的 IoU 矩阵，输入形状分别为 (N, 4) 和 (M, 4)。"""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    ax1 = boxes_a[:, 0:1]
    ay1 = boxes_a[:, 1:2]
    ax2 = boxes_a[:, 2:3]
    ay2 = boxes_a[:, 3:4]

    bx1 = boxes_b[None, :, 0]
    by1 = boxes_b[None, :, 1]
    bx2 = boxes_b[None, :, 2]
    by2 = boxes_b[None, :, 3]

    inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area

    iou = np.zeros_like(inter_area, dtype=np.float64)
    valid = union_area > 0.0
    iou[valid] = inter_area[valid] / union_area[valid]
    return iou


def _boxes_to_array(detections: Sequence[Detection]) -> np.ndarray:
    """将检测列表中的边界框提取为 ``(N, 4)`` float64 数组。"""
    return np.asarray(
        [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in detections],
        dtype=np.float64,
    )


def _ious_against_one(anchor_box: np.ndarray, candidate_boxes: np.ndarray) -> np.ndarray:
    """计算单个主框（形状 ``(4,)``）与一组候选框（形状 ``(K, 4)``）的 IoU 向量。"""
    inter_x1 = np.maximum(anchor_box[0], candidate_boxes[:, 0])
    inter_y1 = np.maximum(anchor_box[1], candidate_boxes[:, 1])
    inter_x2 = np.minimum(anchor_box[2], candidate_boxes[:, 2])
    inter_y2 = np.minimum(anchor_box[3], candidate_boxes[:, 3])
    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    anchor_area = max(0.0, float((anchor_box[2] - anchor_box[0]) * (anchor_box[3] - anchor_box[1])))
    cand_areas = np.maximum(0.0, candidate_boxes[:, 2] - candidate_boxes[:, 0]) * np.maximum(
        0.0, candidate_boxes[:, 3] - candidate_boxes[:, 1]
    )
    union = anchor_area + cand_areas - inter_area
    out = np.zeros(len(candidate_boxes), dtype=np.float64)
    valid = union > 0.0
    out[valid] = inter_area[valid] / union[valid]
    return out


def greedy_nms(detections: Sequence[Detection], *, iou_threshold: float = 0.45) -> list[Detection]:
    """对同一分组（同类别、同检测器、均有有效得分）执行标准贪心 NMS。"""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold 必须在 [0, 1] 区间内，当前为 {iou_threshold}")
    if len(detections) <= 1:
        return list(detections)

    scores = np.asarray(
        [float(d.score) if d.score is not None else 0.0 for d in detections], dtype=np.float64
    )
    boxes = _boxes_to_array(detections)
    order = np.argsort(-scores, kind="mergesort")

    kept_indices: list[int] = []
    while order.size > 0:
        anchor_idx = int(order[0])
        kept_indices.append(anchor_idx)
        if order.size == 1:
            break
        rest = order[1:]
        ious = _ious_against_one(boxes[anchor_idx], boxes[rest])
        order = rest[ious <= iou_threshold]

    return [detections[idx] for idx in kept_indices]


def weighted_box_cluster_nms(
    detections: Sequence[Detection],
    *,
    iou_threshold: float = 0.45,
    score_power: float = 1.0,
) -> list[Detection]:
    """基于置信度加权的候选框聚类聚合（借鉴 Mode-Seeking 思想）。

    相比标准贪心 NMS 直接丢弃次优重叠框，该方法将与主框 IoU 超过阈值的重叠候选框
    按置信度权重加权平均边界坐标，从而抵消离散滑窗步长带来的定位量化误差，
    提升预测框与真实目标的 IoU 贴合度，同时保留簇内最高得分与原始分数语义。
    """
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold 必须在 [0, 1] 区间内，当前为 {iou_threshold}")
    if len(detections) <= 1:
        return list(detections)

    scores = np.asarray(
        [float(d.score) if d.score is not None else 0.0 for d in detections], dtype=np.float64
    )
    boxes = _boxes_to_array(detections)
    order = np.argsort(-scores, kind="mergesort")

    clustered: list[Detection] = []
    while order.size > 0:
        anchor_idx = int(order[0])
        anchor_det = detections[anchor_idx]
        if order.size == 1:
            clustered.append(anchor_det)
            break

        rest = order[1:]
        ious = _ious_against_one(boxes[anchor_idx], boxes[rest])
        overlap_mask = ious > iou_threshold
        cluster_indices = np.concatenate(([anchor_idx], rest[overlap_mask]))

        # 若存在重叠簇成员，按非负相对权重对边界框坐标加权平均
        if cluster_indices.size > 1:
            cluster_scores = scores[cluster_indices]
            min_score = float(cluster_scores.min())
            if min_score > 0.0:
                weights = np.power(cluster_scores, score_power)
            else:
                # 兼容 SVM 决策值出现负值的情况，平移至严格正值再加权
                weights = np.power(cluster_scores - min_score + 1e-3, score_power)
            weights_sum = float(weights.sum())
            if weights_sum > 0.0:
                avg_coords = np.sum(boxes[cluster_indices] * weights[:, None], axis=0) / weights_sum
                # A positive weighted mean stays in the members' coordinate range.
                # Restore that invariant after floating-point summation, including
                # at image boundaries. Invalid incoming boxes still fail validation.
                members = boxes[cluster_indices]
                avg_coords = np.clip(avg_coords, members.min(axis=0), members.max(axis=0))
                avg_box = BoundingBox(
                    float(avg_coords[0]),
                    float(avg_coords[1]),
                    float(avg_coords[2]),
                    float(avg_coords[3]),
                )
                clustered.append(replace(anchor_det, bbox=avg_box))
            else:
                clustered.append(anchor_det)
        else:
            clustered.append(anchor_det)

        order = rest[~overlap_mask]

    return clustered


class ClassAwareNMSPostprocessor:
    """同类别、检测器及分数语义内执行 NMS。

    score_threshold 对所有输入生效；多检测器 Pipeline 应通过
    DetectorPostprocessor 将此策略仅路由到适用的检测器。
    """

    def __init__(
        self,
        *,
        method: str = "greedy",
        iou_threshold: float = 0.45,
        score_threshold: float | None = None,
        score_power: float = 1.0,
    ) -> None:
        if method not in {"greedy", "weighted_cluster"}:
            raise ValueError(f"不支持的 NMS 方法：{method!r}，可选 'greedy' 或 'weighted_cluster'")
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError(f"iou_threshold 必须在 [0, 1] 区间内，当前为 {iou_threshold}")
        self.method = method
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold
        self.score_power = score_power

    def process(self, detections: Sequence[Detection], frame: FramePacket) -> list[Detection]:
        """校验边界并按 ``(class_name, detector_id)`` 分组执行同类抑制。"""
        height, width = frame.image.shape[:2]
        for det in detections:
            det.bbox.validate_bounds(width, height)

        unscored: list[Detection] = []
        grouped: dict[tuple[str, str, str], list[Detection]] = defaultdict(list)

        for det in detections:
            if det.score is None:
                unscored.append(det)
                continue
            if self.score_threshold is not None and det.score < self.score_threshold:
                continue
            grouped[(det.class_name, det.detector_id, det.score_type)].append(det)

        outputs: list[Detection] = []
        for group_dets in grouped.values():
            if self.method == "greedy":
                kept = greedy_nms(group_dets, iou_threshold=self.iou_threshold)
            else:
                kept = weighted_box_cluster_nms(
                    group_dets,
                    iou_threshold=self.iou_threshold,
                    score_power=self.score_power,
                )
            outputs.extend(kept)

        outputs.extend(unscored)
        return outputs
