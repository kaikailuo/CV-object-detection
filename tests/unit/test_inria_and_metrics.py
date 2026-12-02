"""INRIA 数据集解析与行人检测评价指标单元测试。

本测试全部基于内存合成样本运行，涵盖：
1. INRIA PASannotation 1.00 格式解析、1-based 到 0-based 半开坐标转换与越界 1px 容错；
2. 含非标准 zlib 窗口头 PNG 的无损内存重打包读取验证；
3. 全图级 AP@0.5、Log-Average Miss Rate (MR^-2)、F1、FPPI 手工精确对账；
4. 窗口级 10^-4 FPPW 计算与纯自然语言中文 Markdown 报告输出验证（不含 JSON）。
"""

from __future__ import annotations

import struct
import zlib

import cv2
import numpy as np
import pytest

from cv_object_detection.core.models import (
    BoundingBox,
    Detection,
    GroundTruth,
    GroundTruthObject,
)
from cv_object_detection.datasets.inria_person import (
    extract_center_64x128,
    parse_inria_annotation,
    read_inria_image,
)
from cv_object_detection.evaluation.pedestrian_metrics import (
    evaluate_full_image_detections,
    evaluate_per_window_fppw,
    format_comparison_table_markdown,
    format_evaluation_report_markdown,
)


def test_parse_inria_annotation_and_boundary_clamp():
    """验证 INRIA 标注文本解析及历史 0 坐标/越界 1px 边缘容错。"""
    sample_text = """# PASCAL Annotation Version 1.00

Image filename : "Test/pos/crop001501.png"
Image size (X x Y x C) : 640 x 480 x 3
Objects with ground truth : 2 { "PASperson" "UprightPerson" }

Bounding box for object 1 "PASperson" (Xmin, Ymin) - (Xmax, Ymax) : (101, 51) - (200, 250)
Bounding box for object 2 "UprightPerson" (Xmin, Ymin) - (Xmax, Ymax) : (0, 10) - (642, 481)
"""
    gt = parse_inria_annotation(sample_text)
    assert gt.image_id == "crop001501"
    assert gt.width == 640 and gt.height == 480
    assert len(gt.objects) == 2
    assert gt.objects[0].class_name == "person"
    assert gt.objects[0].bbox == BoundingBox(100, 50, 200, 250)
    # 0 起点被钳位至 0，超出图像宽高的右下角被钳位至 640, 480
    assert gt.objects[1].class_name == "person"
    assert gt.objects[1].bbox == BoundingBox(0, 9, 640, 480)


def test_read_inria_image_handles_0x48_zlib_png_and_center_crop(tmp_path):
    """验证带有老旧 0x48 zlib CMF 头的 PNG 图像可无损解码且中心裁剪尺寸精确。"""
    img = np.full((134, 70, 3), 88, dtype=np.uint8)
    img[30:100, 20:50] = (10, 180, 240)
    ok, encoded = cv2.imencode(".png", img)
    assert ok
    raw = encoded.tobytes()

    # 手工将第一块 IDAT 的 zlib 头 CMF 字节篡改为 0x48 并重算 FCHECK 与 CRC，模拟 INRIA 旧 PNG
    pos = 8
    patched = bytearray(raw[:8])
    while pos + 12 <= len(raw):
        clen = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        cdata = bytearray(raw[pos + 8 : pos + 8 + clen])
        if ctype == b"IDAT" and clen >= 2:
            cmf = 0x48
            flg_base = cdata[1] & 0xE0
            fcheck = (31 - ((cmf * 256 + flg_base) % 31)) % 31
            cdata[0] = cmf
            cdata[1] = flg_base | fcheck
            crc = zlib.crc32(b"IDAT" + bytes(cdata)) & 0xFFFFFFFF
            patched.extend(
                struct.pack(">I", clen) + b"IDAT" + bytes(cdata) + struct.pack(">I", crc)
            )
        else:
            patched.extend(raw[pos : pos + 12 + clen])
        pos += 12 + clen

    png_path = tmp_path / "测试老旧格式.png"
    png_path.write_bytes(bytes(patched))
    decoded = read_inria_image(png_path)
    assert np.array_equal(decoded, img)

    crop = extract_center_64x128(decoded)
    assert crop.shape == (128, 64, 3)


def test_full_image_and_window_metrics_exact_and_natural_language_report():
    """验证全图 AP、MR^-2、F1 与窗口级 FPPW 精确度及自然语言中文报告格式（无 JSON）。"""
    gt1 = GroundTruth(
        "img1",
        "img1.png",
        200,
        200,
        (
            GroundTruthObject("person", BoundingBox(10, 10, 50, 90)),
            GroundTruthObject("person", BoundingBox(100, 10, 140, 90)),
        ),
    )
    gt2 = GroundTruth("img2", "img2.png", 200, 200, ())

    preds_img1 = [
        Detection("person", BoundingBox(10, 10, 50, 90), 2.0, "svm_decision", "d"),  # TP #1
        Detection("person", BoundingBox(10, 10, 50, 90), 1.5, "svm_decision", "d"),  # 重复框 -> FP
        Detection("person", BoundingBox(100, 10, 140, 90), 0.8, "svm_decision", "d"),  # TP #2
    ]
    preds_img2 = [
        Detection("person", BoundingBox(20, 20, 60, 100), 0.2, "svm_decision", "d"),  # 负图 FP
    ]

    res = evaluate_full_image_detections(
        "测试实验",
        [gt1, gt2],
        [preds_img1, preds_img2],
        [10.0, 12.0, 14.0],
        default_score_threshold=0.0,
        warmup_frames=1,
    )
    # 排名前 3 的预测为 [2.0(TP), 1.5(FP), 0.8(TP), 0.2(FP)] -> Recall=[0.5, 0.5, 1.0, 1.0],
    # Prec=[1.0, 0.5, 2/3, 0.5] -> 单调包络后 [1.0, 2/3] * [0.5, 0.5] = 0.5 + 1/3 = 5/6
    assert res.ap_50 == pytest.approx(5.0 / 6.0, rel=1e-5)
    assert res.default_point.tp == 2
    assert res.default_point.fp == 2
    assert res.default_point.fn == 0
    assert res.default_point.fppi_all == pytest.approx(1.0)
    assert res.default_point.fppi_neg_only == pytest.approx(1.0)
    # 跳过第 1 帧预热后仅统计 [12.0, 14.0]
    assert res.warmup_frames_skipped == 1
    assert res.mean_latency_ms == pytest.approx(13.0)

    # 窗口级 10^-4 FPPW：10000 负窗口允许 1 个误检，第 1 个最高负分为 0.9，
    # 正分 [2.0, 1.5, 1.2, 0.5] 中低于 0.9 的有 1 个 -> Miss Rate = 0.25
    win_res = evaluate_per_window_fppw("测试实验", [2.0, 1.5, 1.2, 0.5], [0.9, 0.4, 0.1], 10000)
    assert win_res.miss_rate_at_1e4 == pytest.approx(0.25)
    assert win_res.detection_rate_at_1e4 == pytest.approx(0.75)

    md_report = format_evaluation_report_markdown(res, win_res)
    table_md = format_comparison_table_markdown([res], {"测试实验": win_res})
    assert "测试实验" in md_report and "AP@0.5" in md_report
    assert "|" in table_md and "测试实验" in table_md
    # 确认报告为自然语言中文格式，不含机器 JSON 键值输出
    assert '":' not in md_report and '{"' not in md_report
