`haar/` 为获准实现的纯 Python 标准库教学版 Haar＋离散 AdaBoost 级联，
包含真实训练、JSON 模型、金字塔检测、分组和评价，没有复用第三方预训练模型。
独立 PGM 入口：`python -S -m cv_object_detection.detection.custom.haar`。

`python_haar.py` 适配现有 `Detector` 接口。外围图像协议及视频解码/展示仍有第三方
依赖，不能称为整个视频应用无第三方。
范围、用法及限制见[实现记录](../../../../docs/python_haar.md)。
第三方检测器仍位于 `detection/third_party/`；DummyDetector 仅为测试设施。
