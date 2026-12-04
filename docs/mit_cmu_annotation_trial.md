# MIT+CMU 标注框小范围试改

2026-12-04，负责人授权“先修修试试，记得备份”。本轮完成备份、12 图试标及冻结预测复评。原始数据、旧 manifest 和旧 OpenCV 预测没有覆盖；没有修改检测器、训练模型或降低 IoU 门限。

后续针对失败层抽取的八例试标已改变评分，原尺寸未分组候选实验亦发现较高候选覆盖。见[进一步追查记录](opencv_face_gap_followup.md)。本页 12 图结果继续保留，不能将其“分数不变”推广为所有标注修改都无影响。

## 备份与试改范围

原始数据和整理目录完整复制到 `data/processed/dataset_backups/20261204_mit_cmu_before_trial_01/`，共 264 个文件、103650371 字节。`backup_inventory.json` 保存原路径、备份路径、大小及 SHA256；复制后和试改后逐文件验证一致。

试改目录为 `data/processed/face_baseline/20261204_annotation_trial_01/`。其中 `dataset/` 为独立数据副本，原 `data/processed/mit_cmu/` 继续保留旧框，不需要回退。

从 A/B/C 子集中分别抽取 4 张只有一个原始标注目标的图片，共 12 张。按 `SHA256("annotation-trial-20261204:" + image_id)` 排序取样，选图不读取预测成绩。这个小样本不代表 511 个目标的总体分布，尤其不能代表拥挤多脸场景。

只看原图坐标网格，按前次审核的脸部轮廓规则填写新框；保留原六点和目标身份。11 个框作了修改，C/u2-cover 为抽象绘画，无法可靠确定解剖轮廓，保留旧框并标记待复核，没有删除目标。标注由单个助手完成，存在像素级不确定性，且审核者此前接触过部分检测输出；不能称为独立人工验证的正式新 GT。

在读取预测复评之前，`annotation_freeze.json` 已冻结选图清单、人工填写的试标坐标、变更清单和试标 manifest 的 SHA256。复评后没有再调整框。

## 固定预测的复评结果

沿用保存的 OpenCV 基线预测，IoU≥0.5，最大数量一对一匹配。不重新检测，因此这次变化只可能来自标注。

| 统计范围 | 修改前 TP/FP/FN | 修改后 TP/FP/FN | 修改前→后 Recall |
|---|---|---|---|
| 12 张试标图片 | 10 / 1 / 2 | 10 / 1 / 2 | 83.33% → 83.33% |
| 实际改框的 11 张 | 10 / 1 / 1 | 10 / 1 / 1 | 90.91% → 90.91% |
| 全部 130 张，仅 11 框更新的混合试验 | 375 / 114 / 136 | 375 / 114 / 136 | 73.39% → 73.39% |

12 图 Precision 前后均为 90.91%；全量混合试验 Precision 前后均为 76.69%。未改动的 118 张图片统计完全一致。全量副本仍有 500 个旧派生框，不是已完成全量重标的新基准。

虽然全部 11 个修改目标与现有预测的最大 IoU 上升，但没有目标跨过 0.5 门限，所以 TP/FP/FN 不变。例如 A/lacrosse 为 0.5694→0.7289，B/albert 为 0.5052→0.5848；B/tommyrw 为 0.3596→0.4934，仍未匹配。保持冻结框，不为使最后一例及格而继续移动边界。

这次只能说明脸部轮廓试标会改变框的重叠程度；没有证据声称它已提高检测器能力、修复整体低分或达到论文水平。也不能从 12 图分数不变推断剩余 499 个目标都不受标注影响。

## 产物及复现

试改目录中：

- `selection.json`：评分前固定的选图范围和标框规则。
- `raw_review/`：12 张原图局部及原始像素坐标网格，不显示检测输出。
- `manual_annotations.json`：11 个试标框、1 个暂缓项及边界不确定性说明。
- `changes.json`、`annotation_freeze.json`：旧框、新框、修改原因和冻结哈希。
- `dataset/manifest.json`：独立试标版本，协议为 `visible_face_manual_trial_mixed_v1`，状态明确为部分、单助手、未独立复核。
- `before_after_01.png` 至 `03.png`：旧派生框与试标框对照，不含检测输出。
- `comparison.json`：逐图匹配、分组统计和数据未变验证。

实际执行：

```powershell
.venv/Scripts/python.exe .tmp/backup_annotation_trial.py
.venv/Scripts/python.exe data/processed/face_baseline/20261204_annotation_trial_01/prepare_review.py
.venv/Scripts/python.exe data/processed/face_baseline/20261204_annotation_trial_01/apply_trial.py
.venv/Scripts/python.exe data/processed/face_baseline/20261204_annotation_trial_01/rescore_trial.py
```

均退出 0。备份与应用脚本拒绝覆盖既有目录。独立重跑需先使用新输出目录，不删除既有备份。`rescore_trial.py` 可在冻结文件不变时复核评分；后续临时追加的逐目标最大 IoU 明细亦记录于 comparison.json，原始匹配和汇总不受影响。

验证包含：264 个原始/备份文件哈希一致，副本 130 张原图及 PNG 哈希一致，511 条目标和六点数据保留，仅 11 个 bbox 变化，预测哈希未变，原基线逐图统计可重算一致，副本框坐标有效。生产代码未改动，未运行无关全项目测试。
