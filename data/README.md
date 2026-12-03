# 数据目录与本地数据集

## INRIA Person 原始数据

2026-12-03，负责人提供的根目录 `INRIAPerson/` 已整体归档到
`data/raw/INRIAPerson/`，保留内部目录与文件字节。归档阶段未训练或重新划分数据。

随后已完成独立的V6a/V6b二阶段训练实验，产物位于
`data/processed/v4_hnm/20261203_train_01/`；未通过综合效果验收，不替换原模型。
详见 [V6实验结果](../docs/v6_training.md)。原始数据仍保持不变。

|内容|目录|文件数|
|---|---|---:|
|训练正图/标注|`Train/pos`、`Train/annotations`|各614|
|训练负图|`Train/neg`|1218|
|训练标准正窗口|`96X160H96/Train/pos`|2416|
|测试正图/标注|`Test/images`、`Test/annotations`|各288|
|测试负图|`Test/neg`|453|
|测试标准正窗口|`70X134H96/Test/pos`|1126|

`Test/images` 是该份数据的原始命名，现有适配器支持，无需改成 `Test/pos`。
7027个文件共1008665728字节；全部图片解码成功，移动前后逐文件SHA256一致。
全图适配器解析出训练集1832张/1237个人体框，测试集741张/589个人体框。
部分PNG有旧ICC配置警告，图像解码成功，未重写原文件。

核验与逐文件清单位于
`data/processed/dataset_inventory/20261203_inria_local_01/`。
这只证明本地完整性及移动未改字节；原下载URL和压缩包校验值尚未提供，
不据此宣称已对照原发布者归档认证。许可与来源仍需沿用原提供方要求核实。

原始图片、标注与列表留在 `raw/`；后续V6a/V6b的分组清单、特征缓存、
模型、视频与报告放在独立 `processed/v4_hnm/<run_id>/`，不写回原数据目录。
已有Test历史上反复参与实验，只能按实际使用史标为回归集，不能重新称为独立测试。
原始数据受现有 `.gitignore` 保护，不提交大体积文件。

## 其他数据与历史说明

成员 A 新增 MIT+CMU 正面人脸数据：原包和官方特征点页保存在 `raw/mit_cmu/`，
原始 GIF、无损 PNG、派生框和 manifest 保存在 `processed/mit_cmu/`。
IPOL 源码/Eigen 归档在 `raw/ipol/`，本地构建在 `processed/ipol_face/`。
这些内容均被忽略，不提交到 Git。步骤见 `docs/face_baseline.md`；
特征点派生框未经人工审核，使用与评价限制见 `docs/mit_cmu_protocol.md`。

以下为原有 VOC 联调样本说明与历史结果，不能代替人脸测试标注。

- `raw/`：人工放置的原始数据包，当前为 `VOCtrainval_06-Nov-2007.tar`。
- `samples/voc2007/`：选择性提取的 30 个 JPEG、30 个原始 XML 和 manifest.json。
- `processed/`：Ground Truth 预览、样本幻灯片视频、Dummy 演示输出。

三个目录的内容全部被 `.gitignore` 排除，不提交图片、原始标注、视频或数据包。
当前可复现的摘要保存在本说明及 `docs/validation.md`，不必提交数据产物。

## 来源、引用与使用限制

本地包来源标识：[PASCAL VOC 2007 官方页面](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/)，
使用 trainval，未使用 test，不重复下载。文件名不构成真实性保证，脚本记录本地文件 SHA256。
XML 语义参考[官方 development kit 文档](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/htmldoc/index.html)。
图片可能来自 Flickr；官方页面要求遵守对应图片的使用条款，不应宣称整个数据集适用
本仓库许可证或单一宽松许可证。完整 XML 中的 source/owner 信息保持原样。
课程中仅作本地联调与演示；公开传播原图或衍生图前需核对相应权利和条款。

报告使用数据时引用：Everingham, M.; Van Gool, L.; Williams, C. K. I.; Winn, J.;
Zisserman, A. *The PASCAL Visual Object Classes Challenge 2007 (VOC2007) Results*。
这批样本不意味着本项目已实现所有 VOC 类别的检测。

## 抽样与坐标约定

先读取八类 `ImageSets/Main/*_trainval.txt` 索引（标签 0 或 1，包括仅有 difficult 的图片），
每类候选按 SHA256(`seed:class_name:image_id`) 排序；按固定类别顺序轮询，
每轮选一张尚未选择的图，直到 count。默认 seed=2007、count=30。
只扫描 tar 目录和必要索引，读取选中的 30 对文件，不展开整个数据集或解析全部 XML。
输出路径必须不存在，避免覆盖已有样本；重复验证可指定新的 `--output` 路径。
异常发生在写入阶段时可能留下部分输出，检查后另选路径重新执行。

保留整份 XML 和图片中的全部顶层类别/目标，内部 GroundTruth 同时保留 flags 和 parts。
不转 YOLO，不过滤 difficult/truncated。VOC 一基包含边界转换为内部零基半开边界：
`(xmin-1, ymin-1, xmax, ymax)`，小数部件坐标不截断。
manifest 包含原包/每张图片/每份 XML 哈希、图片 ID、选择原因、尺寸、类别图像/对象数量、
difficult/truncated 分布、种子、算法版本、各类配额和候选数。

抽样主要保证类别覆盖与可复现，不保证对目标尺寸、遮挡或真实视频分布具有统计代表性。
不得据此报告无偏 mAP 或泛化性能。`preview_voc2007_sample.py` 生成的是 **Ground Truth**，
`dummy_demo/` 生成的是**合成测试框**，两者都不是已训练模型的真实预测。

## 本次结果

30 张图、14 类、126 个顶层目标。八个采样类别的“出现图片数 / 目标数”：

| 类别 | 图片数 | 目标数 |
|---|---:|---:|
| person | 13 | 35 |
| car | 6 | 25 |
| bicycle | 5 | 8 |
| bus | 5 | 5 |
| dog | 4 | 4 |
| cat | 4 | 5 |
| chair | 4 | 13 |
| bottle | 4 | 5 |

同时保留 boat、diningtable、horse、motorbike、pottedplant、sofa。
一图多类，图片数之和可超过 30。抽样配额与实际类别出现数量不同，详见 manifest。
