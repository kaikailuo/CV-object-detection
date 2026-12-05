# 自研 Haar 级联原型

本项目独立实现，采用 Python 标准库；不读取 OpenCV XML、不导入第三方预训练权重。独立 PGM CLI 可在 python -S 下运行。系统适配器 python_haar.py 使用 NumPy 公共图像协议，视频外壳使用 OpenCV，不能将整个应用称为无第三方依赖。

## 算法与模块

| 模块 | 职责 |
|---|---|
| image.py | P2/P5 8 位 PGM、不可变灰度图、裁剪、双线性缩放 |
| features.py | 整数积分图与平方积分图、五类直立 Haar 特征 |
| training.py | 加权树桩搜索、Discrete AdaBoost、级联、阈值校准、HNM |
| parallel.py | 多进程候选特征搜索，顺序与并行数值一致性测试 |
| model.py | 参数校验、级联分类、版本化 JSON 保存加载 |
| detector.py | 图像金字塔、多尺度滑窗、坐标恢复、相似框连通分组 |
| evaluation.py | IoU、最大数量一对一匹配、Precision/Recall/F1 |
| cli.py / demo.py | 独立训练、检测、评价、合成流程验收 |

特征为矩形和的加权和，除以 window_area × max(window_stddev, 1)。积分图与平方积分图用 Python 整数。树桩在 value < threshold 时返回 polarity，否则为 -polarity；搜索不同值之间的切分及两种极性，重复值不拆分。正负类初始各占一半权重，alpha=0.5*log((1-error)/error)，误差下限 1e-12，逐轮更新归一化。

train_cascade 接受独立 validation_positives/validation_negatives，仅用拟合集训练弱分类器；在前级通过的验证正窗口上校准当前阶段阈值，以条件验证误检率控制阶段停止。记录累计召回与误检，召回损失或排除收益不满足要求时拒绝该级；达到累计目标或预算即停止。不提供验证集的历史调用依训练正样本选阈值，明确标为 not held-out。预算耗尽不冒称目标达成。

HNM 从背景图及训练负图金字塔扫描，保留通过已有级联的窗口；按归一化像素去重、同图 IoU 与配额限制。它是有界确定采样，跨级可能再次出现困难窗口。拟合、验证、评价来源需按场景/身份隔离；精确哈希只能检测相同文件/像素，不能证明身份隔离。底层 train_stage 要求训练与验证窗口尺寸均严格等于 window_size。

检测按每层实际横纵比例恢复原图坐标；分组使用相似框连通分量及坐标平均，min_support 不等于 OpenCV minNeighbors。分数为最后一级 weighted_sum-stage_threshold，类型 python_haar_last_stage_margin，不是概率。

## 预算与实际候选数

| 配置 | 特征与级联预算 | 定位 |
|---|---|---|
| CLI --profile smoke / TrainConfig() | 24×24、step=4、最多256特征、3级、每级8弱分类器、负窗上限256、默认单进程 | 合成及轻量流程检查 |
| scripts/run_haar_prototype.py prepare | 24×24、step=3、max_features=4096，实际生成2056个；6级×最多64弱分类器、负窗1024、最多8进程 | 已有验证驱动候选的固定复现方案 |
| CLI 默认 --profile opencv-structure | step=1、最多162336特征、25级×最多211弱分类器、负窗2000、8进程 | 历史规模参考，完整25级未执行 |
| opencv-structure --pilot | 4096特征、1级，其他沿参考设置 | 历史成本探测，不是当前候选 |

max_features 是上限；实际数量受窗口、网格和模式限制，不保证等于上限。当前候选 model.json 实际保存2056个特征、6级、384个弱分类器。OpenCV 结构参考只借鉴规模，本实现是 Discrete AdaBoost，不恢复历史预训练 XML 的训练配方，也不声称等价。所有训练逻辑完整保留，未用占位实现替换。

## 入口与准备

快速合成训练、独立 detect/evaluate 和视频推理见根 README。train 读取各目录 *.pgm，正图缩至窗口，负图作为背景采窗；若提供已裁负窗口可显式加 --negative-crops。输出目录必须新建；JSON 非有限参数、缺失引用及越界特征会被拒绝。

评价清单路径相对 manifest，框为原图零基半开 xyxy，例如：

```json
{"purpose":"held_out_face_evaluation","images":[{"image":"scene.pgm","boxes":[[10,12,34,36]]},{"image":"background.pgm","boxes":[]}]}
```

默认 IoU>=0.5 最大数量一对一匹配，Precision=TP/(TP+FP)、Recall=TP/(TP+FN)、F1 为调和均值，分母无定义写 null。拒绝重复评价文件和与拟合/验证/校准/挖掘来源文件哈希重合的图片；只有显式 development_evaluation 角色可开发复测。允许开发复测不等于独立测试。

固定验证驱动候选复现须先按 data/README.md 准备完整数据，输出选择新目录。以下仅提供命令，本次交付整理不执行真实训练：

```powershell
$env:PYTHONPATH = 'src'
$run = 'data/processed/python_haar/my_prototype'
.venv/Scripts/python.exe scripts/run_haar_prototype.py prepare --output $run
.venv/Scripts/python.exe -S scripts/run_haar_prototype.py train --output $run
.venv/Scripts/python.exe -S scripts/run_haar_prototype.py verify --output $run
.venv/Scripts/python.exe scripts/run_haar_prototype.py evaluate --output $run
.venv/Scripts/python.exe scripts/run_haar_prototype.py integrate --output $run
```

prepare 使用 OpenCV 解码，固定数据划分和预算生成 PLAN/SPLIT；train 核心走标准库，保留逐级模型和源码快照；verify 重放 HNM 与哈希；evaluate 是开发评价；integrate 检查适配器与纯核心框/分数一致及视频链路。随附 candidate/PLAN.json 记录原运行环境，仅供追溯；新运行环境由脚本重新记录。通用 CLI train 的 smoke 命令不代替此验证驱动流程。

## 已有实际结果与限制

以下是 2026-12-04 归档结果摘录，本次未重新训练或重新评价真实数据。依据 main@6c417ad 的原型报告和本地 EVALUATION.json，候选 SHA256 见 resources.json。

100 张 MIT+CMU 开发图片、408 个派生 GT 框，输入最长边<=320、不放大，预测映回原图，IoU>=0.5 最大数量一对一匹配：

| 检测器 | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| 自研候选 |155|23063|253|0.6676%|37.9902%|1.3121%|
| OpenCV Default |147|66|261|69.0141%|36.0294%|47.3430%|

自研 scan=1.25/stride=4/min_support=1/epsilon=0.2；OpenCV scale=1.1/neighbors=3/minSize=24/level weight>=1.0、4.12.0 单线程。不同模型、扫描和分组，是整体检测器对照，不是统一权重下效率比较。无论文结果混入本项目实测。

MIT+CMU 原始特征点派生框尚未验证为完整脸框；30 图用于本轮校准，其余100图开发评价；数据在历史实验中已暴露，CBCL test 也被多次使用。原站建议 MIT+CMU 仅用于测试，本项目已将部分用于校准，应披露偏离而不能称独立测试。模型误检很多、缺少新的独立数据，不承担正式人脸任务，不承诺 Python 推理实时性。

方法参考 Viola–Jones 2004，以及 OpenCV 4.12 的 cascadedetect.cpp 工程流程；代码自行组织，不复制整份第三方实现。简化包含直立特征、粗网格、有界 HNM、独立分组策略、无 SIMD。模型训练元数据保留来源角色及哈希，不代表这些数据全部用于拟合。原始实验过程继续留在 main 与本地归档。
