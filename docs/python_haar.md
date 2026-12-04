# 纯 Python Haar 级联：训练、检测与评价

2026-12-04 验证驱动原型检查点：本轮增加独立于弱分类器拟合的验证窗口、逐级阈值校准与停止决策、真实背景 HNM 去重和重放核验。当前候选与完整运行命令见 [阶段成果报告](python_haar_prototype_checkpoint_20261204.md)。该轮不以扩大到16万特征或25级为目标；`scripts/run_haar_prototype.py` 的特征预算上限为4096，在24×24窗口、网格步长3下实际为2056个。下面保留此前实验说明，历史成绩不代表当前候选。

历史实验：[4096特征、10级训练与固定评价](python_haar_large_10stage.md)已完成，训练122秒；整图F1较同特征池3级提升，但测试Recall下降，真实效果仍未达标。

独立CLI的历史默认配置仍为[OpenCV结构参考方案](python_haar_opencv_structure.md)，并支持单模型内部CPU多进程搜索；此前的小预算仅作smoke/demo用途。该方案已完成3级成本短训，完整25级尚未运行。当前验证驱动原型使用检查点报告中的固定预算实验脚本，不使用该历史默认配置。

更早的模型修正见[训练和级联长度修正](python_haar_repair_20261204.md)：整图误检降低78.9%，F1由0.98%至3.94%，该候选仍不适合作为可靠人脸检测器。

2026-12-04 负责人授权在当前分支实现训练和检测，优先保证全链路真实可运行，不要求达到既有人脸精度。下面记录已实现的教学版范围；合成图流程成绩不能解释为人脸检测效果。

## 实现与依赖边界

独立入口 `cv_object_detection.detection.custom.haar` 的图像读写、缩放、积分图/平方积分图、特征计算、离散 AdaBoost、级联训练、多尺度扫描、分组、绘图和评价只用 Python 标准库。不读取 OpenCV XML，不使用第三方预训练权重，不调用 OpenCV、NumPy、scikit-learn、Pillow、Numba 或本地算法扩展。

`detection/custom/python_haar.py` 是接入原系统的可选适配器，遵循 `Detector` 生命周期及原图半开 xyxy 协议；它导入原系统依赖 NumPy 的公共数据结构，视频入口仍由 OpenCV 读取/展示。**纯标准库指独立 PGM 全链路及算法核心，不表示原视频系统已移除第三方依赖。** 如果整个应用禁止第三方，应使用独立入口。

原 OpenCV 默认配置及[人脸基线冻结记录](face_detection_stage_freeze_20261204.md)保留。新后端必须显式选择。

## 模块与计算约定

| 文件（相对 `detection/custom/haar/`） | 职责 |
|---|---|
| `image.py` | 不可变灰度像素、P2/P5 PGM、裁剪、双线性缩放 |
| `features.py` | 整数积分图/平方积分图、五种直立 Haar 特征 |
| `training.py` | 加权树桩搜索、AdaBoost、阶段阈值拟合、难负样本重采样 |
| `model.py` | 级联执行、模型校验、版本化 JSON 保存/读取 |
| `detector.py` | 金字塔、滑窗、坐标还原、相似矩形连通分组 |
| `evaluation.py` | IoU、最大数量一对一匹配、Precision/Recall/F1 |
| `cli.py` / `demo.py` | 命令行调度与明确标记的合成图流程验收 |

积分图矩形和使用四角相减及 Python 整数。特征为矩形和的加权和，权重面积相消，常量图响应为零。特征值除以 `window_area * max(window_stddev, 1)`，训练和检测使用同一公式。

树桩规则：特征值严格小于阈值返回 `polarity`，否则返回 `-polarity`。训练搜索所有不同特征值之间的可分割位置与两种极性，重复值不能拆开。正负类初始各分配一半总权重；系数为 `0.5 * log((1-error)/error)`，误差下限 `1e-12`，每轮按 AdaBoost 更新并归一化权重。

`train_cascade` 同时传入 `validation_positives` 和 `validation_negatives` 时，弱分类器仅拟合训练样本；每轮在前级通过的验证正窗口上按目标命中率选最高可行阈值，并以条件验证误检率决定是否结束当前级。对新阶段记录全验证集累计指标；违反累计召回下限或背景排除收益过低时拒绝该阶段，保留上一个已接纳模型；达到累计误检目标或阶段预算则停止。未提供验证集的历史调用仍按训练正样本选阈值，并明确标记 `not held-out`。未达到阶段误检目标会记录 `target_met=false`，不将预算耗尽描述为达标。

下一阶段从 `mining_backgrounds`（若提供）及原训练负图片扫描，只保留通过已有级联的窗口。挖掘按归一化像素去重，并对同图重叠框和每图配额设限；记录扫描、通过、重复、重叠剔除与有效数量。它是确定顺序的有界采样，跨级可以再次出现仍然困难的窗口，不是新增独立背景的保证。验证图片和评价图片不得由调用方放入挖掘池；像素重合检查不能代替源图/身份划分。

默认 24×24 窗口、步长 4 的特征网格、固定种子选择至多 256 个特征、最多 3 级、每级最多 8 个树桩、每轮最多 256 个不同负窗口。这些是教学实验预算，不是论文/OpenCV 的模型参数。负样本池按确定顺序截断，未实现大规模均匀采样训练系统。

检测使用原图缩小金字塔和固定基础窗口，按每层实际宽高比分别还原坐标。小于基础窗口的图片返回空结果。分组采用相似框连通分量及坐标均值；`min_support` 是组内最少框数，与 OpenCV `minNeighbors` 语义不同。得分为最后一级 `weighted_sum-stage_threshold`，只有通过全部级联才输出，不是概率或 OpenCV level weight。

## 独立运行：不安装第三方依赖

在仓库根目录 PowerShell：

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -S -m cv_object_detection.detection.custom.haar demo --output data/processed/python_haar/my_flow
```

`-S` 禁止加载 site-packages。输出目录必须不存在，避免覆盖既有模型和实验。命令生成 12 个正图案、12 个负图案及 3 张独立种子的场景，实际训练、保存、重载、检测和评价。产物为：

- `training/model.json` / `training_report.json`：真实训练参数、输入哈希、每级误差、停止原因和耗时。
- `detection/detections.json` / `overlay.pgm`：原图坐标框与实际绘制结果。
- `evaluation/evaluation.json`：逐图结果及 IoU≥0.5 一对一累计指标。
- `FLOW_CHECK.json`：完成步骤，明确标记 `synthetic_flow_check_not_face_accuracy`。

简单图案可能训练一级后即耗尽负样本，程序不会凑级数。专门测试另行验证实际训练两级及重新挖掘前级误检。

## 自备真实图片训练与评价

正样本放已裁好的脸部 PGM，将缩放至基础窗口。负样本放确认无人脸的 PGM 背景，将在金字塔上采样。第一版只支持 8 位 P2/P5 PGM，不直接读 PNG、JPEG、GIF 或压缩视频。

```powershell
python -S -m cv_object_detection.detection.custom.haar train --positives data/samples/my_faces --negatives data/samples/my_backgrounds --output data/processed/python_haar/my_train
python -S -m cv_object_detection.detection.custom.haar detect --model data/processed/python_haar/my_train/model.json --image data/samples/my_test/scene.pgm --output data/processed/python_haar/my_detect
python -S -m cv_object_detection.detection.custom.haar evaluate --model data/processed/python_haar/my_train/model.json --manifest data/samples/my_test/manifest.json --output data/processed/python_haar/my_eval
```

评价清单图片路径相对清单文件，框是原图像素、零基半开 xyxy：

```json
{
  "purpose": "held_out_face_evaluation",
  "images": [
    {"image": "scene.pgm", "boxes": [[10, 12, 34, 36]]},
    {"image": "background.pgm", "boxes": []}
  ]
}
```

评价拒绝与训练源文件 SHA256 相同的图片以及重复评价文件；哈希只能发现完全相同的文件，不能代替按身份/场景划分。分母为零的指标写 JSON `null`。模型使用版本化 JSON，不用 pickle；异常格式、非有限参数、越界特征、缺失特征引用明确报错。

历史初测用 CBCL 的500张真实人脸和256张非脸训练，完成官方24,045张裁剪图及MIT+CMU130张整图开发复测，见[真实数据初测](python_haar_real_evaluation_20261204.md)。当前检查点从MIT+CMU固定30张图提取验证窗口，其余100张作本轮整图开发评价；不改原图片和标注，也不再称这130张图为独立测试集。CBCL官方test也已多次使用，当前缺少可认证的全新独立测试数据。

## 可选视频集成

此入口需要原系统依赖；训练/检测算法走自研。先训练 JSON，再运行：

```powershell
python -m cv_object_detection.system --video example.mp4 --mode face --face-backend python --face-model data/processed/python_haar/my_train/model.json --face-scale-factor 1.25 --python-face-stride 4 --python-face-min-support 1 --max-frames 30 --output data/processed/python_haar/my_video
```

自研后端要求显式 JSON 模型，默认仍是 `--face-backend opencv`。OpenCV 专属的均衡、最小窗口和邻居参数不用于自研后端；纯 Python 扫描不承诺实时性。

## 验证与限制

测试以直接逐像素和核对积分图和特征，以暴力枚举核对树桩最优误差；覆盖重复值、级联拒绝、两级训练、模型保存/重载、边界窗口、坐标、分组、最大匹配、训练/评价重合和生命周期。`python -S` 子进程执行独立完整流程；另实际运行训练模型的视频解码/检测/渲染集成测试。

方法参考 [Viola–Jones 2004](https://faculty.cc.gatech.edu/~hic/CS7616/Papers/Viola-Jones-2004.pdf)及 [OpenCV 4.12 处理阶段](https://github.com/opencv/opencv/blob/4.12.0/modules/objdetect/src/cascadedetect.cpp)，自行组织代码，不复制整份源码、不声称逐位等价。主要简化为直立特征、粗网格子集、离散 AdaBoost 树桩、有界难负样本池、自定扫描/归一化/分组细节。当前已支持验证集阈值校准及CPU多进程特征搜索，没有SIMD优化。

当前交付是可运行的教学原型，真实图片初测已记录但检测效果很弱，论文水平精度和实时性能未达成。测试通过不保证没有缺陷，以实际执行记录为准。

2026-12-04 已执行：全仓库 `pytest -q` 为 **192 passed, 1 skipped**，其中本次新增的核心、适配器和视频集成共 22 项全部通过；跳过的是原有可选资源测试。修改范围的 `ruff check` 和 `git diff --check` 通过。Windows 沙箱的默认临时目录权限影响过既有 IPOL 测试，改为仓库内临时目录后完整回归通过，没有修改 IPOL 代码或跳过失败项。

复现命令（临时目录、输出目录均使用尚未存在的新名称）：

```powershell
New-Item -ItemType Directory .tmp/python-haar-test-temp | Out-Null
$env:TEMP = (Resolve-Path .tmp/python-haar-test-temp).Path
$env:TMP = $env:TEMP
.venv/Scripts/python.exe -m pytest -q --basetemp .tmp/python-haar-pytest
```

本地独立流程产物保存在 `data/processed/python_haar/20261204_flow_01/`；第二次完整运行保存在 `20261204_flow_02/`，其 `verification.json` 确认 `-S` 下未加载任何第三方模块，两次训练模型参数完全相同，并记录产物 SHA256。未自动提交或推送。
