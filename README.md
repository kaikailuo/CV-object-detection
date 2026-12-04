> 当前代码结构和运行入口见[代码整理说明](docs/code_organization_20261204.md)。最新自研Haar候选已完成验证集驱动训练、真实背景HNM、保存加载与视频集成：[原型检查点报告](docs/python_haar_prototype_checkpoint_20261204.md)。模型6级、384个弱分类器；完整链路已跑通，但误检很多，缺少全新独立测试数据，默认仍为OpenCV。
>
> 历史实验：[4096特征、10级CPU并行训练及评价](docs/python_haar_large_10stage.md)训练122秒，整图F1从同特征池3级的1.57%升至7.26%，但Recall下降，效果仍未达标。[结构方案与短训](docs/python_haar_opencv_structure.md)及旧模型保留，全特征25级尚未运行；视频外围仍使用原系统依赖。
>
> 2026-12-04 OpenCV 人脸实验已阶段冻结：正式默认保持不变；1.5倍/门限3.0与2倍/门限3.5作为离线候选，三项开发指标均超过80%，尚未独立或视频验收。基线状态见[阶段冻结记录](docs/face_detection_stage_freeze_20261204.md)。
>
> Default Haar 已正式启用 opencv_level_weight >= 1.0，Alt保持无分数过滤。实施依据与正式入口证据见 [人脸阈值冻结](docs/haar_threshold_freeze.md)。

> 2026-12-03 交付入口已接入 V1b，CLI 默认行人预设为 v1b，需提供标定 NPZ。冻结参数、修复和验收边界见 [交付基线](docs/delivery_baseline.md)。

# 实时目标检测系统

北京邮电大学 2026 年计算机视觉课程设计项目。

## Vue 展示应用

前端工程位于根目录 [`App/`](App/README.md)，Python 服务适配位于
`src/cv_object_detection/web/`；二者复用现有检测 Pipeline，保持目录职责分离。
支持视频/后端摄像头检测、参数配置、结果回看与下载、同输入实验对比。
从仓库根目录运行：

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-web.lock
npm ci --prefix App
npm run build --prefix App
.venv/Scripts/python.exe -m cv_object_detection.web
```

打开 <http://127.0.0.1:8000>。目录架构、接口与已知限制见 [Web 应用说明](docs/vue_app.md)。
原命令行入口及检测算法保持不变；Web 依赖为可选安装。

## 项目简介

本项目面向计算机视觉课程设计第 5 题，目标是使用 Python 构建一个能够处理视频帧、执行目标检测并实时展示检测结果的视觉应用系统。

项目关注的不只是调用某个检测模型，还包括完整的工程处理流程：视频输入、帧采集、图像预处理、目标检测、结果整理以及可视化展示。系统将尽量采用模块化设计，使不同图像处理方法和检测算法能够独立验证、替换与扩展。

> 已完成 OpenCV Haar 人脸与 HOG-SVM 行人的初步联合集成，统一入口支持视频、摄像头、
> OpenCV 窗口与检测视频输出。IPOL 保留为离线对照；DummyDetector 仅用于原演示和测试。
> 本机已恢复负责人提供的 V1b 标定及 V3/V4/V5 所需权重，资源加载与联合链路检查通过；
> 模型不随 Git 分发，新克隆环境仍需自行准备。见[检查点接入记录](docs/pedestrian_checkpoints_import_20261205.md)。
> 最终算法配置仍待验收决定；禁止深度学习及大模型检测路线。

## 项目目标

- 建立稳定的视频输入与逐帧处理流程。
- 支持按需配置图像预处理方法，并能够比较不同处理策略的效果。
- 设计可扩展的检测器管理机制，允许接入不同算法和模型。
- 将不同检测器的输出整理为统一的数据结构。
- 对检测结果进行必要的后处理，并在界面中展示目标位置、类别及运行信息。
- 通过可复现的实验评价检测效果、运行速度和系统稳定性。
- 对照课程要求和指定参考论文，准确说明算法原理、实现来源及项目实际完成的工作。

## 总体处理流程

```text
视频输入
   ↓
帧采集
   ↓
图像预处理
   ↓
目标检测
   ↓
结果整理与后处理
   ↓
结果渲染与展示
```

各阶段职责：

| 模块 | 主要职责 |
|---|---|
| 视频输入 | 接入摄像头、本地视频或后续确认的视频源 |
| 帧采集 | 解码视频、获取图像帧及必要的帧信息 |
| 图像预处理 | 提供可配置的滤波、增强、尺寸调整等处理能力 |
| 目标检测 | 调度一个或多个检测器，完成目标识别与定位 |
| 结果整理 | 统一坐标、合并检测结果、处理重复候选框 |
| 结果展示 | 绘制检测框、类别、统计信息及性能指标 |

## 架构设计原则

### 1. 模块化 Pipeline

视频处理、图像处理、检测、后处理和展示各自承担明确职责。界面层不直接承担核心算法逻辑。

### 2. 可插拔的图像处理方法

通用预处理方法与检测器专属预处理分开管理。公共预处理应可配置或关闭，避免未经验证的处理步骤影响检测效果。

### 3. 多检测器混合架构

系统通过统一的检测器接口和管理模块组织算法，不强制“一个类别只能对应一个算法”，也不强制“一个算法只能检测一个类别”。

因此，未来可以按实验需要采用：
- 一个检测器负责一个类别；
- 一个检测器负责多个类别；
- 多个检测器共同处理同一类别；
- 为不同类别选择不同的算法或模型。

### 4. 第三方实现优先，按需自研

开发初期优先使用成熟的第三方库验证功能与效果，降低试错成本。第三方 API 通过适配层接入，避免与系统其他模块强耦合。

是否将某个组件替换为自研实现，由项目负责人结合课程要求、实验结果和工作量另行决定。在获得明确决定前，不提前开展对应的自研实现。

### 5. 统一结果协议

各检测器输出统一的数据结构，供后处理和界面消费。保留检测器来源及分数语义，避免把不同算法的原始评分误认为可直接比较的概率。

## 课程与参考资料

- 课程大作业题目：2026 年计算机视觉大作业，第 5 题。
- 指定参考论文：P. Viola and M. Jones, *Robust Real-Time Face Detection*, International Journal of Computer Vision, 2004。
- 课程知识参考：目标检测与跟踪、图像检索与分类、滤波器等课程课件。

课程资料用于帮助理解和解释相关视觉方法，不意味着项目必须把所有课件算法都实现一遍。最终报告应以实际代码、实际使用的模型和真实实验结果为依据。

## 算法参考实现与候选实验基线

| 来源 | 定位与当前状态 |
|---|---|
| Viola–Jones 2004 | 指定论文，提供理论与方法依据；论文结果仅作文献参考 |
| [IPOL 2014](https://www.ipol.im/pub/art/2014/104/) | Yi-Qing Wang 的 *An Analysis of the Viola-Jones Face Detection Algorithm* 及独立实现，作为学术分析与后续复现参考 |
| [OpenCV Haar Cascade](https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html) | 成熟的第三方工程实现，作为候选工程性能基线 |
| 本项目工作 | 数据协议、调度、Pipeline、数据准备、检测适配与展示；行人分支另含传统特征处理、训练和实验代码。行人训练产物已本地接入，组员历史实验结论未因本次加载检查而重新确认；第三方模型调用与项目代码分别归属 |

截至当前项目调研，尚未找到可确认由 Viola–Jones 原论文作者发布的完整官方开源实现；
这不是对其是否存在的最终判断。IPOL 实现不得称为原论文作者的官方代码。
成员 A 已按负责人要求接入 OpenCV Haar 工程基线，并为 IPOL 配套源码增加可选子进程适配。
两者使用各自模型；现系统默认仍为 OpenCV，新增的自研教学版使用自行训练的 JSON 模型，范围与效果见[自研记录](docs/python_haar.md)。

计划区分使用各自模型的检测器整体对比，以及条件允许时统一权重、预处理和参数的实现对比。
当前人脸数据工具使用未人工审核的特征点派生框，仅支持探索性评价。结果须区分论文报告、第三方项目结果和本项目实测，只有数据集、测试协议
和评价口径一致时才直接比较数值。具体规划见 [`PROJECT_SPEC_V1.md` 第 4.6、11.3 节](./docs/PROJECT_SPEC_V1.md)。
HOG + Linear SVM 行人检测已通过组员分支接入；本次只做集成，没有重新训练或修改核心算法。
组员开发记录保留在 `hycdocs/`，其实验主张不因合并而视为已验收。

## 技术栈

| 类别 | 当前约定 |
|---|---|
| 主要开发语言 | Python |
| 图像处理与视频处理 | NumPy 2.2.6、opencv-python 4.12.0.88（基础视频/图像适配） |
| 检测算法与模型 | Haar 人脸、HOG-SVM 行人基线及 V3/V4/V5 接口；IPOL 离线对照 |
| 后处理 | 按检测器路由，再按类别、检测器及分数语义分组；保留行人原两级处理 |
| 可视化界面 | OpenCV 窗口、JPEG、MP4/AVI 输出；无 Web 服务 |
| 测试与实验工具 | pytest 8.4.2、Ruff 0.14.6；人脸数据与固定工作点评价工具 |

依赖及其使用范围见 [`docs/dependencies.md`](./docs/dependencies.md)。OpenCV 使用安装包附带 XML，
IPOL 模型嵌入其源码，版本和哈希在运行/构建时记录。

## 项目状态

- [x] 明确课程设计任务方向。
- [x] 初步确定分层 Pipeline。
- [x] 确定检测器可扩展、类别与算法不强制一一对应。
- [x] 确定第三方实现优先、自研实现按需授权的原则。
- [x] 完成项目目录与核心接口设计。
- [ ] 验证首批检测器及图像处理方案。
- [x] 完成人脸、行人、联合检测三种模式的统一视频入口和初步集成测试。
- [x] 完成 OpenCV 窗口与带框视频输出；摄像头硬件验证仍待完成。
- [ ] 完成最终展示交互与硬件验收。
- [ ] 完成系统测试、性能评估和实验分析。
- [ ] 完成设计文档、演示视频与讲解 PPT。

## 统一系统入口

从仓库根目录运行。`--mode` 必须显式指定；行人默认 `baseline` 只是本次集成基线，
不代表最终算法选型。输出目录必须尚不存在，避免覆盖历史结果。

```powershell
.venv/Scripts/python.exe -m cv_object_detection.system --video path/to/input.mp4 --mode face --output data/processed/system_face
.venv/Scripts/python.exe -m cv_object_detection.system --video path/to/input.mp4 --mode pedestrian --pedestrian-preset baseline --output data/processed/system_pedestrian
.venv/Scripts/python.exe -m cv_object_detection.system --video path/to/input.mp4 --mode both --pedestrian-preset baseline --display --output data/processed/system_both
.venv/Scripts/python.exe -m cv_object_detection.system --camera 0 --mode both --display --max-frames 300 --output data/processed/system_camera
```

默认持续运行到 EOF 或窗口按 `q`；`--max-frames N` 限制帧数。默认保存 `detections.mp4`，
`--output-format frames` 保存 JPEG，`both` 同时保存。`--video-fps 30` 仅决定输出播放速率，
不会限速处理或沿源时间戳重采样；需要原播放速度时显式设置源 FPS。
每次保存 `run.json`（实际模型、哈希、配置、统计及失败状态）和 `frames.jsonl`
（逐帧原图坐标检测结果及完整阶段耗时）。处理 FPS 与主循环吞吐分别计量，不能当作传感器到显示延迟。

人脸参数包括 `--face-model`、`--face-scale-factor`、`--face-min-neighbors`、
`--face-min-size`、`--face-equalize-hist`。公共预处理默认关闭，只有显式传入
`--blur-kernel 3` 才启用；这不预设模糊会提升效果。
安装或重新执行 `.venv/Scripts/python.exe -m pip install --no-deps --no-build-isolation -e .`
后，也可通过 `.venv/Scripts/cv-detect.exe` 使用同样参数。

V3 `hnm_single_stage`、V4 `two_stage_best`、V5 `realtime_fast` 共用原行人预设数值，
通过 `--pedestrian-preset` 选择。本机已接入原训练产物，其他环境需自行准备，放到
`data/processed/pedestrian_models/`，或用 `--models-dir` 指定目录：

| 产物 | 用途与需要的预设 |
|---|---|
| `inria_hnm_linear_svm.npz` | V3/V4/V5 的 HOG 线性 SVM 权重 |
| `train_box_calibration.npz` | V3/V4/V5 的训练集边框标定 |
| `inria_stage2_multifeature_svm.npz` | V4 多特征精排器、标准化参数与融合系数 |

```powershell
.venv/Scripts/python.exe -m cv_object_detection.system --video path/to/input.mp4 --mode both --pedestrian-preset two_stage_best --models-dir data/processed/pedestrian_models --output data/processed/system_v4
.venv/Scripts/python.exe -m cv_object_detection.system --video path/to/input.mp4 --mode both --pedestrian-preset realtime_fast --models-dir data/processed/pedestrian_models --output data/processed/system_v5
```

资源缺失时禁止自动降级或用基线结果冒充 V3/V4/V5。本次未重新训练。
独立人脸/行人演示、训练与实验脚本全部保留，行人演示也使用同一严格资源检查。
实际验证数据、完整检查命令、性能与未解决问题见 [集成报告](docs/integration_report.md)。

## 安装与原有最小演示

支持 Python 3.11–3.13，本次验证使用 3.13.18。以下命令在项目根目录运行，
无需激活虚拟环境（macOS/Linux 将 `.venv/Scripts/python.exe` 替换为 `.venv/bin/python`）：

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-dev.lock
.venv/Scripts/python.exe scripts/prepare_voc2007_sample.py
.venv/Scripts/python.exe scripts/preview_voc2007_sample.py
.venv/Scripts/python.exe scripts/make_sample_video.py
.venv/Scripts/python.exe -m cv_object_detection.demo --video data/processed/sample_slideshow.avi --max-frames 6
.venv/Scripts/python.exe -m pytest
.venv/Scripts/python.exe -m ruff check src scripts tests
.venv/Scripts/python.exe -m ruff format --check src scripts tests
```

原包需事先放在 `data/raw/VOCtrainval_06-Nov-2007.tar`；工具不负责下载。
抽样输出目录必须不存在，已准备过可跳过该命令，或用 `--output` 指定另一目录。
未准备真实样本时 pytest 仍可运行，唯一 `sample` 测试将跳过。
仅运行无需真实数据的检查：`python -m pytest -m "not sample"`。

Dummy Demo 默认将带合成框的 JPEG 保存到 `data/processed/dummy_demo/`；
换成本地视频使用 `--video path/to/video.mp4`，摄像头使用 `--camera 0`。
可加 `--display` 使用 OpenCV 简单窗口（按 q 退出），或加 `--blur-kernel 3`
显式启用公共高斯滤波。所有 Demo 输出仅用于流程检查，不是真实预测。
帧保存会使用磁盘空间，默认最多 60 帧；用 `--max-frames` 明确控制。

如果 Python 安装缺少 ensurepip，创建环境可能提示 pip 初始化失败。
可使用全局 pip 22.3+ 的替代入口：

```powershell
python -m venv .venv --without-pip
python -m pip --python .venv/Scripts/python.exe install -r requirements-dev.lock
```

详细说明：[`模块契约`](./docs/module_contracts.md)、[`架构及并行任务建议`](./docs/architecture.md)、
[`协作规范`](./CONTRIBUTING.md)、[`数据来源与抽样`](./data/README.md)、
[`本次验证记录与目录树`](./docs/validation.md)。

## 人脸检测基线（成员 A）

详细安装、MIT+CMU 数据准备、OpenCV 图片/视频/摄像头演示、IPOL 本地构建和对照命令见
[`docs/face_baseline.md`](./docs/face_baseline.md)。数据标注与匹配限制见
[`docs/mit_cmu_protocol.md`](./docs/mit_cmu_protocol.md)，本机实测见
[`docs/face_validation.md`](./docs/face_validation.md)。当前派生框指标不是原论文复现结果。

人脸 Demo 的视频/摄像头输入默认保存带框 `detections.mp4`，用 `--output-format frames`
可改为逐帧图片，`--output-format both` 同时保存。已有图片用 `scripts/frames_to_video.py`
合成，播放帧率由 `--fps` 指定，不代表原始采集或检测速度。

## 可选行人嵌套框去重

V4可显式添加`--pedestrian-nested-suppression`启用几何去重，默认关闭。
标注图片上减少了部分误检，但视频中存在误删真人的案例，不推荐全场景默认启用。
使用方法、实测指标与限制见[`docs/nested_person.md`](./docs/nested_person.md)。

## 交付物

根据课程评分标准，项目最终需要准备：

1. 可运行代码；
2. 实验设计文档；
3. 系统演示视频；
4. 约 10 分钟的课程设计讲解 PPT。

实验设计文档应覆盖系统功能描述、系统设计、核心算法设计、系统实现、实验与结论。最终提交格式和命名以课程正式通知为准。

## 开发规范

仓库级开发约定见 [`AGENTS.md`](./AGENTS.md)。

项目开发时应优先遵守：
- 保持模块职责清晰，避免无关模块之间的直接耦合；
- 未经明确同意，不从零重写已有第三方算法；
- 记录第三方库、模型和数据的来源及许可证；
- 不将计划中的功能写成已经实现；
- 不将论文或第三方项目的性能数据写成本项目实测结果。

## 许可证

项目许可证尚未确定。第三方依赖、模型和数据集各自遵循其原有许可证与使用条款。
