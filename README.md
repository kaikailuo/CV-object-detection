# 实时目标检测系统

北京邮电大学 2026 年计算机视觉课程设计项目。

## 项目简介

本项目面向计算机视觉课程设计第 5 题，目标是使用 Python 构建一个能够处理视频帧、执行目标检测并实时展示检测结果的视觉应用系统。

项目关注的不只是调用某个检测模型，还包括完整的工程处理流程：视频输入、帧采集、图像预处理、目标检测、结果整理以及可视化展示。系统将尽量采用模块化设计，使不同图像处理方法和检测算法能够独立验证、替换与扩展。

> 已建立基础工程架构，接入 OpenCV Haar 人脸基线及可选 IPOL 独立实现适配器。
> DummyDetector 保留用于测试。行人检测、最终默认检测器和界面技术栈仍待确认；禁止深度学习及大模型检测路线。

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
| Ours | 本项目已完成的数据协议、调度、Pipeline、数据准备、渲染封装与测试；底层图像/视频能力由第三方库提供，DummyDetector 仅是测试替身，尚无自主检测算法或模型训练 |

截至当前项目调研，尚未找到可确认由 Viola–Jones 原论文作者发布的完整官方开源实现；
这不是对其是否存在的最终判断。IPOL 实现不得称为原论文作者的官方代码。
成员 A 已按负责人要求接入 OpenCV Haar 工程基线，并为 IPOL 配套源码增加可选子进程适配。
两者使用各自模型；尚未确定最终默认检测器，也未开展自主检测算法实现。

计划区分使用各自模型的检测器整体对比，以及条件允许时统一权重、预处理和参数的实现对比。
当前人脸数据工具使用未人工审核的特征点派生框，仅支持探索性评价。结果须区分论文报告、第三方项目结果和本项目实测，只有数据集、测试协议
和评价口径一致时才直接比较数值。具体规划见 [`PROJECT_SPEC_V1.md` 第 4.6、11.3 节](./docs/PROJECT_SPEC_V1.md)。
HOG + Linear SVM 行人检测方向保留；是否开展自主算法实现仍待负责人决定，未经明确授权不启动。

## 技术栈

| 类别 | 当前约定 |
|---|---|
| 主要开发语言 | Python |
| 图像处理与视频处理 | NumPy 2.2.6、opencv-python 4.12.0.88（基础视频/图像适配） |
| 检测算法与模型 | OpenCV Haar 人脸工程基线；可选 IPOL 模型；其他检测器待确定 |
| 后处理 | 根据实际检测器输出确定 |
| 可视化界面 | 独立于核心算法模块，具体方案待定 |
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
- [x] 完成最小视频处理流程集成，增加 OpenCV Haar 人脸基线与可选 IPOL 适配。
- [ ] 完成结果展示界面。
- [ ] 完成系统测试、性能评估和实验分析。
- [ ] 完成设计文档、演示视频与讲解 PPT。

## 安装与最小演示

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
