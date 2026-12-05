# 传统计算机视觉多类别目标检测系统

北京邮电大学 2026 年计算机视觉课程设计第 5 题。正式系统采用 **OpenCV Haar Cascade 人脸检测和 HOG + Linear SVM 行人检测（V1b）**。独立保留本项目 Python Haar + Discrete AdaBoost 级联原型，具备训练、保存、加载、推理和评价能力。

## 功能与架构

```text
视频/摄像头 → 帧采集及编号 → 可选公共预处理 → 检测器顺序调度
         → 按检测器整理结果 → 绘制检测框/类别/性能信息 → 窗口、视频、JSONL
```

支持人脸、行人、联合三种模式；公共预处理默认关闭。检测框为原图像素、左上角原点、零基半开 xyxy。结果包含类别、检测器 ID、评分和评分类型，不将不同算法评分当作可比较的概率。当前界面是 OpenCV 窗口，没有 Web 服务。详见[模块契约](docs/module_contracts.md)。

## 算法与实现来源

| 组件 | 实际来源与归属 |
|---|---|
| 正式人脸 | OpenCV CascadeClassifier 与 wheel 自带 frontalface_default XML 预训练模型；本项目编写适配、分数过滤与调度，不是本项目训练的权重 |
| 正式行人 | OpenCV HOG 与内置 Default People SVM；组员/本项目编写适配、标定应用、NMS、工程集成 |
| 自研原型 | 本项目标准库代码实现 Haar、积分图/平方积分图、Discrete AdaBoost、级联、验证阈值、HNM、多进程特征搜索、多尺度推理、候选框分组和评价；候选 JSON 由本项目训练 |
| 视频系统 | 本项目编写数据协议、流程、结果路由及渲染组织；视频解码、绘制和编码由 OpenCV 完成 |

方法依据为 Viola and Jones, *Robust Real-Time Face Detection*, IJCV, 2004。自研是有简化的教学实现，不宣称与原论文或 OpenCV 等价。[OpenCV 级联文档](https://docs.opencv.org/4.12.0/db/d28/tutorial_cascade_classifier.html)说明其 API 和预训练模型。[Wang IPOL 2014](https://www.ipol.im/pub/art/2014/104/)仅为独立学术实现参考，保留可选离线适配器和构建工具，不是原论文作者官方代码。详见[第三方说明](docs/third_party.md)。

## 目录

```text
src/cv_object_detection/
  core/                    公共数据协议
  sources/                 输入与帧采集
  preprocessing/           可关闭的公共图像处理
  detection/               接口、管理、预设与分数过滤
    third_party/           OpenCV Haar、HOG-SVM、可选 IPOL 适配
    custom/haar/           完整自研算法与独立 CLI
    custom/python_haar.py  接入系统的自研适配器
  pipeline/                顺序处理及资源释放
  postprocessing/          验框、NMS 和按来源路由
  visualization/           绘制、窗口、视频编码
  datasets/ evaluation/    数据准备和评价
scripts/                   数据准备、演示、原型复现及交付自检
data/processed/            必要标定和自研候选（其余输出忽略）
docs/                      算法、数据协议、来源、验收和审查报告
tests/                     正式系统及算法流程回归测试
```

## 安装

支持 Python 3.11–3.13。生产依赖仅 NumPy 2.2.6、opencv-python 4.12.0.88，不需要深度学习、scikit-learn 或 Web 框架。以下 PowerShell 命令从项目根目录执行：

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install .
```

开发/测试环境可改用 `.venv/Scripts/python.exe -m pip install -r requirements-dev.lock`。macOS/Linux 将 `.venv/Scripts/python.exe` 换成 `.venv/bin/python`。依赖安装需要网络或对应平台的 wheels；交付不包含解释器和虚拟环境。需要窗口时安装桌面版 opencv-python；无显示环境不传 --display。

如果解释器缺少可用的 ensurepip，可由已有 pip 22.3+ 引导新环境（本次干净目录使用此方式）：

```powershell
python -m venv .venv --without-pip
python -m pip --python .venv/Scripts/python.exe install setuptools==80.9.0
python -m pip --python .venv/Scripts/python.exe install --no-build-isolation -r requirements-dev.lock
```

## 正式运行

自备有权使用的视频，将 input.mp4 替换成实际文件。所有命令从项目根目录执行，输出目录必须不存在，避免覆盖已有结果。默认资源已纳入分支，无需理解历史实验预设：

```powershell
.venv/Scripts/python.exe -m cv_object_detection.system --video input.mp4 --mode face --output data/processed/run_face
.venv/Scripts/python.exe -m cv_object_detection.system --video input.mp4 --mode pedestrian --output data/processed/run_pedestrian
.venv/Scripts/python.exe -m cv_object_detection.system --video input.mp4 --mode both --output data/processed/run_both
```

添加 --display 打开窗口，按 q 停止。默认到 EOF；可加 --max-frames 30。摄像头入口（需要硬件）：

```powershell
.venv/Scripts/python.exe -m cv_object_detection.system --camera 0 --mode both --display --max-frames 300 --output data/processed/run_camera
```

输出 detections.mp4、run.json、frames.jsonl；--output-format both 额外保存 JPEG。记录包含模型哈希、实际参数、环境、失败状态、逐帧原图坐标和各阶段耗时。--video-fps 25 仅决定编码播放速度，应按源视频设置，不限速处理、不重采样、不保存音频。

冻结配置：人脸 scale=1.1、minNeighbors=3、minSize=24×24、灰度、不均衡，Default XML 的 opencv_level_weight >= 1.0；行人 V1b 使用 stride/padding=8、scale=1.05、hitThreshold=-0.8、group=0、gamma=False，既有标定后只执行一次 Greedy NMS（IoU=0.45），展示 svm_decision >= 0。公共滤波、行人嵌套框去重默认关闭，OpenCV 线程数为 4。本次未修改这些数值。

Python 工厂 build_detection_system() 保留既有 baseline 缺省值，直接调用 API 时需显式 pedestrian_preset="v1b" 才与正式 CLI 一致。额外行人研究预设仍保留，但其额外权重不随交付提供，缺失会报错，不自动降级。

无需真实数据的安装自检：

```powershell
.venv/Scripts/python.exe scripts/check_submission.py --output data/processed/submission_check
```

自检生成明确标记的合成视频，运行三种正式模式及自研候选视频适配，解码检查输出，并在 -S 子进程中执行真实合成训练和随附候选推理。只证明工程流程，不代表人脸或行人精度。

## 自研 Haar 训练与推理

独立 PGM 核心只依赖 Python 标准库；视频适配器仍需要 NumPy/OpenCV。先设置源码路径，使 -S 下无需安装包：

```powershell
$env:PYTHONPATH = 'src'
.venv/Scripts/python.exe -S -m cv_object_detection.detection.custom.haar demo --output data/processed/haar_flow
.venv/Scripts/python.exe -S -m cv_object_detection.detection.custom.haar train --profile smoke --positives data/processed/haar_flow/positives --negatives data/processed/haar_flow/negatives --output data/processed/haar_train
.venv/Scripts/python.exe -S -m cv_object_detection.detection.custom.haar detect --model data/processed/python_haar/candidate/model.json --image data/processed/haar_flow/scene_0.pgm --output data/processed/haar_detect
.venv/Scripts/python.exe -S -m cv_object_detection.detection.custom.haar evaluate --model data/processed/haar_train/model.json --manifest data/processed/haar_flow/evaluation_manifest.json --output data/processed/haar_evaluate
```

真实训练须另外准备正脸裁剪 PGM、无人脸背景 PGM，并替换训练目录。明确传 --profile smoke 才使用轻量预算；CLI 原有默认 opencv-structure 是未完成全规模训练的历史参考，不是快速启动配置。demo 的合成图指标不能当作人脸精度。

随附候选视频推理（速度和误检能力有限）：

```powershell
.venv/Scripts/python.exe -m cv_object_detection.system --video input.mp4 --mode face --face-backend python --face-model data/processed/python_haar/candidate/model.json --face-scale-factor 1.25 --python-face-stride 4 --python-face-min-support 1 --max-frames 30 --output data/processed/haar_video
```

算法、预算差别、验证驱动复现入口和评价方法见[自研说明](docs/python_haar.md)。本次不重新训练真实候选、不搜索参数。

## 数据与模型资源

人脸 XML 和行人内置 SVM 来自固定 OpenCV wheel；V1b 必需的标定 NPZ、自研候选 JSON 和 PLAN 已纳入此分支。相对路径、大小、SHA256 见[资源清单](docs/resources.json)。模型缺失时明确报错；自研后端必须显式指定 JSON。

正式系统只需安装环境和自备视频，合成训练不需要下载数据；真实训练和历史评价须另外准备 CBCL、MIT+CMU、INRIA。原始大型数据集不随交付提供，目录、来源、准备方法及使用历史见[数据说明](data/README.md)。原始数据、历史 checkpoint、日志和模型保留在 main 本地工作区。

## 能力与限制

仅支持人脸与行人，没有跟踪和身份识别。遮挡、姿态、小目标、弱光及复杂背景会影响效果。自研原型误检严重、缺少全新独立测试数据，不承担正式默认检测任务。真实开发评价摘要见自研说明，不作为泛化验收。

本次验收覆盖无窗口视频链路；摄像头、窗口和持续弱光仍需人工硬件验收。复杂街景联合模式此前未稳定达到 25 FPS，本次不新增性能结论；处理 FPS、单帧处理时间和传感器到显示延迟不可混用。

项目自身许可证尚未确定。第三方库、模型和数据各有条款；组员标定文件的原始训练执行证据与公开再分发授权仍需补充。本分支供负责人审查，尚未批准公开发布或导出。实际验收见[验收记录](docs/acceptance.md)，交付状态见[审查报告](docs/submission_review.md)。
