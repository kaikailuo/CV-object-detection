# 成员 A：人脸检测基线

2026-12-01：按负责人授权接入 OpenCV Haar 工程基线、IPOL 独立实现及 MIT+CMU 数据工具。
两者共用现有 Detector 协议，不改动 core、Manager 或 Runner 公共接口。
没有自行实现 Haar/AdaBoost、训练模型或建立 Web 服务。

## 模块与来源

- `detection/third_party/opencv_haar.py`：本项目适配；底层检测和已训练 XML 由 OpenCV 提供。
  使用固定的 opencv-python 4.12.0.88，自带 `haarcascade_frontalface_default.xml`。
  默认 scaleFactor=1.1、minNeighbors=3、minSize=(24,24)，灰度处理在适配器内，
  不缩放，不默认均衡化，不启用公共预处理，不增加公共 NMS。
  `detectMultiScale3` 的 levelWeights 标为 `opencv_level_weight`，不是概率。
  OpenCV 可能输出越界框，适配器裁剪到原图；不相交框丢弃。
  模型经 Python 读取再用 FileStorage 内存模式加载，支持 Windows 中文路径。
- `detection/third_party/ipol_face.py`：调用本地构建的 IPOL 可执行程序；没有移植或重写检测算法。
  Wang 的源码包含训练好的 `Detector.cpp`，模型数据编译进程序。
  默认 31 层、robustness=3、mode=1（robustness 后处理）。原程序保留旋转搜索和四种后处理。
  原程序没有机器可读输出，`build_ipol.py` 只在原后处理后插入坐标导出，不改变算法。
  `pos_j` 是 x，`pos_i` 是 y，side 为边长；输出 `score=None, score_type="none"`。
  每帧用独立临时目录，避免固定 PNG 名称冲突；超时、非零退出直接传播并清理。
- `datasets/mit_cmu.py`：原始特征点解析、PNG 无损解码转换、派生框和哈希清单。
- `datasets/face_evaluation.py`：固定工作点的一对一 IoU 最大匹配，不比较跨算法 score。

方法依据是 Viola–Jones；IPOL 是 Yi-Qing Wang 的后续独立实现，不是原作者官方代码。
OpenCV 与 IPOL 的权重、特征、旋转搜索和后处理不同，目前只做检测器整体对照。

来源：

- [OpenCV 4.12 CascadeClassifier 接口](https://docs.opencv.org/4.12.0/d1/de5/classcv_1_1CascadeClassifier.html)
- [OpenCV 4.12 模型文件及其原始许可声明](https://github.com/opencv/opencv/blob/4.12.0/data/haarcascades/haarcascade_frontalface_default.xml)
- [IPOL 2014/104：论文及源码](https://www.ipol.im/pub/art/2014/104/)
- [CMU 原始数据与标注说明](https://www.cs.cmu.edu/afs/cs/project/vision/vasc/idb/images/face/frontal_images/)

## 环境与数据准备

在仓库根目录执行。Python 3.11–3.13；Windows 命令如下，其他平台调整虚拟环境路径。

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-dev.lock
.venv/Scripts/python.exe scripts/prepare_mit_cmu.py --download
```

如果 `python` 是 Windows 商店占位入口，使用实际 Python 可执行文件执行第一条命令。
现有机器使用 Anaconda Python 3.13.5 创建环境，未修改系统 Python 或 PATH。
数据准备拒绝覆盖输出；部分失败后保留原文件，检查后使用新的 `--output` 路径。
下载使用 `.part` 文件，完整读取后才更名；默认只下载缺失原包。
已具备原包时去掉 `--download`；原始文件位于 `data/raw/mit_cmu/`。

标注及评价限制见 [MIT+CMU 协议](mit_cmu_protocol.md)。原始数据、PNG、模型、二进制与
逐图实验输出都放在已忽略的 data/raw 或 data/processed，不提交到 Git。

## OpenCV 演示

```powershell
.venv/Scripts/python.exe scripts/run_face_demo.py --image data/processed/mit_cmu/images/A/aerosmith-double.png --output data/processed/face_image
.venv/Scripts/python.exe scripts/run_face_demo.py --video path/to/video.mp4 --max-frames 60 --output data/processed/face_video
.venv/Scripts/python.exe scripts/run_face_demo.py --camera 0 --display --max-frames 300 --output data/processed/face_camera
```

输出目录必须不存在；`--equalize-hist` 可启用适配器内均衡化，不声称一定改善效果。
摄像头和视频输入默认保存带框的 `detections.mp4`，不再默认逐帧保存 JPEG；
`--output-format frames` 保存图片，`--output-format both` 同时保存视频和图片。
单图片输入仍保存 `frame_000000.jpg`。视频与图片均在 `--output` 目录，保留 model.json。
`--video-fps 30` 指定固定播放帧率（默认 30），不等于实测处理速度；300 帧对应 10 秒。
输出每个处理帧一次，没有按源时间戳补帧、丢帧或恢复真实录制时长，也没有音轨。
视频入口复用 PipelineRunner，支持正常结束、停止和异常释放。图片入口的 processing FPS
只反映单次 detect 调用，正式性能分析使用评价工具或视频 Pipeline 计时。
实体摄像头、交互窗口和长时间运行需要在目标设备另行实测。

已有逐帧图片可以直接合成，无需重新检测：

```powershell
# 在项目根目录运行
$frameFolder = Read-Host "输入之前保存照片的文件夹路径，不要加引号"
.\.venv\Scripts\python.exe .\scripts\frames_to_video.py --frames $frameFolder --output "$frameFolder/detections.mp4" --fps 30
```

输出文件必须不存在。只读取 `frame_数字.jpg/png`，按帧号数值排序，
忽略 model.json 等文件；遇到缺帧、重复帧号或尺寸变化时报错，异常时关闭编码器。
后续失败可能保留已写入的部分视频，修正后用新文件名重新输出。
可改 `.avi` 使用 MJPG。编码器不可用会明确报错，不静默切换编码格式。
已有照片缺少完整采集时间信息，`--fps` 只能选择播放节奏；例如 300 帧在 27.06 FPS 下
约 11.09 秒，但不能由此证明精确恢复了原始录制时间。

视频编码依据 [OpenCV VideoWriter 文档](https://docs.opencv.org/4.12.0/dd/d9e/classcv_1_1VideoWriter.html)。

## IPOL 获取与构建

可选原生依赖为 GCC/G++、Eigen 3.2.1 和 libpng（及其动态库依赖），不是 Python 新依赖。
不要运行上游训练脚本。源码和 Eigen 保留在被忽略的数据目录。

```powershell
New-Item -ItemType Directory -Force data/raw/ipol
Invoke-WebRequest https://www.ipol.im/pub/art/2014/104/vj_20140328.tar.gz -OutFile data/raw/ipol/vj_20140328.tar.gz
Invoke-WebRequest https://gitlab.com/libeigen/eigen/-/archive/3.2.1/eigen-3.2.1.tar.gz -OutFile data/raw/ipol/eigen-3.2.1.tar.gz
```

本机已有 MSYS2 UCRT64 GCC/G++ 15.2.0，以及 Anaconda 的 libpng 1.6.39 头文件和 DLL。
通过下列命令构建，不依赖个人机器绝对路径；其他环境显式提供相应 include/library 路径。

```powershell
$pythonBase = .venv/Scripts/python.exe -c "import sys; print(sys.base_prefix)"
$pngRuntime = Join-Path $pythonBase 'Library/bin'
.venv/Scripts/python.exe scripts/build_ipol.py --source-archive data/raw/ipol/vj_20140328.tar.gz --eigen-archive data/raw/ipol/eigen-3.2.1.tar.gz --png-include (Join-Path $pythonBase 'Library/include') --png-library (Join-Path $pngRuntime 'libpng16.dll') --runtime-dir $pngRuntime --output data/processed/ipol_face
```

build.log 保留编译警告；build.json 记录源码、Eigen、模型、库及二进制哈希与编译命令。
使用相对编译路径避开 GCC 工具链的中文输出文件名问题，`-include string.h` 修正上游
io_png.c 在现代 GCC 下缺少声明的问题。未启用 OpenMP，未修改级联、搜索或分组算法。
适配器默认从 build.json 读取动态库目录；也可显式传入 runtime_dir。
只在当前 Windows 环境构建验证，其他编译器/OS 仍待验证。

源码是 GPL-3.0-or-later；io_png 及各依赖保留其自身许可声明。
Eigen 的许可文件随构建保留。没有将完整第三方源码纳入版本控制，也未分发二进制。

## 统一评价入口

当前特征点派生框尚未人工审核，必须显式选择探索性评价：

```powershell
.venv/Scripts/python.exe scripts/evaluate_face_baseline.py --detector opencv --allow-derived-boxes --output data/processed/haar_evaluation
.venv/Scripts/python.exe scripts/evaluate_face_baseline.py --detector ipol --ipol-executable data/processed/ipol_face/detect.exe --allow-derived-boxes --output data/processed/ipol_evaluation
```

可用 `--limit 6` 先做小规模验证，`--repeats 3` 重复计时。缺省 warmup=1，OpenCV 线程数=1。
不在测试集上扫描参数挑最好结果。固定配置，解码后的原尺寸 BGR 输入一致。
每个输出目录保留 report.json、predictions.jsonl 和前六张预览；匹配和指标依据最后一次预测，
每次重复的耗时均保留。未提供训练或模型格式互转功能。

OpenCV detect 计时含内部灰度、检测、适配；IPOL detect 计时含 PNG 编码、启动进程、
每次加载嵌入模型、旋转搜索、四种后处理及图片写盘。后者不是纯检测内核耗时，
二者只能解释为当前适配调用的整体开销，不能据此判断实现效率或宣称实时达标。
报告均值、P95、总调用数/累计耗时；不计数据解码、哈希、画图、匹配与 warmup。
没有测传感器到显示设备的真实端到端延迟。

验证记录见 [face_validation.md](face_validation.md)。

## 2026-12-03 Default门限冻结

Default XML的生产输出在适配器内部按opencv_level_weight >= 1.0过滤，等于1.0保留。Alt和其他XML保持原有行为。评分由OpenCV计算，项目提供分数过滤及工程集成。模型内容SHA256、正式入口验收和实验依据见[人脸阈值冻结](haar_threshold_freeze.md)。诊断适配器显式关闭模型自动门限，再应用独立实验门限，以复现历史原始输出。正式CLI不提供关闭该Default门限的参数。
