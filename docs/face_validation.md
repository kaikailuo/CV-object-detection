# 成员 A 人脸基线验证记录

日期：2026-12-01，Asia/Shanghai。分支 feat/htl，未提交的本地开发结果。
基础提交：126920b9cf286a453971501e765c6aed17df77e1。

## 环境与检查

Windows 11 10.0.26200；CPU 标识 Intel64 Family 6 Model 183 Stepping 1, GenuineIntel。
Anaconda CPython 3.13.5 创建项目 .venv；NumPy 2.2.6、OpenCV 4.12.0、
opencv-python 4.12.0.88、pytest 8.4.2、Ruff 0.14.6。
Python 依赖按 requirements-dev.lock 安装；没有升级固定版本。

实际执行：

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-dev.lock
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe -m pytest --basetemp=.tmp/pytest-delivery
.venv/Scripts/python.exe -m ruff check src scripts tests
.venv/Scripts/python.exe -m ruff format --check src scripts tests
git diff --check
```

- pytest：50 passed, 1 skipped；跳过的是未准备的可选 VOC 样本测试。
- Ruff、格式检查、Git 空白检查通过；pip check 未发现依赖冲突。
- 覆盖真实 Haar 模型加载/空输入图像、坏模型、参数、边界裁剪、评分语义、
  原图保留、真实短视频 Pipeline、特征点解析、派生框、可复现准备、
  一对一匹配、重复预测和空集合、IPOL 坐标模式、错误/超时传播及临时目录清理。

初次测试发现 OpenCV 文件路径接口不能正确读取中文目录内模型，已采用 FileStorage
内存模式修复并运行真实模型/视频测试。IPOL 源码在现代 GCC 下缺少 string.h、
以及输出绝对中文路径的工具链问题已通过构建参数/相对路径解决；详细日志在本地构建目录。

## 数据与来源核验

从 [CMU 官方入口](https://www.cs.cmu.edu/afs/cs/project/vision/vasc/idb/images/face/frontal_images/)
取得 images.tar 和 list.html。下载较慢，使用服务器支持的 HTTP Range 补齐已下载前段，
校验分段 Content-Range 和字节数，完成后规范为 data/raw/mit_cmu/images.tar。
解析完整 tar 成功，原 GIF 全部可由本机 OpenCV 解码。

| 项目 | 本次实测 |
|---|---|
| 原包大小 | 31682560 字节 |
| 原包 SHA256 | a56c3b845891dc792da0924da8ccd7b4436913adaf06eb569d94d3c879c147b1 |
| 标注页 SHA256 | ad80f06e849254921244b1a60e3fb7387178324ed46e561a5b7c2c0f45cdceb1 |
| 准备结果 | 130 张；A=42，B=23，C=65 |
| A/B/C 特征点记录 | 511 条，分布于 117 张图片 |
| 未列出目标的图片 | 13 张；保留为空标注，不称为人工确认纯负样本 |
| 输入尺寸范围 | 宽 60–1280，高 75–1074；保持各图原始尺寸 |
| manifest SHA256 | 9a9f55a1fc0d205f34cdbec3ab55cf3552eec3bd332fae00df1c5499e489508a |

当前标注数量与常见文献的 507 不一致，不删除四条标注强行对齐。
尚未完成历史版本与评价目标范围核对，不称为原论文同协议复现。
在 .tmp/mit_cmu_repro 重复准备，manifest 逐字节一致（其中包含全部原图/PNG 哈希）。
原图及标注的使用限制、派生框定义见 mit_cmu_protocol.md。

## IPOL 构建与单图验证

[Wang IPOL 官方源码](https://www.ipol.im/pub/art/2014/104/)的实际构建资料：

| 文件 | SHA256 |
|---|---|
| vj_20140328.tar.gz | b76f639cd0c40da703d3c492603d6145ea0d9b34eda12b4ba007f5504878d926 |
| Eigen 3.2.1 归档 | 77c97d3f45a4d2e2679df32c2160047cdb0a0506066c8ed226f63b7098f744cf |
| 原始 Detector.cpp 嵌入模型 | 109bd26c4d529d2a240982f455ff2b2608fed4c806ade13afbda4d07e379b83c |
| 本机构建 detect.exe | 51dd0dff6a39bdfc5c0aa91e906ca5667703b5fd8cf6d6b9fb37d8c409bb0852 |

构建命令采用 face_baseline.md 中的 build_ipol.py 入口，输出到 data/processed/ipol_face。
编译器 GCC/G++ 15.2.0；C++11、-O2、-DNDEBUG，未启用 OpenMP；
Eigen 3.2.1、Anaconda libpng 1.6.39 头文件及 DLL。编译有旧 Eigen 警告，保留在 build.log。
源码/模型没有从零重写，只有 postprocessing 后的坐标导出和必要构建兼容处理。

48×64 全黑图返回空列表；真实 A/aerosmith-double（392×272）上 OpenCV 和 IPOL
均输出 5 个框。已查看 OpenCV 评价预览，框与人脸位置对应；这不是全量人工标注审核。

## 探索性评价

**下表使用未人工审核的特征点派生方框，不是正式检测精度或论文复现结果。**
固定初始配置，IoU≥0.5，一对一最大匹配；没有用测试集选择阈值或模型。
OpenCV 默认配置见 face_baseline.md；IPOL 31 层、robustness=3、mode=1。

实际执行：

```powershell
.venv/Scripts/python.exe scripts/evaluate_face_baseline.py --detector opencv --allow-derived-boxes --output data/processed/haar_evaluation --repeats 3
.venv/Scripts/python.exe scripts/evaluate_face_baseline.py --detector opencv --allow-derived-boxes --limit 6 --output data/processed/haar_smoke
.venv/Scripts/python.exe scripts/evaluate_face_baseline.py --detector ipol --ipol-executable data/processed/ipol_face/detect.exe --allow-derived-boxes --limit 6 --output data/processed/ipol_smoke
```

相同前六张图片的联调对照（15 条 GT）：

| 实现 | TP | FP | FN | Precision | Recall | FPPI |
|---|---:|---:|---:|---:|---:|---:|
| OpenCV Haar | 11 | 3 | 4 | 0.7857 | 0.7333 | 0.5000 |
| IPOL robustness 模式 | 12 | 1 | 3 | 0.9231 | 0.8000 | 0.1667 |

六张图不具统计代表性，不能据此得出 IPOL 普遍优于 OpenCV 的结论。
完整 130 张的 OpenCV 探索性运行：TP=377，FP=127，FN=134，Precision=0.7480，
Recall=0.7378，FPPI=0.9769。**IPOL 未运行完整 130 张，不与上面全量结果直接比较。**

计时观测（warmup=1，OpenCV 线程数=1）：

| 运行 | 调用数 | 均值 ms | P95 ms | 调用吞吐 FPS |
|---|---:|---:|---:|---:|
| OpenCV 全量，重复 3 次 | 390 | 75.112 | 226.022 | 13.313 |
| OpenCV 前六张，各一次 | 6 | 58.023 | 117.858 | 17.235 |
| IPOL 前六张，各一次 | 6 | 12654.039 | 30316.258 | 0.079 |

以上是本次共享机器开发会话的观测，部分运行时间重叠，未经独占 CPU/频率控制，
不作为严格性能基准。输入分辨率不同；均值并不对应某个固定视频分辨率。
OpenCV 是 detect 调用（含内部灰度及结果适配）；IPOL 包含 PNG 编解码、进程启动、
每次模型加载、旋转扫描、全部四种后处理和图片写盘。两者模型和处理链也不同，
不能将差异解释为同模型的实现效率。没有测真实端到端延迟，不宣称实时要求已达标。

逐图预测、匹配、每次耗时、版本、模型哈希及预览均保存在上述各输出目录，
图片清单记录在 report.json，未纳入 Git。

## 剩余验证边界

- 派生框待独立人工审核，需另设调参数据和人工确认负样本；历史论文协议仍待对齐。
- IPOL 当前是离线验证适配，每帧启动进程，未优化为常驻检测服务。
- 未完成 IPOL 全量实验、同权重对比或模型转换；未重新训练任何模型。
- 摄像头硬件、交互窗口、长时间视频与其他 OS 未实机验证。

## 带框视频输出与已有图片合成补充验证

随后按负责人要求增加直接视频输出和图片合成：

- OpenCVRenderer 增加可选 video_path/video_fps，Renderer 公共协议不变；
  人脸 Demo 的视频/摄像头输入默认只保存 detections.mp4，可选 frames/both。
- 新增 OpenCVVideoWriter（MP4/mp4v、AVI/MJPG）及 frames_to_video 工具；
  复用现有 OpenCV，无新增依赖。固定播放帧率，不录制音轨或重建采集时间线。
- 新增 14 项测试：实际编解码/顺序/奇数尺寸补边、带框渲染且保留原帧、异常关闭、
  图片帧号检查、三种 CLI 输出格式、非法 FPS/尺寸和编码器打开失败清理。

实际执行：

```powershell
.venv/Scripts/python.exe -m pytest tests/integration/test_video_output.py tests/unit/test_video_writer.py --basetemp=.tmp/pytest-video-output
.venv/Scripts/python.exe -m pytest --basetemp=.tmp/pytest-video-delivery
.venv/Scripts/python.exe -m ruff check src scripts tests
.venv/Scripts/python.exe -m ruff format --check src scripts tests
git diff --check
```

新增测试 14 passed；全量 64 passed, 1 skipped，跳过仍是未准备的 VOC 可选样本。
Ruff、格式和差异空白检查通过。

实际将本机 camera_20261201_234311 目录的 300 张已标框 JPEG 合成 detections.mp4，
原照片保留。完整解码读回 300 帧，640×480、30 FPS、播放时长 10 秒。
该帧率由合成命令选择，不声称恢复了原始采集时长。
随后将此视频输入人脸 Demo，限制 6 帧输出到 face_video_output_check，
读回 6 帧 MP4，目录中 JPEG 数为零，模型及输出参数 JSON 存在。
未为本次修改再次打开实体摄像头，交互窗口和长时间录像仍需目标设备验收。
