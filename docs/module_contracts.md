# 模块契约（初步多类别集成）

以 `core/models.py` 的类型和测试为可执行契约；本文件补充语义。
不改变 `PROJECT_SPEC_V1.md` 的传统视觉方向。已接入 OpenCV Haar、HOG-SVM 行人及离线 IPOL 人脸适配器；
Web 展示已通过根目录 `App/` 与 Python `web/` 适配层接入，复用下述结果协议；
浏览器序列化、任务与预览口径见 [Vue 应用架构](vue_app.md)。跨检测器融合尚未实现。
人脸实验边界见 `face_baseline.md` 及后续阶段记录。

## 图像与坐标

- `Image = NDArray[np.uint8]`，形状 `(height, width, 3)`，BGR 通道、非空。
  FramePacket 持有原始帧，各消费者不得原地修改。dataclass 的 frozen 不会冻结 NumPy
  内存；Pipeline 将公共预处理与检测器输入复制，Renderer 绘制到副本。
- `BoundingBox(x1, y1, x2, y2)`：左上角原点，原图像素单位，零基半开区间
  `[x1,x2) × [y1,y2)`；允许小数，要求有限、非负起点和正面积。
  `x2 == width`、`y2 == height` 合法，后处理验证不越过原图。
- `from_xywh` 仅改变表达；`rescaled(scale_x, scale_y)` 使用显式轴向倍率还原坐标。
  裁剪、填充、旋转等额外变换将由实际检测器适配器按其具体语义实现和测试。
- VOC 一基、包含右下边界：`(xmin-1, ymin-1, xmax, ymax)`。
  全图 `(1,1,W,H)` 变为 `(0,0,W,H)`，单像素 `(3,2,3,2)` 变为 `(2,1,3,2)`。
  官方 XML 的部件框可能有小数，保留精度，不先转整数。
  OpenCV 绘制端点为 `(floor(x1), floor(y1))` 到 `(ceil(x2)-1, ceil(y2)-1)`。

## 数据结构

| 结构 | 字段及语义 |
|---|---|
| FramePacket | `frame_index` 从 0 开始、`timestamp` 秒、`image` 原图、`source_id` 来源 |
| Detection | `class_name`、`bbox`、`score: float或None`、非空 `score_type`、`detector_id` |
| FrameResult | `frame: FramePacket`、`detections: list[Detection]`、`timings: dict[str,float]` 秒 |
| GroundTruth | `image_id`、`filename`、`width`、`height`、`objects` 元组 |
| GroundTruthObject | 类别、框、difficult/truncated/occluded、pose、可选 parts 元组 |
| RunSummary | 处理帧数、主循环秒数、派生 `throughput_fps` |

`score=None` 表示没有分数；`score_type` 仍需明确（如 `none`）。
`svm_decision`、邻居数量和概率不得直接混排。Dummy 用 `synthetic` 且无分数。
Ground Truth 不伪装成 Detection，无 detector_id 和预测分数。XML 原件完整保留，
内部结构不声称涵盖 source/owner/segmented 等全部 XML 元数据。

## 输入、输出及依赖

| 模块/入口 | 输入 | 输出 | 直接依赖和职责 |
|---|---|---|---|
| VideoSource | 构造时的 Path/str 文件或 int 摄像头 | `read() -> (Image, timestamp)或None` | `open/read/close`；OpenCV 负责解码 |
| FrameCapture | 已打开的 VideoSource | `read() -> FramePacket或None` | 仅包装源输出并分配连续编号；每轮 run 新建 |
| Preprocessor | BGR uint8 图像副本 | 同尺寸 BGR uint8 | `process(image)`；公共步骤按序执行，可为空 |
| Detector | 构造配置、`load()`、BGR uint8 输入 | `detect(image) -> list[Detection]` | 专属预处理在适配器内；返回前恢复原图坐标；`release()` |
| DetectionManager | 注册的 Detector、原始/公共处理后图像 | Detection 列表、每检测器耗时 | 按注册顺序调度；不依赖 source/renderer |
| Postprocessor | Detection 序列、FramePacket | Detection 列表 | `process`；默认 ValidateResults 仅验框，不抑制重叠 |
| PipelineRunner | VideoSource、manager、可选处理器与 Renderer | RunSummary；可选 `on_result(FrameResult)` 回调 | 生命周期和顺序组织，不含具体检测逻辑 |
| Renderer | FrameResult | `render -> bool`（False 请求停止） | 只画框/保存/展示；`close()` 释放窗口 |
| VOC adapter | XML bytes/str 或 Path | GroundTruth | 标准库 XML 解析，不依赖视频或检测器 |
| Sample preparation | 本地 tar、count、seed、输出路径 | 原始 JPEG/XML、manifest | 哈希、索引配额抽样，不训练、不下载 |

接口采用轻量 `typing.Protocol`，可用实现同名方法的测试替身，不要求继承复杂基类。
构造函数接收配置，`load()` 不负责读取全局配置文件；CLI 是当前参数入口。

OpenCVRenderer 增加兼容的关键字构造参数 `video_path=None, video_fps=30.0`；
原有 output_dir/display 调用不变，Renderer 协议和 FrameResult 不变。
视频写入发生在渲染阶段，使用画框后的副本；close 释放编码器与窗口。
编码使用现有 OpenCV，MP4 为 mp4v、AVI 为 MJPG，不引入新依赖。
固定播放 FPS 独立于源 timestamp、processing FPS 和主循环吞吐；不重采样、不录音。
每个处理帧编码一次；右侧/底部不足偶数尺寸时补黑边，避免编码器裁掉原始像素。

## 两级预处理与扩展

公共预处理默认空。当前可选 GaussianBlur 保留 BGR 和尺寸，未证明会提高检测效果。
注册检测器时 `use_public_preprocessing=False` 可以直接获得原始图像副本。
检测器专属灰度、特征、缩放和模型处理在相应检测器内部完成，其中缩放后的框
必须由适配器显式还原。公共预处理改变几何或通道会被拒绝；未来扩展需先增补变换契约。

`DetectionManager.register(detector, enabled=True, use_public_preprocessing=True)`
拒绝重复/空 ID，并只允许 load 前注册。load 会初始化全部注册项（包括禁用项），
便于 `set_enabled(id, bool)` 在帧间启停；当前启停仅控制调度，不卸载模型。
detect 返回结果来源必须与注册 ID 一致。允许一个检测器输出多类、多个检测器输出同类。

第三方检测器置于 `detection/third_party/`，自研位置是 `detection/custom/`，
二者实现同一协议。预处理采用对应的独立实现区域。
默认后处理保留重叠框及其来源，不默认按不可比分数做 NMS。

统一入口使用 `DetectorPostprocessor(policies: Mapping[str, Postprocessor])`：
先验框，再按首次出现顺序分组，将每个检测器的结果交给对应策略；未配置的检测器原样保留。
策略不得改变 detector_id，输出再次验框。行人 score_threshold 不作用于 Haar。Default Haar在适配器内部独立按level weight >= 1.0过滤，Alt保留原行为。
`ClassAwareNMSPostprocessor` 在 `(class_name, detector_id, score_type)` 组内抑制；
其单个 score_threshold 仍作用于全部输入，因此必须通过路由限制到适用检测器。
统一入口没有跨类别或跨检测器融合。公共数据类、Manager 和 Runner 签名均未修改。

## 生命周期、异常和计时

Runner 每次运行拥有 source、manager、renderer；调用方不要在 run 外重复打开/加载。
它在打开、加载前注册清理，在 EOF、max_frames、Renderer 请求停止和异常时清理。
异常向调用方传播；所有 release/close 必须幂等且能清理部分初始化资源。
`on_result` 用于日志、测试或统计；长视频中不要无限保存整帧列表。

文件 timestamp 使用 OpenCV 的源位置毫秒（无有效位置时用帧号/FPS 回退），
摄像头 timestamp 为打开后的单调时钟秒数。文件读取失败按 EOF 处理，
OpenCV 无法可靠区分解码错误和正常 EOF；摄像头失败抛出 OSError。
source 的 close/open 重置时间和帧位置，FrameCapture 每轮从 0 编号。

| timings 键 | 口径 |
|---|---|
| capture | 源 read、解码和帧封装 |
| preprocessing | 公共复制与预处理链 |
| detector:ID | 各检测器输入复制和 detect；是 detection 的子项 |
| detection | 管理器完整调度与汇总 |
| postprocessing | 后处理 |
| processing | 采集后至后处理完成，包含上述处理阶段和衔接开销 |
| rendering | 画框、写文件、可选 waitKey |
| total | 本帧采集开始至渲染结束，不含 on_result 回调 |

所有计时使用 `perf_counter`，单位秒，不可把父阶段和其子阶段相加。
`FrameResult.processing_fps = 1/processing` 只反映单帧处理，渲染时只显示这个口径；
此时 rendering/total 尚未填完，回调中可读完整 timings。
`RunSummary.throughput_fps = frames/elapsed_seconds` 覆盖主循环的采集、处理、渲染、回调
和最终 EOF 读取，排除初始化/资源关闭。不测传感器采样或显示设备延迟，不能叫真实端到端延迟。
