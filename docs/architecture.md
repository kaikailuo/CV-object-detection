# 多类别系统初步集成架构

在原工程骨架上接入 OpenCV Haar 人脸与 HOG-SVM 行人，沿用同步调度与公共协议。
`system.py` 只装配已有 Manager、Runner 和 Renderer，没有平行 Pipeline。
新增 Vue 应用位于根目录 `App/`，HTTP 服务适配位于 `src/cv_object_detection/web/`，
通过同一装配入口和 Runner 复用检测流程；目录与接口见 [Vue 应用架构](vue_app.md)。
IPOL 仍为离线对照。行人训练与实验代码保留，本次不训练或改动核心算法。

```mermaid
flowchart LR
    S[VideoSource / OpenCV decode] --> C[FrameCapture / FramePacket]
    C --> P[Optional public preprocessing]
    C --> M[DetectionManager]
    P --> M
    M --> D[Haar face + HOG-SVM person / sequential]
    D --> V[DetectorPostprocessor / per-detector policy]
    V --> F[FrameResult / timings]
    F --> R[Renderer / save or OpenCV window]
```

Runner 负责组织和资源管理；UI 将来只接收 FrameResult，不管理底层算法。
检测器可选择原始或公共处理后的图像，内部再做自己的专属处理。
结果返回原图坐标，保留检测器 ID 和评分语义。

## 源代码职责

- `core/models.py`：跨模块稳定协议，图像、框、检测、帧结果和 Ground Truth。
- `sources/`：源打开/解码/关闭适配和帧编号，支持本地文件与摄像头。
- `preprocessing/`：协议、可选 OpenCV 高斯封装，自研位置仅有说明。
- `detection/`：协议、注册与顺序调用、Haar、IPOL、HOG-SVM；`pedestrian_presets.py` 共享原行人演示配置及严格资源检查。Dummy 只保留用于测试与原演示。
- `postprocessing/`：原图边界校验、按检测器路由；NMS 按类别、检测器及分数语义分组。不比较跨检测器原始分数。
- `pipeline/`：主循环、计时、退出与异常清理；逐帧消费，不积累整段视频。
- `visualization/`：绘制、图片读写、带框视频编码与图片序列合成、可选简单窗口；不依赖具体检测器。
- `datasets/`：VOC、MIT+CMU、INRIA 数据适配；`evaluation/` 保留行人评价模块。
- `system.py`：真实三模式统一入口、模型来源记录、流式逐帧结果与计时统计。
- `demo.py` 和 `scripts/`：原 Dummy 演示、独立真实演示及离线训练/实验工具；独立脚本导入共享行人预设，运行包不反向导入脚本。

配置通过构造参数与 CLI 显式传递。当前没有需要共享的配置文件，因而未建立空
`configs/` 或引入配置框架。未来模型和实验目录在有真实内容时再添加。
完整方法签名、数据语义与性能口径见 `module_contracts.md`。

## 三人并行开发建议

不指定具体成员，可按以下三个任务包认领：

| 任务包 | 可独立修改区域 | 集成条件 |
|---|---|---|
| 视频与展示 | sources、visualization、对应测试 | 只依赖 FramePacket/FrameResult；实测摄像头及长视频释放 |
| 传统检测器调研与适配 | detection/third_party、各自测试和引用记录 | 先确认具体库/模型，再实现 Detector；独立文件避免冲突 |
| 数据与实验支撑 | datasets、postprocessing、实验文档和对应测试 | 先定义指标与评分分组，勿直接比较跨算法 score |

公共预处理可作为独立小任务。核心协议修改每次指定一名接口维护者，其他人通过
小型调用测试提出需求，待契约更新后再接入，避免三人同时编辑 models/runner/manager。

## 已知边界与后续决策

VOC 样本是联调数据；MIT+CMU 派生框尚未人工审核，探索性指标不能作为论文复现结果。
公共预处理暂不支持几何变化或灰度通道，检测器内部可以处理并还原坐标。
Haar 与行人基线仅验框；V3/V4/V5 保留内部加权聚合及外部加权聚合/阈值，
外部策略仅收到对应行人检测器的结果。不能在未复核实验前删去第二次聚合。
V4/V5 初步接线曾仅由测试权重验证；2026-12-05 已恢复真实检查点，并通过加载、
窗口评分和短视频联合链路检查，见 [检查点接入记录](pedestrian_checkpoints_import_20261205.md)。
本次短链路检查不构成真实场景性能或精度验收。
OpenCV 窗口完成 3 帧调用与关闭检查；摄像头 0 无法打开，硬件仍待验证。
长时间运行和其他 OS 尚未实机验证。详细证据见 `integration_report.md`。
上述初步集成阶段未固定 Web 框架。后续本地展示应用采用 Vue 和可选 FastAPI 服务，
其运行范围见 [Vue 应用架构](vue_app.md)；检测器默认配置和实验边界以最新专项记录为准。
当前未发现单独的课程正式任务书或评分文件，课程要求依据现有 README、规格和任务说明；
后续取得正式资料时应复核验收项。
