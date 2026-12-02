# 基础仓库架构

在基础工程骨架上，成员 A 已接入 OpenCV Haar 人脸基线和可选 IPOL 子进程适配器。
行人 HOG-SVM 仍待接入；没有模型训练、自研算法或 Web 服务。

```mermaid
flowchart LR
    S[VideoSource / OpenCV decode] --> C[FrameCapture / FramePacket]
    C --> P[Optional public preprocessing]
    C --> M[DetectionManager]
    P --> M
    M --> D[Registered detectors / sequential]
    D --> V[Postprocessor / validation]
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
- `detection/`：协议、注册与顺序调用、Dummy、OpenCV Haar 和 IPOL 第三方适配器。
- `postprocessing/`：原图边界校验、保序汇总与类别计数；未做 NMS 或分数融合。
- `pipeline/`：主循环、计时、退出与异常清理；逐帧消费，不积累整段视频。
- `visualization/`：绘制、图片读写、带框视频编码与图片序列合成、可选简单窗口；不依赖具体检测器。
- `datasets/`：VOC 适配与抽样、MIT+CMU 特征点解析和派生框准备、固定工作点评价。
- `demo.py` 和 `scripts/`：命令行装配及离线数据工具，算法模块无 CLI 依赖。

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
后处理暂不消除重复框，跨检测器比较与融合需结合真实分数语义另定。
摄像头硬件、OpenCV 窗口交互、长时间运行和其他 OS 尚未实机验证。
Web 框架、具体检测算法/模型、自研范围及并发优化均不在本阶段确定。
当前未发现单独的课程正式任务书或评分文件，课程要求依据现有 README、规格和任务说明；
后续取得正式资料时应复核验收项。
