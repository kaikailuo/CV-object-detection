# 时序展示实验（尚未正式集成）

2026-12-03，基于 feat/delivery-acceptance；原正式检测默认及核心依赖保持不变。

实验入口为 `scripts/temporal_experiment.py`，使用 Norfair 2.3.0 的类别独立 IoU 关联
及 Kalman 滤波。适配代码在 `scripts/temporal_stability.py`，不包含自行实现的跟踪器。
因 Norfair 声明 NumPy <2，而项目为 NumPy 2.2.6，隔离实验运行成功不代表正式依赖兼容。
不要把实验 runtime 写入生产依赖或升级/降级核心包。

完整证据位于被 Git 忽略的
`data/processed/temporal_validation/20261203_temporal_01/README.md`。
包含四段真实视频 A0–A3 同步对比、原预测、时序预测、在线循环计时、合成控制、150项测试日志、
版本与源码哈希、复现命令。A1 为有条件的展示候选，A2/A3 的预测残留及响应迟滞更明显；
持续误检与长期漏检未解决，真实精度、复杂运动和切换的验收仍不完整。

回放示例（从仓库根目录，输出目录必须不存在）：

```powershell
.venv/Scripts/python.exe scripts/temporal_experiment.py --runtime data/processed/temporal_validation/20261203_temporal_01/runtime --video data/processed/temporal_validation/20261203_temporal_01/inputs/room/input.mp4 --replay data/processed/temporal_validation/20261203_temporal_01/inputs/room/raw.jsonl --output data/processed/temporal_validation/reproduce_room
```

移除 `--replay` 并指定 `--profile A1` 为逐帧在线检测实验；不是正式 `system` 入口的新默认。
回放 FPS 不包含检测，在线 FPS 包含解码、检测、跟踪、渲染和编码，均不等于播放帧率或摄像头延迟。

`OpenCVRenderer(presentation=True)` 可显式选择类别配色、简短标签、自适应字号与性能EMA。
原有 debug 绘制及构造默认行为保留。此选项尚未加入正式 CLI。

可选跟踪测试需要隔离 runtime 和既有 plot_dependencies 在 PYTHONPATH 中；未安装 Norfair
时该测试模块跳过，常规生产依赖不受影响。普通渲染及原生产测试仍按原方式运行。

本轮保留改动供审查，不改变冻结配置、不合并 main；正式集成须先确认依赖兼容路线并人工验收视频。
