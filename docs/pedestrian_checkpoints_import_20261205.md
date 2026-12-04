# 行人检查点本地接入记录（2026-12-05）

## 来源与位置

按负责人提供的本地 `processed(1)/processed/pedestrian_models/` 目录，
将三个 NPZ 及两份原始训练/标定说明逐文件复制到
`data/processed/pedestrian_models/`。源目录保持不动；原始 Markdown 按原字节保留，
其中原提供者机器上的路径不作为系统配置读取。

本次没有重新训练、修改检测器算法、调整预设或改变正式默认值。
检查点、原始日志、导入清单及验证产物均由现有 Git 忽略规则保护，不随代码提交。
来源绝对路径、复制时间、文件大小、SHA-256 和 NPZ 字段信息记录在本地
`data/processed/pedestrian_models/IMPORT_MANIFEST.json`。

## 模型身份与使用范围

| 文件 | SHA-256 | 实际使用 |
|---|---|---|
| `train_box_calibration.npz` | `3bdd93aaf2c926d51024580c761675628d491d97b02154c11b3f523efc003b7d` | V1b、V3、V4、V5 的框标定 |
| `inria_hnm_linear_svm.npz` | `0ebf0250ad392479287a7029f90114bbffbb022cf20d9ab52611d183d45ab0c8` | V3、V4、V5 的一阶段 HOG-SVM |
| `inria_stage2_multifeature_svm.npz` | `4e38f24d845000c58c6ca34658fa808ecb56284aafd40fa95d090de6e8c66706` | V4 的二阶段复核 |

标定文件哈希与既有交付基线一致。单阶段向量为 3781 维，
二阶段 weights、feature_mean、feature_std 均为 6676 维，
检查了参数有限性、标准差为正、标定范围与文件字段。实际推荐融合系数约为 0.40。

原 `training_log.md` 与 `train_box_calibration.md` 作为提供者记录保留。
本次仅核验资源与运行兼容性，不据此重新确认训练数据隔离、全部历史指标或泛化表现。
模型分发许可未由本次导入确认，作者及训练版本继续依据原始证据记录。

## 实际验证

完整机器可读报告：
`data/processed/pedestrian_model_validation/20261205_import_e9ab4a21/REPORT.json`。
其中 `web_probe/` 保留独立测试任务的配置、结果 JSONL、截图和带框视频。
没有在用户的日常 Web 任务历史中创建测试任务。

已执行并观察到：

1. 源文件与目标文件逐项 SHA-256 一致，三个 NPZ 均可用 `allow_pickle=False` 读取。
2. 五个现有预设 baseline、v1b、hnm_single_stage、two_stage_best、realtime_fast
   均能加载并对标准窗口输出有限原始评分；V4 同时执行二阶段特征评分。
3. 通过与 Vue 相同的 HTTP 接口，每个预设运行两帧真实 OpenCV 联合 Pipeline，
   状态均为 complete，视频下载和对应帧回看均成功。输入为既有 MIT+CMU 图片生成的
   工程检查短视频，不作为行人精度或自然连续视频性能实验。
4. 当前 `127.0.0.1:8000/api/capabilities` 返回五个预设均 available=true。
5. 以下相关回归测试结果为 **49 passed、1 skipped**：

```powershell
.venv/Scripts/python.exe -m pytest tests/unit/test_pedestrian_detector.py tests/unit/test_pedestrian_model_validation.py tests/unit/test_web_app.py tests/integration/test_system.py -q
```

跳过为未准备的可选真实 VOC 样本；另有现有 Starlette/AnyIO 的弃用提示。
`git check-ignore` 确认模型受忽略规则保护，`git diff --check` 通过。

## 前端生效与 V2 边界

前端能力信息由服务实际加载检测器后返回。刷新页面或点击右上角重新连接，
即可重新获取可用列表，不需要重编译 Vue 或重启当前服务。

V2 仍属于离线预处理消融实验，不是当前运行入口中的独立预设。
本次资源接入不把 V0 加公共滤波等同为历史 V2，也不额外修改算法预设。
