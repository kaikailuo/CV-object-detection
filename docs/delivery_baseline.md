# 交付基线与端到端验收

2026-12-03 起交付分支为 feat/delivery-acceptance。本轮以传统检测方法完成已知缺陷修复和集成，配置及效果以实际验收包为准。

## 正式入口

```powershell
.venv/Scripts/python.exe -m cv_object_detection.system --video input.mp4 --mode both --output data/processed/delivery_demo
.venv/Scripts/python.exe -m cv_object_detection.system --video input.mp4 --mode both --face-cascade alt --pedestrian-preset v1b --opencv-threads 4 --video-fps 25 --output data/processed/delivery_alt
```

CLI 行人默认改为 v1b，face-cascade 默认 default，OpenCV 线程默认4。--video-fps只控制编码播放帧率，应按源显式设置。Python build_detection_system()仍保留既有baseline缺省值，Python调用方使用 pedestrian_preset="v1b" 选择交付配置。

--mode face / pedestrian / both分别选择人脸、行人、联合。--face-model支持显式XML路径，优先于face-cascade。--pedestrian-preset baseline保留V0，two_stage_best为V4离线精度档。V3/V5研究代码和参数保留。

## 冻结参数

|组件|实际配置|
|---|---|
|Haar Default|OpenCV wheel内XML，scale1.1、neighbors3、minSize24×24、灰度、无均衡，opencv_level_weight >= 1.0|
|Haar Alt|原XML与全部参数保持原行为，无分数过滤|
|V1b|OpenCV Default People SVM，gamma=False，stride8、padding8、scale1.05、候选门限-.8、group0|
|标定|左右.2094999998807907、上.07970000058412552、下.12520000338554382|
|V1b后处理|标定后Greedy NMS IoU .45，只执行一次，外层保持严格校验并按0展示过滤|
|公共预处理|关闭|
|执行|同步顺序调度，OpenCV4线程，验收子进程BLAS1|

V1b需要 data/processed/pedestrian_models/train_box_calibration.npz，可通过--models-dir指定。缺失明确报错。该文件来自组员原processed.zip，SHA256为3bdd93aaf2c926d51024580c761675628d491d97b02154c11b3f523efc003b7d。标定历史Train执行链证据仍不完整。

OpenCV Default SVM原生float32字节SHA256为cb2198952eaa5bc7e43d950b9f2aa1966528063c7295c7262133e7fa0d3d564c。Default XML为0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0，Alt XML为6281df13459cc218ff047d02b2ae3859b12ff14a93ffe8952f7b33fad7b9697b。完整实测身份以验收包model_hashes.json及FROZEN_CONFIG.json为准。

## Default 人脸分数门限正式决策

2026-12-03 依据7段视频、2040帧专项实验，正式将Default从无分数过滤调整为包含边界的1.0门限。Alt仍无门限，行人V1b的svm_decision展示门限0独立保留。该分数过滤在共用Haar适配器返回统一Detection之前执行，图片、视频、联合入口一致。模型按XML内容哈希识别，文件重命名不改变规则。详细决策和本次正式入口验收见[人脸阈值冻结](haar_threshold_freeze.md)。

历史验收包20261203_delivery_01记录门限调整前的系统，原始产物保留。本次冻结与验收放在data/processed/haar_default_gate/20261203_gate_01，实际配置为其中FROZEN_CONFIG.json。

## 修复

WBC共用函数在加权求和后恢复坐标处于簇成员范围的数值不变量，保留输入严格校验。V4窗口评分以原始提案给二阶段，第一阶段仍做专属预处理。FPPW对超预算的并列负分采用nextafter排除该同分组。历史Test选预处理的结果改标为开发复核，原数值保留。

## 验收与复核

产物目录为 data/processed/delivery_acceptance/20261203_delivery_01，ZIP独立放在其父目录。先读README.md和REPORT.md，再看performance.csv、results.json、accuracy.json、mode_equivalence.json、regression.json和logs/。inputs/保留实际系统输入，runs/保留输出和JSONL，source/和models/保存可复现快照，code_identity.json记录实际提交和源码哈希。

```powershell
.venv/Scripts/python.exe scripts/delivery_acceptance.py regression
.venv/Scripts/python.exe scripts/delivery_acceptance.py prepare
.venv/Scripts/python.exe scripts/delivery_acceptance.py run
.venv/Scripts/python.exe scripts/delivery_report.py
```

regression会重放9个真实历史输入，对照14b22c8的旧聚合函数和修复函数。已有运行缓存仅用于复核，不冒充新运行。独立重跑应修改脚本ROOT到新目录，拷贝所需独立样本和输入后执行；全套原命令另保存在成果包logs/。

依赖沿用pyproject.toml，未增加生产依赖。报告绘图复用既有隔离Matplotlib环境，其安装清单随包提供。134项测试以最终日志为准。图像级独立小样本和旧来源自然视频分别说明适用范围，验收完整性与算法精度分别列状态。

25FPS是实测验收目标。复杂街景的最终联合模式尚未稳定达到25FPS。摄像头和真实弱光连续精度缺验收条件。未冻结高分辨率、并发重构、ROI或跳帧方案。模型及数据许可的未确认部分保留在成果包中，公开分发前仍需核实。

回退时可在独立checkout选择既有14b22c8基线。对现有交付系统可显式选baseline预设恢复旧V0路径。大体积证据归档不进入Git。
