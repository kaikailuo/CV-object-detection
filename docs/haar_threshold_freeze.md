# Default Haar 1.0分数门限正式冻结

## 最终决策

2026-12-03 根据负责人决定，将OpenCV Haar Default从无分数过滤正式调整为opencv_level_weight >= 1.0。依据为既有7段视频、2040帧阈值专项实验。0.5、1.0、2.0的选择讨论结束，当前文档记录工程落地。

原始专项报告和原始预测位于data/processed/face_threshold_sweep/20261203_sweep_01，保持历史字节。本文件是该专项报告的最终决策补充。7段视频分别是single_face_640、single_face_later_640、interview_new2_640、building_negative_640、interview_new_640、lifts_negative_640、negative_640。

## 配置差异与实现归属

|项目|调整前|正式冻结后|
|---|---|---|
|Default输出|无分数过滤|opencv_level_weight >= 1.0，包含等号|
|Alt输出|无分数过滤|保持原行为|
|V1b输出|svm_decision >= 0|保持原行为|
|Haar其他参数|scale1.1、neighbors3、minSize24×24、灰度、不均衡|保持原参数|
|XML及SVM权重|原OpenCV资源|保持原权重|

OpenCV计算Haar级联最终阶段的level weight，项目原样记录分数，再执行输出过滤。这些分数不表示概率，也不与行人SVM决策值比较。XML内容SHA256用于识别已冻结Default模型，Default文件复制或更名仍遵守1.0，其他模型不会因文件名相同被误加门限。

共用Haar适配器在返回统一Detection之前过滤，图片run_face_demo、统一视频入口和联合模式均复用。现有诊断适配器中的score>=threshold逻辑抽取为detection/score_filter.py，由生产与诊断共同调用。诊断适配器显式使用apply_model_score_threshold=False，以复现历史原始评分；正式CLI沿用启用状态。

第三方OpenCV负责模型加载、灰度级联、多尺度搜索、分组和评分。本项目新增的是基于已验证评分规则的结果过滤，未训练模型。Default XML SHA256为0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0。

## 正式入口复核

新产物独立存放在data/processed/haar_default_gate/20261203_gate_01，运行脚本为scripts/verify_haar_default_gate.py。按原始输入文件SHA256、帧数和源FPS复用7段完整视频，4 OpenCV线程；Default face和both逐帧与专项原始预测经过>=1过滤后的结果核对，比较完整框坐标和原始分数。输出视频完整解码，核对输入/处理/JSONL/编码帧数。

另对single_face_640、interview_new2_640、lifts_negative_640执行Alt、V1b、Alt+V1b正式入口回归。Alt逐帧与门限集成前的A1原始输出比较；联合模式的行人结果逐帧与独立V1b比较。行人相关源码与原提交字节校验另保存。图片入口另以真实PNG运行并检查实际模型配置。

复现时从仓库根目录执行 python scripts/verify_haar_default_gate.py。脚本默认只在未存在执行记录时运行命令，已有结果会重新校验。独立重跑应先改ROOT为新的目录，保留既有SWEEP及PRIOR输入索引。每次CLI完整命令、退出状态、检测输出、逐帧JSONL和计时见logs/及runs/。当前冻结配置为本轮FROZEN_CONFIG.json，最终实测结论以本轮REPORT.md为准。

## 验收范围

自动化回归包含小于/等于/大于1.0、空输出、多候选、Default与Alt区别、复制/更名XML识别以及联合模式不影响行人0.2决策值。旧坐标裁剪测试保留有效性校验，Default负分预期改为被过滤。完整测试结果见本轮logs/pytest.log。

门限1.0与专项固定结果一致，不能由此声称复杂背景误检消除或小脸/侧脸召回问题解决。本轮未增加性能优化，先前复杂街景稳定25FPS、摄像头和真实弱光连续验收等限制继续在最终报告中列出。
