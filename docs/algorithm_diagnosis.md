# 独立算法诊断实验

本工具用于传统检测器的受控离线实验，未修改生产检测器、默认配置或系统架构。
它调用已有 OpenCV Haar/HOG 适配器和项目已有 NMS；不是自研检测算法，也不训练模型。

2026-12-02 本轮产物：`data/processed/algorithm_diagnosis/20261202_diagnosis_01/`。
详细结论、原始预测、冻结配置、数据清单、运行日志和复现命令均在该目录，数据被 Git 忽略。
主要入口为 REPORT.md、FACE_REPORT.md、PEDESTRIAN_REPORT.md、REPRODUCE.md。

## 工具职责

- `scripts/diagnosis_fetch.py`：获取特定 OpenCV 版本源码核查材料及 FDDB 原始归档镜像，记录来源和哈希。
- `scripts/diagnosis_data.py`：从本地 VOC 归档、FDDB 原始归档及上一轮视频选择样本，固定种子和划分。
- `scripts/diagnosis_eval.py`：实验适配、坐标还原、原始标注匹配及评价；生产代码未引入这些实验选项。
- `scripts/run_algorithm_diagnosis.py`：单变量筛选、少量组合、冻结候选、一次验证、三轮独立计时。
- `scripts/diagnosis_video.py`：将冻结配置通过现有 PipelineRunner 在五段真实连续视频中运行。
- `scripts/diagnosis_analysis.py`：只分析已保存预测，生成候选覆盖分析、案例和图表，不重新选择配置。
- `scripts/diagnosis_report.py`：根据实测结果生成报告，不用组员文档中的历史数字替代本机实测。

## 评价边界

人脸采用原始 FDDB 椭圆，在像素中心栅格化后与检测矩形计算区域 IoU，不使用经验派生框。
这是本轮固定的区域 AP@0.5 协议，未宣称等同于官方 FDDB evaluator 或论文数字。
行人使用原始 VOC person 框，保留截断目标，忽略 difficult；广义 person 包含坐姿和局部身体，
其任务范围大于 HOG 站立全身行人模型，必须结合尺寸、截断和案例解读。
未知标注视频帧只统计输出及人工/目视案例，不计入精度分母。

准备脚本生成 `review_negative_pending` 状态的负样本，须在预测前逐张目视核查后
记录为 `visual_reviewed_negative`；不得仅因无标注就自动当作负样本。
本轮由助手查看 20 张选定马陆视频帧的联系表完成该记录，并非外部人工标框。

阶段 A 每任务 144 张，其中 120 张有评价依据、24 张仅诊断。
阶段 B 人脸 240 张，行人 250 张；筛选和验证按官方 fold/split 隔离，禁止验证后调参。
冻结候选按 A 上最大 F1、速度约束及近最优 F1 下速度选择；相同配置可同时占据准确性与均衡档，
不为凑足三个不同方案而制造无证据配置。候选失败也必须保留并如实报告。

核心运行只需项目已有依赖。Matplotlib 3.10.7 及绘图依赖仅安装于本轮产物的
`plot_dependencies/`，完整版本清单见 `plot_requirements.lock`，不修改生产虚拟环境或依赖锁文件。
复现需要先准备原始数据；不要将产物脚本路径当作自动下载、训练或模型替换授权。
