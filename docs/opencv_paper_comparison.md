# OpenCV 人脸基线实测与 Viola–Jones 论文参考

日期：2026-12-04，Asia/Shanghai。本轮只运行现有 OpenCV 适配器，没有训练模型、修改检测算法或开展自研。

## 结果与解释

本次完整运行 MIT+CMU A/B/C 的 130 张图片。当前交付配置取得 Precision 76.69%、Recall 73.39%，计 375 TP、114 FP、136 FN；FPPI 为 0.8769。

论文数值作为理论与文献参考；它们本身也是原作者在其条件下报告的实验结果，不是理论上限。以下表格是背景对照，不是相同协议下的算法排名。

| 项目 | Viola–Jones 2004 文献参考 | 本项目运行 OpenCV Haar |
|---|---|---|
| 实现与模型来源 | 原作者的检测器 | OpenCV 预训练 Default Haar XML；项目提供适配与输出分数过滤 |
| 数据集 | MIT+CMU，130 图、507 张人脸 | CMU 原包 A/B/C，130 图、511 条特征点标注 |
| 评价依据 | 原论文历史评价协议 | 未人工审核的特征点派生方框，IoU≥0.5，最大数量一对一匹配 |
| 检出率 | 总 FP=50 时 91.4%；总 FP=167 时 93.9% | 固定交付门限下 Recall=73.39%，总 FP=114 |
| Precision | 此处不从论文额外推导 | 76.69% |
| FPPI | FP=50 工作点对应 50/130≈0.3846（本表换算） | 114/130≈0.8769 |
| 速度 | 384×288，700 MHz Pentium III，约 15 FPS | 原始可变尺寸图片，现代 Windows CPU，OpenCV 单线程；detect 调用吞吐 17.66 图/秒 |

论文精度依据 [Table 3，第 151 页](https://faculty.cc.gatech.edu/~hic/CS7616/Papers/Viola-Jones-2004.pdf#page=15)，速度依据 [第 137 页](https://faculty.cc.gatech.edu/~hic/CS7616/Papers/Viola-Jones-2004.pdf#page=1)。采用单检测器行，未混入 voting 版本。

当前记录不能证明接近或达到论文精度：目标数量、标注范围、匹配协议、模型及工作点均未对齐。不能将两列相减解释为纯算法差距，也不能用速度数字宣布超过论文或满足系统实时要求。派生框不一致可能使合理检测框同时被计为 FP 和 FN，其影响尚未量化。

## 固定配置与计时

- 模型：`haarcascade_frontalface_default.xml`，SHA256 `0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0`。
- scaleFactor=1.1，minNeighbors=3，minSize=24×24；内部转灰度，不均衡直方图；保留 `opencv_level_weight >= 1.0`。评分不是概率。本轮不在测试集上搜索或选择参数。
- 使用原图尺寸，不缩放输入；原数据宽 60–1280、高 75–1074，保持原始数据清单。
- Windows 11 10.0.26200；Python 3.13.18；OpenCV 4.12.0；NumPy 2.2.6；CPU 标识 Intel64 Family 6 Model 204 Stepping 2, GenuineIntel；OpenCV 线程数为 1。此处遵循已有评价脚本的单线程条件，与交付 CLI 的 4 线程设置分开记录。
- 预热 1 次，每图重复检测 3 次，共 390 个计时样本。精度每图计一次，使用最后一次检测输出。
- 平均 detect 耗时 56.613 ms，P95 为 166.428 ms；吞吐 17.664 图/秒，按调用数/总调用耗时计算；模型外层加载 30.151 ms。
- detect 包含灰度、OpenCV 检测、坐标裁剪、结果适配和分数过滤；不含图片读取/哈希、匹配、预览写盘、预热及模型加载。未测视频端到端延迟，未声明独占 CPU 或控制频率。

## 复现与产物

从仓库根目录执行：

```powershell
.venv/Scripts/python.exe scripts/evaluate_face_baseline.py --detector opencv --allow-derived-boxes --output data/processed/face_baseline/20261204_opencv_01 --repeats 3 --warmup 1 --preview-count 12
```

脚本拒绝覆盖已有输出，独立重跑须选择新的 `--output`。本轮进程退出码为 0，130 张全部完成。

本地产物位于 `data/processed/face_baseline/20261204_opencv_01/`（被 Git 忽略）：

- `report.json`：汇总、逐图清单、环境、参数、模型及数据清单哈希。
- `predictions.jsonl`：全部 130 张预测、匹配和 390 次原始计时。
- `previews/`：前 12 张叠框图，派生 GT 明示 UNREVIEWED，不代表全量人工审核。
- `verification.json`：执行命令、相关源码哈希、预测文件哈希及重新计算的总计。

完成后从保存的全部预测重新计算一对一匹配，130 张逐图 TP/FP/FN 与汇总一致；验证 TP+FN=511、390 个有限正耗时和 12 张预览存在。未修改生产源码，未重新运行整个项目测试集。

原始数据及派生框说明见 [MIT+CMU 协议](mit_cmu_protocol.md)。本结果可作后续自研方法在同一项目协议下的固定对照；如更新标注或评价协议，需要在新协议下重新评价双方，不混用旧结果。
