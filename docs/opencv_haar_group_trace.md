# Haar 候选分组追踪与定位对照

日期：2026-12-04。固定模型、原尺寸输入、原始派生 GT 和 IoU≥0.5，追踪全部 130 图。未修改生产代码、模型、原始数据或默认配置。

## 精确追踪结果

从 OpenCV 原生接口获取分组前的未裁剪 xywh 候选、rejectLevels 和 levelWeights。按 OpenCV 4.12 的 SimilarRects 条件，仅建立观察用的组成员关系图；各组平均矩形和最终分组仍调用原生 `cv2.groupRectangles` 计算。

在 130/130 张图片上，观察得到的最终框坐标、数量及原始评分与原基线逐项一致。对支持数足够却被拒绝的组，也逐一验证了原生包含关系抑制条件。本工具不是新的人脸检测算法或替代实现，不进入生产 Pipeline。

实现依据：[OpenCV 4.12 groupRectangles 源码](https://github.com/opencv/opencv/blob/4.12.0/modules/objdetect/src/cascadedetect.cpp#L59)，[SimilarRects 定义](https://github.com/opencv/opencv/blob/4.12.0/modules/objdetect/include/opencv2/objdetect.hpp#L134)。

原基线 136 个漏检，按“首次不存在满足当前 GT 匹配的框”的阶段进行互斥分类：

| 当前规则下的失配位置 | 目标数 |
|---|---:|
| 原始候选可匹配，但所有组平均框均不能匹配 | 70 |
| 有匹配的组平均框，但组支持数不足，被删除 | 35 |
| 原始候选也没有满足 IoU≥0.5 的框 | 28 |
| 通过分组后被额外 score≥1 过滤 | 2 |
| 支持数足够的组被包含关系抑制 | 1 |
| 合计 | 136 |

阶段累计的一对一 TP 依次为：原始候选 483 → 所有组平均框 413 → 支持数过滤后 378 → 原生包含关系抑制后 377 → 额外分数过滤后 375。原始候选数量为 15647，包含大量重复及背景响应，483 只是候选覆盖，不能作为可部署检测器精度。

这不是对真实人脸漏检的独立金标准归因：分类仍依据未审核派生框。它能确定当前评价下的损失位置，不能单独证明平均框在视觉上错误，或将全部问题归因于 OpenCV 代码 bug。

## 最大一项是框范围，不是支持数量

70 个组平均几何失配目标中，69 个 GT 最大边长小于 48 px。对应候选组支持数中位数为 28.5，明显高于当前门限，因此仅调 minNeighbors 无法解决这一批问题。

组平均框相对 GT 的等面积边长比中位数为 1.4608，中心偏差 / GT 最大边长中位数为 0.0838。典型现象是中心已经接近、平均框却比 GT 大，导致 IoU 不足。

28 个原始候选不满足匹配的目标中，8 个没有任何重叠候选，15 个最大 IoU 在 (0,0.3)，5 个在 [0.3,0.5)。原图联系表可见绘画、模糊、暗部、侧转、截断、近景和抽象图案等情况，但未将这些视觉属性硬分配为经单因素验证的原因。它们不是统一的“小于 24 px”问题：只有 1 个 GT 最大边长小于 24 px。

## 合并容差的原生参数实验

CascadeClassifier 内部将分组容差 eps 固定为 0.2，现有 HaarConfig 不暴露它。本轮使用相同的保存候选，直接调用 OpenCV 原生公共分组接口，试验 eps=0.05、0.1、0.15、0.2、0.25、0.3，minNeighbors=2、3、4，以及七个分数门限，共 126 个开发工作点。

最佳 F1 为 75.58%（eps=0.3、minNeighbors=3、score≥2），只有小幅变化；不是此前常规 84 点参数实验的独立验证。简单缩小容差并未解决问题：eps=0.05 下组被拆得很散，所试工作点最高 F1 仅 32.33%。不能把“减少合并”当作必然正确的修复。

## 单因素对照：原生平均框 vs 组内最高分候选

在读取本轮对照指标前，固定实验：相同原始候选、相同 eps=0.2 的原生保留组、相同支持数和 score≥1 规则，只改变每组的代表框。对照组使用原生平均框；实验组选择该组评分最高的原始候选，分数相同取原候选索引最小者。不使用 GT 选择候选，不调框大小或坐标。

| 策略 | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| 原生平均框（基线） | 375 | 114 | 136 | 76.69% | 73.39% | 75.00% |
| 相同保留组，最高分候选代表框 | 387 | 102 | 124 | 79.14% | 75.73% | 77.40% |

两组均输出 489 个框。最高分代表框恢复 47 个原来失配的目标，也让 35 个原本匹配的目标失配，净增 12。分类评分并非定位质量评分，不能将“取最高分”视为所有目标上的可靠修复。

这是在已反复使用的开发数据和旧派生框上的方法诊断，未独立验证泛化，也未替换默认配置。它给出了具体的优化位置和实测候选方案：保留分类器及模型，研究检测器内部候选框如何形成最终输出。后续如需接入，应在独立开发/验证数据上核验新旧损益、误检和耗时，再按仓库流程实施；本轮不声称已完成该接入。

## 复现与验证

本地产物目录为 `data/processed/face_baseline/20261204_group_trace_01/`，按现有规则忽略。

```powershell
.venv/Scripts/python.exe data/processed/face_baseline/20261204_group_trace_01/trace_groups.py
.venv/Scripts/python.exe data/processed/face_baseline/20261204_group_trace_01/sweep_group_eps.py
.venv/Scripts/python.exe data/processed/face_baseline/20261204_group_trace_01/inspect_geometry.py
.venv/Scripts/python.exe data/processed/face_baseline/20261204_group_trace_01/representative_control.py
```

四个入口均执行完成，退出 0。首次追踪和参数实验拒绝覆盖既有同名产物，独立重跑须用新目录。

- images.jsonl 保存每图全部原始候选、评分、组成员、原生平均框、支持数、筛除原因；summary.json 保存逐目标漏检归因和原生输出复核结果。
- eps_results.json 保存 126 点指标，eps_*.jsonl 保存各容差/邻居配置的分组输出。
- geometry_analysis.json 与 unresolved_28.png 保存几何统计和候选阶段失配目标的原图联系表。
- representative_plan.json 在评分前固定单因素对照，representative_predictions.jsonl 保存两组全部预测及匹配；representative_result.json 保存汇总及恢复/丢失目标清单。
- verification.json 保存冻结数据与备份一致性、126 点重算、代表框对照重算等复核。

没有改变原标注或原预测来抬高指标，没有训练模型或新增生产依赖。候选分组图仅作诊断，未进入检测器实现。
