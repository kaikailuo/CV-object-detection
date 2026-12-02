# MIT+CMU 人脸数据与探索性评价协议

版本：landmark_square_v1_unreviewed。2026-12-01 在运行评价前定义。

## 数据及使用范围

仅选择官方 images.tar 的 test(A)、test-low(B)、newtest(C)，不将 rotated 混入正面人脸指标。
依据同站点 list.html 中 A/B/C 的六点标注：左眼、右眼、鼻子、左嘴角、嘴中心、右嘴角。
原图左上角为原点；保持原始数值，不套用 VOC 的减一转换。

原始标注页和包完整保留，manifest 记录 SHA256、每图原 GIF 与无损转换 PNG 的哈希、
尺寸、子集、全部特征点及派生框。根据实际下载内容统计图片和目标数，不写死文献数字。
图片存在但没有列出目标的条目也保留，记为空标注；这不证明其中没有人脸，
其中未列出/非正面的人脸可能影响 FP 解释。未额外加入人工确认的纯负样本集。

[官方页面](https://www.cs.cmu.edu/afs/cs/project/vision/vasc/idb/images/face/frontal_images/)
建议仅用于测试，并致谢 Sung/Poggio 和 Rowley/Baluja/Kanade。
公开可访问不等于可随意再分发；保留原始说明，不将数据声明为本仓库许可。
不训练、不在这批数据上选择参数。另行准备调参数据后方可进行参数选择。

## 派生框定义与状态

官方提供特征点而不是 VOC 框。本项目初始转换为：

1. eye_mid = (left_eye + right_eye)/2。
2. side = 2 × max(双眼欧氏距离, eye_mid 到 mouth_center 的欧氏距离)。
3. center = (eye_mid + mouth_center)/2。
4. 以 center 为中心构造边长 side 的方框，并裁剪到图像边界。

内部坐标统一为原图零基半开 xyxy，保留小数。缺失、非有限、负值或退化特征点报错，
不默默删除难例。该经验转换没有被声称是官方协议或经过精度验证的框。
manifest 标为 unreviewed_project_heuristic；评价需要 `--allow-derived-boxes` 显式选择。
框可能与真实脸部范围或模型窗口定义不一致，指标仅用于工具联调和探索。
后续应盲于预测进行人工审核或独立标框，发布新协议/清单，不能回头改框使检测结果更好。

## 匹配与指标

- 默认 IoU≥0.5，一对一最大匹配；通过增广路径求最大 TP 数，同优先级按 IoU 从高到低访问。
- 同一 GT 只匹配一个预测；多余预测为 FP，未匹配 GT 为 FN。
- 不额外移除重复框，不按跨实现评分排序，不增加未知的困难目标忽略规则。
- Precision=TP/(TP+FP)，Recall=TP/(TP+FN)，FPPI=FP/实际评价图片数。
- 无预测时 Precision=null，无正例时 Recall=null，避免把无定义情况伪装成完美或零分。
- 暂不计算 AP/mAP；原论文及第三方报告数值只作文献背景。

即使使用相同 MIT+CMU 名称，也不能将本协议派生框 IoU 指标与 2004 原论文直接比较。
完整图片清单、目标范围、历史匹配口径、模型训练来源和性能条件尚未对齐。
预训练模型是否包含相同或重叠训练来源尚未核实，也限制泛化结论。
