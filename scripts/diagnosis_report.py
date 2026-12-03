"""Generate technical reports from observed, preserved diagnosis results."""

# Markdown table rows and source URLs intentionally remain whole lines.
# ruff: noqa: E501

import argparse
import json
import shutil
from pathlib import Path


def pct(value):
    return "N/A" if value is None else f"{100 * value:.2f}%"


def result_table(results):
    text = [
        "|配置|TP / FP / FN|Precision|Recall|F1|AP@0.5|FPPI|匹配 IoU|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        iou_text = "N/A" if r["matched_iou"] is None else f"{r['matched_iou']:.3f}"
        text.append(
            f"|{r['name']}|{r['tp']} / {r['fp']} / {r['fn']}|{pct(r['precision'])}|"
            f"{pct(r['recall'])}|{pct(r['f1'])}|{pct(r['ap50'])}|{r['fppi']:.3f}|"
            f"{iou_text}|"
        )
    return "\n".join(text)


def perf_table(performance, task):
    lines = ["|配置|三轮均值 ms|三轮 P50 ms|三轮 P95 ms|三轮 FPS|", "|---|---|---|---|---|"]
    names = sorted({r["name"] for r in performance if r["task"] == task})
    for name in names:
        rows = [r for r in performance if r["task"] == task and r["name"] == name]
        values = [
            ", ".join(f"{r[key]:.2f}" for r in rows)
            for key in ["mean_ms", "p50_ms", "p95_ms", "fps"]
        ]
        lines.append(f"|{name}|" + "|".join(values) + "|")
    return "\n".join(lines)


def write(path, text):
    path.write_text(text.strip() + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output
    results = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "results").glob("*.json"))
    ]
    performance = json.loads((root / "performance_repeats.json").read_text())
    video = json.loads((root / "video_results.json").read_text())
    frozen = json.loads((root / "recommended_configs.json").read_text(encoding="utf-8"))
    by_key = {(r["task"], r["stage"], r["name"]): r for r in results}
    thresholds = [
        by_key["face", "A", f"score_quantile_{i}"]["config"]["score_threshold"] for i in range(3)
    ]
    verification_path = root / "verification.json"
    verification = (
        json.loads(verification_path.read_text())
        if verification_path.exists()
        else {"status": "PENDING"}
    )
    review = {"selection_frozen_on": "A", "parameters_changed_after_B": False, "tasks": {}}
    for task, profiles in frozen["tasks"].items():
        review["tasks"][task] = {}
        for profile, item in profiles.items():
            result = by_key[task, "B", item["name"]]
            review["tasks"][task][profile] = {
                "name": item["name"],
                "validation_metrics": result,
                "acceptance": "REQUIRES_OWNER_REVIEW"
                if task == "face"
                else "FAIL_CURRENT_ACCEPTANCE",
                "reason": "Limited frontal-face candidate, small/profile/occlusion limits remain"
                if task == "face"
                else "Low recall and/or excessive false positives on broad VOC person task",
            }
    (root / "candidate_validation_review.json").write_text(
        json.dumps(review, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    tables = {
        task: result_table([r for r in results if r["task"] == task and r["stage"] == "B"])
        for task in ["face", "pedestrian"]
    }
    video_table = [
        "|场景|联合配置|三轮吞吐 FPS|三轮 processing P95 ms|首轮 face/person 输出数|",
        "|---|---|---|---|---|",
    ]
    for source in ["single_face", "shibuya", "negative", "interview", "walking"]:
        for mode in ["baseline", "balanced", "realtime"]:
            rows = sorted(
                [r for r in video if r["source"] == source and r["mode"] == mode],
                key=lambda r: r["repeat"],
            )
            if not rows:
                continue
            fps = ", ".join(f"{r['throughput_fps']:.2f}" for r in rows)
            p95 = ", ".join(f"{r['processing_p95_ms']:.2f}" for r in rows)
            counts = rows[0]["counts"]
            video_table.append(f"|{source}|{mode}|{fps}|{p95}|{counts['face']}/{counts['person']}|")
    video_summary = "\n".join(video_table)
    write(
        root / "REPORT.md",
        f"""
# 人脸与行人检测算法诊断报告

日期：2026-12-02，Asia/Shanghai。分支 `feat/algorithm-diagnosis`；仅传统 CV/机器学习。
本轮完成 {sum(r["stage"] == "A" for r in results)} 组筛选/组合、{sum(r["stage"] == "B" for r in results)} 组冻结候选验证，
{len(performance)} 次独立图像性能测量，以及 {len(video)} 次真实连续视频运行、共 {sum(r["frames"] for r in video)} 帧。
没有训练或替换组员模型，没有修改 src、生产默认配置、系统架构或生产依赖锁文件，没有 commit/push/merge。

## 主要结论

人脸：`frontalface_alt` 值得负责人进一步验收。独立图片验证 F1 从 78.18% 提高到 82.45%，
FP 从 73 降到 26，TP 344→343，改善主要来自减少误检，并非提高总体召回。
实时候选 min_size=64 明显更快，但丢失小脸，不能作为普遍优化。
视频反例仍存在：alt 在采访电脑文字产生17个脸框，而基线为0；马陆片段为0对31。
因此没有独立负场景充分覆盖前，不能将候选概括为稳定消除误检。

行人：当前 V0 路线及本轮候选仍未达到广义 person 检测验收条件。
最佳筛选 F1 对应组合在验证集 F1 为 8.31%，但纯负图 FPPI 0.12→0.91，不能据此宣称效果已合格。
gammaCorrection=False 与官方无参描述符 True 的差异确实存在；切换后验证 TP 6→10，仍远不足以解决问题。
候选生成、定位语义、目标尺度以及分类器域外表现均需要继续研究，而非继续无限扫描阈值。

## 数据与评价协议

- 阶段 A：每任务 144 张。人脸 100 张 FDDB fold01 原始椭圆标注 +20 张已目视审核的真实负帧；
  行人 100 张 VOC train（70 正、30 负）+20 张上述负帧。另各有 24 张无标注困难视频帧，只记输出和案例。
- 阶段 B：240 张 FDDB fold02/03、463 个原始椭圆；250 张 VOC val（175 正、75 负），389 个非 difficult person。
  A/B 无相同图片 ID/哈希；不使用测试集反复挑配置。FDDB 官方测试 benchmark 的这些子集在本轮被明确重新指定为
  development/holdout，**不声称是未用于开发的官方最终测试成绩**。人物身份/同场景近似图片未全面排查，预训练模型训练重叠未知。
- 人脸直接栅格化原始椭圆，与预测矩形计算区域 IoU≥0.5；没有把经验派生框当真值。
  这是本轮实验区域指标，非官方 FDDB evaluator，不能与 FDDB 论文 ROC 或 MIT+CMU 数字直接比较。
- 行人采用原始 VOC 框，1 基闭区间→0 基半开；按得分降序一对一最大 IoU 匹配，重复框记 FP；
  最大重叠对象为 difficult 时忽略该预测，difficult 不计召回分母；截断/坐姿/骑乘/局部身体保留。
  每图先匹配，再全局按分数排序，合并同分阈值，使用全点精度包络 AP。仅在各自模型/分数语义内排序。
- AP 只针对当前搜索和阈值所返回的检测集，受 hit_threshold、邻居分组等的召回截断；不是未经截断的全滑窗 AP。
  匹配 IoU 为 TP 的均值，不能代表全部目标的定位质量。无定义的 Precision/Recall 保留 null/N/A。
- 负图 FPPI 和出现 FP 的比例只对可靠空标注图/20 张预先审核负帧计算。未知视频帧不会被自动当作负样本。
  B 人脸没有独立纯负图，这是负样本泛化证据的明确缺口。

## 独立图片验证

人脸（区域 AP 协议）：

{tables["face"]}

行人（广义 VOC person，**不是 INRIA 全身站立行人协议**）：

{tables["pedestrian"]}

VOC val 中 239/389 个非 difficult 目标被原标注标为 truncated。HOG 的固定 64×128 窗口、训练窗口上下文
与该任务范围不完全匹配。低分数不能外推为“所有站立行人场景均无用”，但足以拒绝当前广义任务验收。

## 候选与验收边界

所有候选先按 A 固定规则选择并写入 recommended_configs.json，之后才运行 B；验证后未改候选参数。
准确性=最大 F1；实时性=满足至少 80% 基线 F1/Recall 的最快方案；均衡=达到最佳 F1 的 95% 后最快方案。
这是研究候选规则，不能代替产品最低 Precision/Recall/FPPI 约束；尤其 V0 过低时，80% 约束十分宽松。

- 人脸准确性/均衡：alt，scale=1.1，neighbors=3，min=24，仅灰度。
- 人脸实时性：default，min=64；要求场景能够接受小脸漏检。
- 行人准确性/均衡：gamma=True，upsample_min_height=480，group=0，Greedy NMS IoU=.45，其余 V0 搜索参数。
  **未通过验收，保留作候选召回研究**，不是生产推荐。
- 行人实时性：gamma=True、scale=1.1、group=2；验证 F1 低于 V0，**拒绝作为通用准确性优化**。
- 准确性和均衡档在两任务恰好相同，未人为制造不同配置。candidate_validation_review.json 记录各档验证和失败状态。

## 连续视频复核

五段各约 5 秒、640×480、源 25/29.97/30 FPS，内容为 640×360 加上下黑边。
普通单脸、复杂街景、马陆负例、采访遮挡、远处行人分别复用上一轮源；这些是诊断复核，不能称为独立泛化评价。
所有配置经原 PipelineRunner、DetectionManager、ValidateResults、OpenCVRenderer 顺序运行并编码，三轮旋转配置执行顺序。
balanced 与 accuracy 参数相同，因此同一结果共用，见 video_profile_aliases.json。完整结果在 video_results.json。

{video_summary}

processing 排除取帧、渲染/编码；吞吐包括取帧、顺序检测、绘图/编码、JSONL 回调；初始化/关闭在主循环外。
视频处理首帧未剔除，图像纯检测另行预热。视频播放 FPS 是源时间参数，不是检测速度。
未测传感器至显示端的端到端延迟。输出数减少不等于准确性提高，视频没有全帧框标注，不计算视频 Precision/Recall/AP。

## 环境、性能与可复现性

Windows 11，Intel Core Ultra X7 358H（上一轮硬件记录；当前 CPU 标识见 environment.json），16 逻辑 CPU；
Python 3.13.18、NumPy 2.2.6、opencv-python 4.12.0.88 / cv2 4.12.0，固定 OpenCV 4 线程、关闭 OpenCL。
不锁频/不固定亲和性；筛选时存在轻量文件准备及绘图依赖下载，A 耗时只作筛选参考。
最终纯检测三轮为同一组 30 张预解码 B 图片、一次预热、perf_counter 包括预处理/缩放/检测/过滤/NMS/坐标还原，
排除模型加载、解码、标注评价、绘图；每次样本和逐张耗时都保存。环境和当前实际分辨率可由清单重建。
图像 FPS 与完整视频吞吐不可混用；本轮 4 线程结果也不直接对比上一轮 16 线程的速度。
Matplotlib 3.10.7 及其依赖仅在产物目录用于绘图，完整版本见 plot_requirements.lock，未改变生产依赖。

工具、测试及产物检查状态：`{verification.get("status")}`，不代表算法验收通过。
命令和原始结果见 verification.json、logs/ 及 REPRODUCE.md。

## 阻塞、局限与下一步

V3/V4/V5 原始 NPZ 和训练框标定仍缺失，BLOCKED；pytest 同名文件是人工测试夹具，未用于任何模型实验。
IPOL 原生可执行文件及模型包当前没有可运行资源，本轮不投入额外编译环境；MIT+CMU 经验派生框未用作 GT。
未重新训练，不生成模拟权重、不自动降级、不伪造组员文档中 INRIA 实验数字。本轮未复测其“超越论文”主张。

优先投入：人脸 alt 在目标应用的独立负视频与多人/侧脸/弱光上验收；行人先取得组员原产物和训练环境，
检查 V3 HNM 的分类贡献、V4 候选召回/精排/融合贡献、V5 速度取舍及两级聚合必要性；
补独立 INRIA/目标场景的站立全身真值，区分任务定义和检测窗口定位。缺少标定不能用经验收缩冒充训练结果。
传统路线可研究多姿态级联/传统多特征分类器，但本轮没有接入、替换或批准为默认。

详见 [FACE_REPORT.md](FACE_REPORT.md)、[PEDESTRIAN_REPORT.md](PEDESTRIAN_REPORT.md)、
[REPRODUCE.md](REPRODUCE.md)、DATA_MANIFEST.json、experiment_results.csv、charts/、cases/、videos/。
""",
    )
    write(
        root / "FACE_REPORT.md",
        f"""
# 人脸检测专项诊断

## 实现与模型核查

当前 OpenCVHaarFaceDetector 加载 cv2.data 的 frontalface_default XML，哈希见 model_inventory.json；
FileStorage 内存读取用于兼容 Windows Unicode 路径，验证空模型及 featureType=0。该方式不改变级联算法。
输入 BGR→GRAY，默认不均衡；detectMultiScale3(scale=1.1, neighbors=3, minSize=24×24, outputRejectLevels=True)。
没有内部缩放，框只裁剪到原帧半开像素边界，不存在本适配器的隐式 xywh/xyxy 混用。
实验额外灰度变换通过三通道桥接回原适配器，计时包含这层开销；生产流程完全不变。

源码确认 minNeighbors 是候选矩形聚合支持条件，level weight 是级联评分，二者不等价且均非概率。
OpenCV 官方教程使用灰度均衡作为示例；当前没有均衡是配置差异，不能直接判为实现错误。
OpenCV 是第三方工程实现，不是 Viola–Jones 2004 原作者发布的完整官方代码；模型间比较是各自训练级联整体对比。

参考：[OpenCV 4.12.0 Cascade API](https://docs.opencv.org/4.12.0/d1/de5/classcv_1_1CascadeClassifier.html)、
[官方教程](https://docs.opencv.org/4.12.0/db/d28/tutorial_cascade_classifier.html)、
[4.12.0 分组源码](https://github.com/opencv/opencv/blob/4.12.0/modules/objdetect/src/cascadedetect.cpp)。
实际源码和 SHA256 在 resources/，不使用其他 OpenCV 版本的默认值推断当前行为。

## 筛选证据

共 29 组：灰度基线；全局均衡、CLAHE、Gamma 指数 .5/.75/1.5、Gaussian 3/5、Median3；
scale 1.03/1.05/1.1/1.15/1.2；neighbors 2/3/4/5/6/8；min 24/32/48/64；
default/alt/alt2/alt_tree；3 个得分阈值和 2 个有据组合。所有有效结果/预测保留，无选择性删除。

{result_table([by_key["face", "A", n] for n in ["baseline", "preprocess_0", "preprocess_1", "scale_factor_0", "min_neighbors_4", "model_0", "model_1", "model_2"]])}

外部 Gamma、滤波等其余结果见 experiment_results.csv；本轮没有一种增强超过灰度基线的整体 F1，
因此不建议全局默认开启。未独立标注真实弱光/侧脸/遮挡子集，不能声称增强对这些条件必然无效。
更密 scale=1.03 的召回由 69.86%→73.21%，但 FP 54→185、负图 FPPI .65→3.25，耗时约 16→50 ms。
neighbors=8 将 FP 降到 11，却使召回降到 61.72%，说明降低误检会付出召回代价。

按基线 FP 分数的 50/75/90 分位数选择阈值：{", ".join(f"{v:.4f}" for v in thresholds)}。
保留 TP/FP 全部分数于 face_score_distribution.json；阈值后的 F1 未超过灰度基线。
这些分布来自已分组输出，不能据此推断所有滑窗被拒绝样本的分数分布；也不能跨 default/alt 直接共用阈值。

## 冻结候选验证与速度

{tables["face"]}

{perf_table(performance, "face")}

alt 与 default 召回近乎相同，FP 降低约 64.4%，因此本轮主要收益来自模型更适合当前样本，
不能解释为“换模型解决了小目标/遮挡”。验证中小脸（2×原始椭圆长半轴<32）18 个，基线 1 个 TP、alt 0 个；
中等尺度 103 个，基线/alt 各 55 个；大尺度 342 个，各 288 个。min=64 中尺度只剩 27 个 TP。
原始 XML 检测窗口 default=24×24、alt=20×20，但实验 minSize 仍统一≥24；
“20 像素窗口”本身不保证能识别远距离模糊/遮挡人脸。

cases/B_face_model_0_miss_0.jpg 经目视可见带帽清晰近脸也漏检，说明不仅有尺度限制，
姿态、局部阴影及模型特征/训练分布同样值得研究；该单例不能量化原因贡献。
绿色为原始椭圆、蓝色为匹配框、红色为未匹配框；后者也可能是定位/区域协议差异，不全部断言为背景误检。
视频负例、建筑、椅子/文字等背景类型复核见 MANUAL_REVIEW.md；数量不能替代精度标注。

## 分层诊断

|诊断层面|问题状态|证据|建议|
|---|---|---|---|
|图像预处理|有实验支持：未发现全局增强收益|A 8 类增强 F1 均低于灰度|保留可关闭，仅对独立弱光子集另验|
|特征提取|固有限制推断；未发现调用错误|Haar 原始模型；小脸/带帽漏检|聚焦正面、足够像素人脸；不从零重写特征|
|分类器模型|有实验支持：模型选择影响 FP|alt B FP 26，default 73|alt 进入负责人验收，非自动替换|
|搜索策略|已确认密集搜索的成本与误检代价|scale1.03 约3倍耗时、185 FP|不默认采用最密尺度|
|阈值|已确认邻居/权重作用不同且有取舍|高 neighbors 降召回；权重分布重叠|按场景选工作点，分数不称概率|
|后处理|当前无须全局架构变更；外部 NMS 未验证|原有级联聚合已执行|不要跨 face/person 去重；新增 NMS 需独立证据|
|计算效率|已确认 minSize 限制可加速且损失中小目标|三轮 min64 约4.8ms、baseline约12.5ms|实时档限定最小目标要求|

本轮没有发现 Haar 坐标/模型加载实现错误。背景误检既受阈值，也受模型影响，单调提高阈值不能保持全部召回。
对于近距离正面人脸，alt 候选值得继续；对于远处小脸、严重遮挡、侧脸和密集场景，Haar 当前证据不足。
真实低光专项和独立纯负图验证仍待完成；IPOL 对照因资源不可运行而 BLOCKED，未耗费额外构建时间。
""",
    )
    write(
        root / "PEDESTRIAN_REPORT.md",
        f"""
# 行人检测专项诊断

## HOG 配置核查

当前 V0：winSize 64×128、block 16×16、blockStride 8×8、cell 8×8、nbins9、L2Hys .2、
signedGradient=False、64 pyramid levels，3780 维特征与 3781 元素 SVM（末项偏置）匹配。
搜索 stride8、padding8、scale1.05、hit0、group2、meanshift=False；无收缩、预处理、NMS、精排。
权重来自实际安装的 OpenCV Default People Detector，字节 SHA256 见 source_audit.json。

**已确认差异**：OpenCV 4.12.0 无参构造 gammaCorrection=True，带参构造默认 False，项目显式 False。
官方头文件的“二者等价”注释不能替代构造器初始化值；本机属性探测与源码一致。
项目的 V0 不能准确称作“与无参官方 HOG 完全相同”。这不是维度错误，且单凭该差异无法断言所有误检均由它造成。
原始 SVM 训练设置没有独立模型卡可核实；本轮以官方无参构造+内置权重为匹配参考，不伪造训练历史。

直接 OpenCV 和适配器在 12 张相同诊断输入、两种 gamma 下分别比较框/分数，24/24 检测集合完全一致。
每次直接调用/适配器耗时均保存，但单次调用顺序有冷暖偏差，不能用该小探测断言微秒级封装开销；
主要性能证据来自后面的三轮测试。未发现当前输入上的封装丢框或隐式分数变换。

内部 gamma 在浮点梯度计算前使用 sqrt LUT；外部 gamma 为 BGR uint8 LUT，包含255归一化/量化，
还改变后续插值输入，不能视为相同开关。外部 .5 与内部 True 叠加也不等于修正内部 False。

来源：[4.12.0 HOG 构造器](https://github.com/opencv/opencv/blob/4.12.0/modules/objdetect/include/opencv2/objdetect.hpp)、
[梯度及分组源码](https://github.com/opencv/opencv/blob/4.12.0/modules/objdetect/src/hog.cpp)。

## 控制变量实验

共 39 组，包括 V0、真实官方 gamma=True 参考、外部 gamma/LAB-CLAHE/Gaussian3、
hit -0.5/-0.25/0/.25/.5/1；scale1.03/1.05/1.1/1.15；stride4/8/16；group0/1/2/3/4；
padding0/8/16/32；工作宽480/640/960/1280；内部高度上采样480/最大宽480；
原分组后 Greedy/WBC 和 group0 后 Greedy/WBC IoU .3/.45/.6；外部 gamma+内部 False；2 组合。
除 V0/外部 gamma 对照外，单变量锚定 gamma=True 官方参考，其余参数固定，配置 JSON 可直接核查。
WBC 重用项目既有实现，没有在本轮重新实现 NMS/聚类算法。

{result_table([by_key["pedestrian", "A", n] for n in ["baseline", "official_gamma_true", "preprocess_mode_0", "preprocess_mode_1", "preprocess_mode_2", "final_threshold_0", "ungrouped_greedy_0.45", "combination_1"]])}

外部 gamma 和 LAB-CLAHE 在 A 上 TP 均为0，不能作为默认增强；Gaussian3 改善有限且增加 FP。
内部 gamma=True 在 A 未提高工作点召回，在 B 有收益，因此“在所有条件下稳定提升”的结论不成立。
hit 提高到1或 stride16/scale1.15 可能丢失所有 A TP；降低 hit 可增加候选，但引入背景 FP。
高密 stride4 代价约60ms，单独未解决准确性；宽1280 约152ms，F1仅3.81%，不值得默认放大。

group=0 返回超过 hitThreshold 的多尺度正滑窗，经 OpenCV 边界处理，**不是所有未经阈值的滑窗**。
group>0 已经执行 OpenCV 矩形分组，外部 NMS 处理的是该分组结果，不能再称为原始候选。
单在 group2 后增加 NMS/WBC 几乎没有效果；关闭 group 后 NMS 在 A 改善 F1，但不是纯粹减少框数即改善。
例如原 group0 TP/FP=9/247，Greedy.45 为7/87：既损失2个 TP，也去除160个 FP，需同时看两者。
WBC 没有显示出稳定优于 Greedy 的独立证据；未对不同 SVM 评分/分类器跨来源融合。

## 冻结候选验证

{tables["pedestrian"]}

准确性/均衡组合：gamma=True、内部最小高度480、group0+Greedy.45、hit0、stride8、padding8、scale1.05。
其验证 Precision=8.40%、Recall=8.23%，纯负图 FPPI=.907（68 FP /75 图）、出现误检比例44%。
原基线纯负图 FPPI=.120（9 FP /75 图）、出现误检比例6.67%。更高 F1 不足以补偿实际误报问题，候选未通过验收。
实时候选 scale1.1 的纯负图 FPPI=.040，召回仅1.03%，不能把减少输出理解为检测能力提升。

{perf_table(performance, "pedestrian")}

内部缩放按实际工作宽高分别还原 x/y，再减反射补边、应用训练标定、裁剪原帧；
实验固定工作宽也按实际舍入后的宽高分别还原。已测试非整数比例、原帧不变性；
原有适配器坐标测试继续通过，非依靠观察视频猜测坐标正确。没有真实标定文件时收缩比始终为0。

## 问题原因：召回、定位与任务定义

验证集389个目标：V0 任一输出与 GT 交叠 IoU≥.1/.3/.5 的覆盖数58/27/6；
组合171/93/32。这里是逐 GT 最佳候选覆盖，**不是一对一 Recall**，不用于抬高精度指标。
仅将 IoU 门槛放宽到.3并不能覆盖多数目标，说明不止边框偏移，还存在候选/分类器召回不足。
既有输出在 .3→.5 间又损失21或61个目标，说明定位同样是实质问题。

小目标（原框高<128）146个，基线0 TP、组合8 TP；中尺度129个为4→13，大尺度114个为2→11。
固定窗口在原尺度不能直接覆盖低于64×128的完整目标，上采样可改变对应原图最小尺度，但不能恢复已丢失的细节。
搜索密度和分辨率不是唯一问题：239个截断目标基线0 TP、组合10 TP；150个非截断目标6→22 TP，仍然很低。
VOC person 中坐姿、骑乘、局部身体与训练全身直立窗口的任务差异，经案例目视得到支持，
但没有姿态逐目标标签，不能量化“全部漏检有多少由姿态导致”。

原窗口包含上下文的推断与过宽/过高框案例相符，但缺训练标定不能从验证集倒推收缩参数。
SVM 能力、上下文定位与目标定义的纯贡献尚未解耦；需要真实组员训练产物及适配的独立全身数据。
本轮没有将 VOC 结果与组员 INRIA AP=78.30% 或论文 FPPW 做数值横比。

## V3/V4/V5 与阻塞

重新搜索后，真实 inria_hnm_linear_svm.npz、train_box_calibration.npz、
inria_stage2_multifeature_svm.npz 仍未取得。搜索出的同名 pytest NPZ 是合成测试夹具，已排除；
三版本均 **BLOCKED**，没有重新训练、生成模拟权重或自动替代。
组员文档记录环境为 OpenCV4.13.0/NumPy2.4.2，与当前4.12.0/2.2.6不同；必须取得原环境/版本与训练来源后复核。
训练 NPZ 可覆写 gamma 参数，V4 融合 alpha 来自模型 metadata，无法仅凭配置文本保证真实推理等价。

下一步须分别测 V3 的 HNM 分类改进、真实训练框校准对定位的贡献；
V4 第一阶段候选上限、去重后精排特征及融合权重；V5 缩放/阈值/两级聚合是否必要。
组员 preset 同时包含内部 WBC 和外部 WBC/score gate，不应未经实测删除或声称有益。

## 分层诊断

|诊断层面|问题状态|实验证据|建议|
|---|---|---|---|
|图像预处理|有实验支持：增强非稳定收益|外部gamma/CLAHE A TP=0；Gaussian仅4 TP|保持默认关闭，条件专项另验|
|特征提取|已确认官方参考差异|gamma False vs无参True；其余主要属性/维度一致|保留真实官方对照，不能归因全部错误|
|分类器模型|域外能力不足推断；新模型BLOCKED|B TP6/10；高低阈值均不足|先取得HNM/多特征原产物、适配全身数据|
|搜索策略|已确认尺度与密度取舍|上采样增加小目标TP，宽1280成本高|仅针对目标尺寸选择工作尺度|
|阈值|已确认降误报与召回冲突|高hit/稀疏搜索丢TP；group0大量FP|加入明确FPPI/Recall门槛再选档|
|后处理|已确认聚合位置有影响，不能补救分类|group2后NMS无益；group0+NMS改善但FP仍高|分别记录正滑窗、内分组、外去重|
|计算效率|已确认成本；实时档不等于合格|三轮纯检测及五视频三轮|拒绝仅以FPS验收|

结论：未发现本轮输入上的适配输出错误；gamma 是已确认的配置差异。小目标、截断/姿态与背景相似性
属于当前传统特征/训练分布的重要限制；阈值、搜索与后处理只能部分缓解。优先复核已有组员成果，
不建议继续大规模 V0 参数穷举，也不据此直接宣布所有传统 HOG 分类器均应放弃。
""",
    )
    write(
        root / "REPRODUCE.md",
        """
# 复现与产物索引

在仓库根目录运行，正式系统默认配置不会改变。使用新输出目录；保留历史目录。

```powershell
$run = 'data/processed/algorithm_diagnosis/20261202_diagnosis_01'
.venv/Scripts/python.exe scripts/diagnosis_fetch.py --output "$run/resources"
.venv/Scripts/python.exe scripts/diagnosis_data.py --output $run
# 先逐帧目视审核 review_negative_pending 样本，写入审核依据，再启用负样本评价。
.venv/Scripts/python.exe scripts/run_algorithm_diagnosis.py --output $run --phase screen --threads 4
.venv/Scripts/python.exe scripts/run_algorithm_diagnosis.py --output $run --phase validate --threads 4
.venv/Scripts/python.exe scripts/run_algorithm_diagnosis.py --output $run --phase performance --threads 4
.venv/Scripts/python.exe scripts/diagnosis_analysis.py --output $run
.venv/Scripts/python.exe scripts/diagnosis_video.py --output $run --threads 4
.venv/Scripts/python.exe scripts/diagnosis_report.py --output $run
```

初始 VOC/视频准备曾在 FDDB 下载期间单独执行，manifest_pending_fddb.json 只是中间记录，
最终评价只使用 DATA_MANIFEST.json。源码/数据下载失败与镜像重试记录在 resources/downloads.json；
FDDB 原站502/404，镜像固定提交039e32dbad66518f2d33603eb7a54c9ff9f8ff44，
原归档 SHA256 db1ba0de162bcbcaa2ac4eddd8befcd6201298c11a456e31a90ed37bf307bd5b，
椭圆包4f5a2ea975cfa9d47a988c2ad5149fd1c696eb9eaea39f5d4b52572596ca80e6，与镜像 LFS标识一致；
尚无原站可达下载用于逐字节交叉验证。原椭圆格式依据 Jain/Learned-Miller 的 FDDB 原论文，未用镜像派生框。

VOC 本地归档 SHA256 7d8cd951101b0957ddfd7a530bdc8a94f06121cfc1e511bb5937e973020c7508，
保留官方 XML 和全部选择图像哈希，划分见清单。数据不继承本仓库代码许可，不发布归档。
FDDB 原图版权保留原作者；视频作者、来源、各自 CC BY-SA/CC0 许可见 DATA_SOURCES.md。
截图、缩放、绘框和截取视频沿用源素材相应条款；不将公开可下载解释为任意再分发授权。

绘图专用依赖实际安装命令：

```powershell
.venv/Scripts/python.exe -m pip install --target "$run/plot_dependencies" matplotlib==3.10.7 numpy==2.2.6 --disable-pip-version-check --no-warn-script-location
```

所有解析后的绘图依赖版本见 plot_requirements.lock。仅将该目录加入分析脚本的临时 sys.path。
第一次绘图出现默认字体缓存目录权限告警但图表生成完成，之后设置本轮 tmp/matplotlib 修正；日志保留。

- experiment_results.csv / results/：全部 A/B 配置与指标；predictions/：逐图输出、耗时和配置。
- performance_repeats.json：全部三轮计时及逐样本耗时；performance_samples_*.json：固定30张样本。
- recommended_configs.json：仅 A 选择的原始冻结参数；candidate_validation_review.json：B 后验收状态，不改参数。
- source_audit.json / resources/ / model_inventory.json：实际版本、模型哈希、源码核查及调用等价证据。
- localization_and_scores.json：不同 IoU 下候选覆盖、尺寸/截断、TP/FP得分；不是放宽版正式准确率。
- charts/：PNG 和 Pareto SVG；cases/ / case_manifest.json：成功、未匹配、漏检、定位案例及匹配记录。
- videos/：每次真实运行的 MP4、JSONL、参数；video_results.json、video_inputs.json：完整视频指标和源帧区间。
- scripts/：本轮实验脚本快照；commands.jsonl / logs/ / verification.json：实际运行命令和检查结果。

阶段 screen 能复用完整同配置结果，拒绝截断/配置不符的 JSONL；validate 仅重读已有完整预测，
不要删除失败结果或在 B 上反复改配置。video 输出目录已存在时拒绝覆盖，重跑请创建新运行目录。
""",
    )
    previous = Path("data/processed/e2e_validation/20261202_1745/DATA_SOURCES.md")
    write(
        root / "DATA_SOURCES.md",
        (
            "# 本轮来源说明\n\n"
            "FDDB 原始椭圆/图像归档、镜像提交和哈希见 REPRODUCE.md、resources/downloads.json；"
            "VOC 官方 XML/图像、train/val 选择见 DATA_MANIFEST.json。未继承仓库代码许可。\n\n"
            "本轮视频复用下述上一轮源文件，新增截取起点/帧数见 video_inputs.json；"
            "新产物由截取、再次MP4编码、绘框和截图产生，沿用各源对应许可。\n\n"
            "以下是上一轮来源原文。其中所有相对目录均相对于 "
            "data/processed/e2e_validation/20261202_1745/，不是本轮目录；原WebM仍保留在那里。\n\n"
            + previous.read_text(encoding="utf-8")
        ),
    )
    for path in Path("scripts").glob("*diagnos*.py"):
        shutil.copy2(path, root / "scripts" / path.name)
    print(
        "Wrote reports from",
        len(results),
        "observed experiment results and",
        len(video),
        "video runs",
    )


if __name__ == "__main__":
    main()
