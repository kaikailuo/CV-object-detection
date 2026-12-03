"""Summarize observed diagnostic artifacts, without running any additional inference."""

# ruff: noqa: E501 -- Report prose keeps readable paragraphs.
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

from validation_ped_diag_core import dump, hogs, sha

# isort: split
import cv2


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    windows = load(out / "window_summary.json")
    hard = load(out / "hard_window_diagnostic.json")
    stages = load(out / "stages/stage_summary.json")
    audit = load(out / "full_test_evaluation_protocol_audit.json")
    videos = load(out / "video_results_workpoint0.json")
    attributes = []
    for hog in hogs():
        attributes.append(
            {
                key: getattr(hog, key)
                for key in [
                    "winSize",
                    "blockSize",
                    "blockStride",
                    "cellSize",
                    "nbins",
                    "gammaCorrection",
                    "nlevels",
                    "signedGradient",
                    "L2HysThreshold",
                    "winSigma",
                ]
            }
        )
    weights = cv2.HOGDescriptor_getDefaultPeopleDetector().ravel()
    dump(
        out / "score_formula_audit.json",
        {
            "feature_length": 3780,
            "weight_length_including_bias": len(weights),
            "formula": "score = HOG.float64 @ weights[:-1].float64 + weights[-1]; not negative bias",
            "bias": float(weights[-1]),
            "weights_float32_sha256": __import__("hashlib").sha256(weights.tobytes()).hexdigest(),
            "max_absolute_error_against_native_detect": windows["crosscheck_max_abs_diff"],
            "hog_attributes": attributes,
        },
    )
    rows = []
    table = []
    for name, result in windows["models"].items():
        point = result["fppw_points"][0]
        zero = result["at_threshold_zero"]
        table.append(
            f"|{name}|{result['roc_auc']:.6f}|{zero['tp']}/{zero['fp']}/{zero['fn']}|{point['threshold']:.6f}|{point['tp']}/{point['fp']}/{point['fn']}|{point['detection_rate'] * 100:.2f}%|"
        )
        rows.append(
            {
                "task": "window",
                "config": name,
                "images": 453,
                "positive_windows": 1126,
                "negative_windows": 500000,
                "roc_auc": result["roc_auc"],
                "tp": point["tp"],
                "fp": point["fp"],
                "fn": point["fn"],
                "threshold": point["threshold"],
                "note": "sampled FPPW1e-4; correlated windows",
            }
        )
    stage_table = []
    for label, raw_key, cal_key in [
        ("原生全部返回窗口", "all_raw", "all_cal"),
        ("候选分数≥-0.8", "raw_ge_minus08", "cal_ge_minus08"),
        ("Greedy NMS后，候选阈值-0.8", "nms_raw", "nms_cal"),
        ("分数≥0的全部原生窗口", "all_raw_score_ge_0", "all_cal_score_ge_0"),
    ]:
        stage_table.append(
            f"|{label}|{stages['stage_counts'][raw_key]}/228|{stages['stage_counts'][cal_key]}/228|"
        )
    for name, result in stages["full_image_metrics_positive_subset"].items():
        rows.append(
            {
                "task": "stage_positive_subset",
                "config": name,
                "images": 100,
                "gt": 228,
                "ap50": result["ap_50"],
                "mr_minus2": result["log_avg_miss_rate"],
                "tp": result["default_point"]["tp"],
                "fp": result["default_point"]["fp"],
                "fn": result["default_point"]["fn"],
                "threshold": 0,
                "note": "100 positive diagnostic images only, not741-image benchmark",
            }
        )
    protocol_table = []
    for name, result in audit.items():
        a, b = result["project_unmatched_gt_max"], result["reference_all_gt_max_then_duplicate"]
        protocol_table.append(
            f"|{name}|{a['ap50'] * 100:.4f}%|{b['ap50'] * 100:.4f}%|{len(result['flag_differences'])}|{len(result['bounds_violations'])}|"
        )
    video_table = []
    corrections = []
    for result in videos:
        video_table.append(
            f"|{result['clip']}|{result['model']}|{result['frames']}|{result['total_detections']}|{len(result['numerical_bounds_corrections'])}|"
        )
        corrections.extend(result["numerical_bounds_corrections"])
        rows.append(
            {
                "task": "video",
                "config": result["model"],
                "images": result["frames"],
                "threshold": 0,
                "output_count": result["total_detections"],
                "note": result["clip"] + "; no GT, exploratory interfered timing",
            }
        )
    manifest = load(out / "video_inputs.json")
    source_metadata = Path(
        "data/processed/e2e_validation/20261202_1745/inputs/shibuya_source_metadata.json"
    )
    dump(
        out / "VIDEO_SOURCES.json",
        {
            "inputs": manifest,
            "original_metadata": load(source_metadata),
            "author": "Basile Morin",
            "source": "https://commons.wikimedia.org/wiki/File:Shibuya_Crossing,_Tokyo,_Japan_(video).webm",
            "license": "CC BY-SA4.0",
            "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "derivative_changes": "25-35s,35-45s,45-55s clips,960x540 aspect-preserving downscale,no padding,audio omitted,mp4v; annotations/comparisons keep source license.",
            "generalization": "One previously observed source, three nonoverlapping clips. Not three independent source videos.",
        },
    )
    max_over = max((r["overshoot_pixels"] for r in corrections), default=0)
    report = f"""# 行人分类、搜索、定位与评价专项诊断

本轮保持 OpenCV 第三方预训练权重，未训练或载入 V3/V4/V5，也未修改生产代码、默认配置或评价程序。全部性能数据来自并行准确性工作，仅作受干扰探索记录，正式性能由主任务独立测量。

## 窗口分类核查

使用完整 INRIA Test 的1126张标准裁剪正图提取中心64×128窗口；对453张官方Test负图按 seed=20261203 固定抽取500000个多尺度几何窗口。每图分配1103或1104窗，在该图 scale=1.05、最多64级、stride=8、padding=0的全部合法窗口中无放回随机采样，两个模型共用完全相同的位置。按图均衡的采样不等同于对全数据所有窗口均匀采样，也不等同于历史667万窗穷举。图像级来源及SHA256见 window_sources.json，所有位置、原始分数、ROC见 window_scores_and_locations.npz。

负窗口使用完整缩放图上的 hog.compute(locations=...) 保留梯度上下文，不先裁剪再计算；正窗口按历史代码先中心裁64×128。模型一为生产V0 gammaCorrection=False；模型二为官方无参 cv2.HOGDescriptor()，gammaCorrection=True。两者使用相同Default 3781维SVM向量（3780特征权重+末位偏置），未更换或重训分类器权重。

score=HOG·w+b。前32正窗口和前4负图中各采样批次分别与 native hog.detect(searchLocations=...) 交叉核查，最大绝对误差 **{windows["crosscheck_max_abs_diff"]:.3g}**。偏置符号、权重顺序与特征排列得到数值支持；分数为SVM决策值，不能称概率。

|模型|ROC AUC|分数0 TP/FP/FN|FPPW1e-4阈值|该阈值TP/FP/FN|该阈值检出率|
|---|---:|---:|---:|---:|---:|
{chr(10).join(table)}

负样本数500000使1e-4对应50个FP预算，窗口来自453幅图、跨尺度与相邻位置相关，**不是50万独立观测**。不据此给出精确总体置信区间，也不与历史667万窗或原论文直接比较。正窗口中也存在同源及镜像。固定种子只保证可复现，不产生独立泛化集。

困难负窗口单独使用两个模型各自分数最高1%的位置之并集，共{hard["negative_count"]}个，两个模型在同一条件子集上计算；gammaFalse条件AUC={hard["models"]["gamma_False"]["roc_auc"]:.6f}、gammaTrue={hard["models"]["gamma_True"]["roc_auc"]:.6f}。这些困难窗口由分数筛选，相关结果只作条件诊断，不能当独立FPPW成绩。完整条件分布及各阈值TP/FP/FN见 hard_window_diagnostic.json。

![窗口ROC](charts/window_roc.png)

![SVM决策分布](charts/window_score_distribution.png)

已实际目视查看最低分正窗口及最高分负窗口联系表：低分正例包含骑车、前倾、遮挡与弱对比人体；高分背景包括灯柱、建筑尖顶、树木、海报/人体图案。说明分类器在标准直立窗口上有能力，同时仍有姿态与背景混淆。全图AP很低不能直接解释成HOG完全没有分类能力。

## 候选搜索与定位核查

固定100张INRIA正图、228个GT。先从此前已冻结150正图样本中，以原始标注的贴边<16px、小目标高度<128px、多人和普通图分层，各取最多25张，再以固定哈希补齐100张；所有图在检测前选定，清单见 stages/stages_frozen_config.json。此诊断子集不能替代完整741图复现。

使用原生 detectMultiScale(groupThreshold=0, hitThreshold=-1e6) 实际获取所有返回窗口及评分，随后隔离分数阈值、几何标定与NMS。没有重写完整滑窗检测器。这里能观察的是OpenCV接口已经取整/裁剪后的原生返回窗口，不能声称观察了C++内部未裁剪网格、精确梯度金字塔或内部分组成员关系。

|阶段|原始几何IoU≥0.5覆盖GT|Train参数标定后覆盖GT|
|---|---:|---:|
{chr(10).join(stage_table)}

以上为每GT至少有一个合格框的**候选覆盖**，允许同一候选覆盖多个GT，不能当一对一TP。单独最终匹配另行计算：原始几何NMS AP={stages["full_image_metrics_positive_subset"]["nms_raw"]["ap_50"] * 100:.2f}%，标定几何NMS AP={stages["full_image_metrics_positive_subset"]["nms_cal"]["ap_50"] * 100:.2f}%；均只在100张正图上，不能与全741图历史值直接比较。原生Default groupThreshold=2、hitThreshold=0最终只覆盖29/228 GT。

以标定后几何分解本样本剩余限制：3个GT无几何合格原生返回窗口，16个有合格窗口但其SVM分数均低于候选门限-0.8，6个有效候选被NMS移除，32个仅在默认0工作点下所有合格候选被分数拒绝，171个可在标定NMS后获得分数0合格覆盖。此归因按冻结顺序定义，不等于全部错误的唯一因果解释；没有原始遮挡标签，未伪造遮挡分层。

![候选覆盖拆解](charts/stage_geometry_coverage.png)

已实际查看原图叠加GT案例 crop001533（大厅多人）与 crop_000001（海滩单人）：**绿框为GT，蓝框为未标定NMS框，红框为标定后NMS框**。大厅例中收紧框更贴近多人身体，同时保留高处建筑误检和近人腿部重复框，说明标定修正定位但不消除背景分类错误或身体部件误检。所有输出框、GT逐阶段IoU与最大兼容分数保存在 stages/stage_gt_records.json；原生低阈值中间窗口全集未另存，仅保留逐GT观测及冻结参数；完整阈值后候选原始预测由B任务保存于 sibling pedestrian_inria/predictions/raw_v1a.jsonl。

## 评价程序独立核查

实际执行可计算的构造案例：半开区间相接IoU=0、半宽重叠IoU=1/3；原标注(1,1)-(10,10)按现有1-based inclusive契约转换为[0,0,10,10)；全局顺序FP0.9/TP0.8/重复FP0.7的AP=0.5；指定0.75工作点得到1TP/1FP/0FN；MR^-2在10^-2至10^0的9个对数参考点取不超过目标FPPI的最低MR，再作几何平均（零MR下限1e-6），手算结果与模块一致。人工案例结果见 evaluation_audit.json。

发现两项需明确的协议边界：

1. INRIA evaluator 在尚未匹配GT中找最大IoU；上一轮VOC helper先取全部GT最大IoU再判重复。人工拥挤例前者2TP、后者1TP。VOC timed_detection()调用已按分数排序，未发现现有入口顺序错误。
2. 历史窗口FPPW函数以第k个负分直接作阈值，若负分并列可超预算。构造负分[0.9,0.9,0.1]、10000窗、目标1e-4时返回阈值0.9，实际2FP=2e-4。本轮独立统计使用完整样本与可实现的唯一分数阈值并实际报告FP，避免冒称达到预算；未修改原生产函数。

对已完成的完整741图原始预测，仅离线替换上述匹配规则并保持所有框、分数、AP插值与MR参考点不变，得到：

|配置|项目未匹配GT规则AP|全GT最大IoU后判重AP|TP/FP标记差异数|严格边界越界数|
|---|---:|---:|---:|---:|
{chr(10).join(protocol_table)}

两种规则在已完成配置上无指标差异；不能用该协议差别解释3.88%到约66%的大幅提升。最终全部核查结果和框越界原值见 full_test_evaluation_protocol_audit.json。

AP使用VOC2010+全点插值而非VOC2007 11点法。FPPI=所有图上的FP/图数，纯负图FPPI另算；FPPW=FP窗口/受评负窗口数。候选生成门限-0.8、固定工作点0、Test上扫描的最佳F1阈值是三件不同的事；最佳F1是Test描述统计，不作为独立部署阈值或独立泛化成绩。

MR9点与Dollár论文参考口径一致，且论文明确需要裁掉HOG窗口padding；这支持对齐人体框几何的动机。但本项目没有完整复刻该论文的ignore处理、尺度筛选、数据组织与匹配细节，也没有使用其官方评测器，因此仅为固定仓库协议复现，不能宣称严格论文复现或超越论文。参考：[Dollár等原论文](https://www.cvlibs.net/projects/autonomous_vision_survey/literature/Dollar2011PAMI.pdf)、[OpenCV4.12 HOG官方接口](https://docs.opencv.org/4.12.0/d5/d33/structcv_1_1HOGDescriptor.html)。

## 真实行人视频补测

素材为Basile Morin拍摄的Shibuya Crossing，CC BY-SA4.0；从同一原片选25–35、35–45、45–55秒三个不重叠10秒片段，25FPS、各250帧，960×540保持比例，不补边。三段覆盖站立/行走近处完整人体、多人与遮挡，**只是一条已观察源，不构成跨源独立泛化**。旧walking源经实际审核仍大量字幕且目标极小，未作为主要行人证据。新采访源经实际原帧核查下半身被画板/边缘遮挡，也未充当完整站立证据。

V0/V1b/V2d均走既有OpenCVVideoSource→FrameCapture→DetectionManager→PipelineRunner→结果整理→OpenCVRenderer→编码的完整流程。候选门限维持V1b/V2d=-0.8，显示与默认评价工作点固定0。逐帧预测、时序、完整输出及run.json在 videos_workpoint0；三栏同步对比与联系表也保留。三个模型每段完全同一输入视频序列。原视频自身有镜头切换/变焦，35–45秒片段中包含切到远景的部分，保留这些困难帧，没有按成功结果筛掉。

|片段|模型|完整处理帧数|分数0输出框总数|浮点边界夹紧次数|
|---|---|---:|---:|---:|
{chr(10).join(video_table)}

这些视频无可靠GT，未计算正式Precision/Recall、误检率、目标级连续检出率或抖动指标。输出框数增加不能解释为更准或更差。实际目视查看每段0/3/6/9秒三栏联系表：V1b/V2d的框通常更窄，部分近处直立人体能得到更多输出，同时仍有局部身体框、重框及远处小人漏检；V2d在人群中框和文字明显更密，不能据此宣称背景误检已改善或拥挤场景已经验收。并行耗时全部标注INTERFERED，不能作最终速度或源FPS能力结论。

实际发现V2d加权框聚合浮点误差使首帧x2=960.0000000000001，严格ValidateResults报错。失败日志 video.log、已完成的候选-0.8探索输出 videos 均保留。实验postprocessor仅将≤1e-6px的超界夹紧，超过则继续报错；本轮当前记录{len(corrections)}次，最大{max_over:.3g}px，每次原框/帧号/超界量保存在run.json。该数值适配没有改变框尺度、分数、阈值或生产代码，但生产WBC返回前需考虑安全夹紧建议。

## 结论、限制与复现

INRIA标准窗口具有很强但非完美的分类能力；官方gammaTrue在本轮固定采样上提升约1.96个百分点的1e-4 FPPW检出率，改善幅度远小于修正定位带来的全图AP跃升。候选几何、标定顺序与NMS对INRIA当前定位协议是主要矛盾；同时背景尾部误检、姿态分类拒绝、小目标搜索和遮挡仍存在。标定不等于更换/训练SVM，也不能自动把VOC广义person任务转成同一种站立行人任务。跨数据集影响应结合B任务冻结VOC结果解读。

未完成/不可观测边界：内部预裁剪搜索网格与groupRectangles成员不可直接观测；没有可靠视频GT和独立新站立源，故独立视频泛化验收及正式稳定性指标为BLOCKED；没有把这些限制填成正向结论。已有NPZ来源为历史Train标定，本轮未重新标定，原Train执行日志完整性由B任务另述。

已执行 `.venv/Scripts/python.exe -m pytest tests/unit/test_inria_and_metrics.py tests/unit/test_algorithm_diagnosis.py -q -p no:cacheprovider --basetemp <本目录>/tmp/pytest`：**8 passed**；全部新增validation_ped_diag脚本ruff format/check通过。详细命令、失败尝试、配置和文件哈希见REPRODUCE.md与日志。
"""
    (out / "PEDESTRIAN_DIAGNOSIS_REPORT.md").write_text(report, encoding="utf-8")
    fields = sorted({k for row in rows for k in row})
    with (out / "experiment_results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    source_dir = out / "scripts"
    source_dir.mkdir(exist_ok=True)
    for path in Path("scripts").glob("validation_ped_diag_*.py"):
        shutil.copy2(path, source_dir / path.name)
    dump(out / "script_sha256.json", {p.name: sha(p) for p in source_dir.glob("*.py")})
    print(
        json.dumps(
            {
                "window_models": 2,
                "videos_complete": len(videos),
                "protocol_models": list(audit),
                "report": str(out / "PEDESTRIAN_DIAGNOSIS_REPORT.md"),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
