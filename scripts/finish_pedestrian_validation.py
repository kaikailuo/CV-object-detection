"""Assemble the acceptance decisions from completed, inspectable experiment artifacts."""
# ruff: noqa: E501

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from report_pedestrian_validation import metric_table, read
from validate_pedestrian_resources import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    inputs = read(run / "report_inputs.json")
    windows = read(run / "window_results.json")
    rows = {(r["dataset"], r["variant"]): r for r in inputs["diagnostic"]}
    ablations = [read(p) for p in sorted((run / "results").glob("*ablation*.json"))]
    lookup = {(r["dataset"], r["variant"]): r for r in ablations}
    videos = read(run / "video_results.json")
    four = read(run / "video_results_t4.json")
    joint = read(run / "joint_video_results_t4.json")
    v5_fps = [v["throughput_fps"] for v in four if v["variant"] == "V5"]
    coordinate_failures = sum(r.get("failed_images", 0) for r in inputs["formal"])
    text = [
        "# 行人检测真实模型恢复与验收报告",
        "",
        f"完成日期：{datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M %Z')}。run_id沿用资源恢复开始时的20261202_models_01；实验跨越12月2日至3日。",
        "",
        "## 验收结论",
        "",
        "真实模型资源已恢复，权重及特征兼容性通过。V4在INRIA适用场景中值得继续验证，但本轮不批准修改任何默认检测器。广义VOC person能力仍低，正式处理还存在浮点框越界异常。历史报告中的‘Test不参与调参’和‘直接超越论文’不成立或证据不足。",
        "",
        "所有正式配置保持原值。*_tolerance 为明确独立的诊断实验，只纠正<=1e-9像素的边界浮点误差，不能冒充正式系统通过。正式失败图片的条件指标与完整250图指标分表呈现；诊断主表两套数据各完整250图。",
        "",
        "|问题|判定|依据与边界|",
        "|---|---|---|",
    ]
    questions = [
        (
            "1. 模型真实可用并与当前代码兼容？",
            "PASS（模型）；FAIL（稳定接入）",
            f"真实原始NPZ加载、3781/6676维、数值有限、实际权重逐元素一致、手工评分一致；正式图片共{coordinate_failures}次边界异常。训练全过程真实性仍依赖提供者记录。",
        ),
        (
            "2. V3提升了第一阶段分类与候选能力？",
            "FAIL（普遍增益未证实）",
            f"V3窗口AUC={windows['V3']['auc']:.4f}，同Gaussian的OpenCV Gamma=True AUC={windows['V3_builtin_gamma_true']['auc']:.4f}；无平滑V3={windows['V3_no_preprocess']['auc']:.4f}、无平滑OpenCV Gamma=True={windows['official_gamma_true']['auc']:.4f}。差异很小，未据此宣称显著劣化；同几何builtin消融和raw覆盖另列。相对V0的整套提升不能单归因HNM，也不能分离HNM与整次重训。",
        ),
        (
            "3. 标定显著改善定位？",
            "PASS（限定INRIA）；不作跨域保证",
            f"固定INRIA子集配对召回增量={inputs['bootstrap']['inria']['paired_recall_delta']:.4f}，图像bootstrap95%CI={inputs['bootstrap']['inria']['image_bootstrap_95ci']}。无NMS的同搜索几何比较见calibration_bootstrap.json；VOC适配需单独判断。",
        ),
        (
            "4. V4多特征精排有效减少误检？",
            "PASS（本轮复核集合）",
            "同一V4第一阶段候选，在stage2_contributions.json比较stage1门限0与融合门限0的TP/FP/FN/AP；有减少误检证据，但不能恢复阶段一缺失目标，且要报告TP损失及额外耗时。",
        ),
        (
            "5. V5在合理准确性下实时？",
            "PASS（仅吞吐）/BLOCKED（最终准确性验收）"
            if min(v5_fps) >= 25
            else "FAIL（当前25FPS街景吞吐）",
            f"四线程同一25FPS街景三轮端到端FPS={list(map(lambda x: round(x, 2), v5_fps))}；单线程结果独立列出。此处实时操作化为追上该25FPS输入，不替代课程未明确的最终延迟/准确性门槛；5秒离线片段也不是持续摄像头延迟验收。",
        ),
        (
            "6. VOC低效果主要原因？",
            "PASS（多因素诊断）；BLOCKED（唯一主因排序）",
            "INRIA与VOC差异、窗口分类、raw逐GT覆盖、标定及上采样对照共同表明任务分布、搜索候选及定位都有关。VOC没有本轮新增直立/坐姿人工标签，不把nontruncated等同直立完整人体；无法严谨给出唯一主因的占比。",
        ),
        (
            "7. 历史结论能复现？",
            "FAIL（原强结论）；BLOCKED（精确历史数值）",
            "精排改善与定位贡献可部分复核；精确741图AP/全负金字塔FPPW未复跑，环境与正式配置不同，不能复述为已复现。Test选择预处理与严格隔离叙述冲突，论文协议未统一，速度只能按本轮条件陈述。",
        ),
        (
            "8. 存在值得最终采用的候选？",
            "PASS（研究候选）；BLOCKED（最终采用）",
            "V4为适用直立行人场景的精度候选，V5为速度对照。还需修复边界异常、确认目标范围、设置合格工作点并做未参与选择的数据验证；本轮不改变默认参数。",
        ),
        (
            "9. 传统行人路线值得保留？",
            "PASS（受限场景与课程基线）",
            "保留可解释的HOG/SVM及精排对照；不将INRIA结果推广为广义person鲁棒检测，也不将第三方HOG/SVM训练器称为本项目从零复现。",
        ),
        (
            "10. 尚待负责人决策的问题？",
            "BLOCKED（需要技术决策）",
            "明确完整直立行人还是广义person、准确性和延迟验收门槛；授权后修复浮点边界及窗口/全图二阶段输入差异；按原图/人物分组重审Train内部验证与全新holdout；确认模型/数据许可和训练清单；决定线程及精度速度档位。",
        ),
    ]
    for question, status, evidence in questions:
        text.append(f"|{question}|{status}|{evidence}|")
    write_json(
        run / "ACCEPTANCE_DECISIONS.json",
        [dict(question=q, status=s, evidence=e) for q, s, e in questions],
    )
    text += [
        "",
        "## 实验一：真实模型接入与正式稳定性",
        "",
        "模型哈希、字段、维度、Gamma、alpha、标定、特征顺序、来源与训练划分详见 MODEL_AUDIT.md 和 runtime_model_audit.json。正式CLI视频记录包含每档实际加载资源、哈希及完整逐帧日志。原图坐标变换用真实V5原始滑窗验证；该验证不覆盖后续WBC浮点超界缺陷。",
        "",
        metric_table(inputs["formal"]),
        "",
        "正式表的图数为成功处理图数，失败图单独列出；不同失败子集的P/R/AP不可直接公平比较。错误原始坐标见errors/，例如VOC 005278宽度超出约5.68e-14像素；生产代码未修复。",
        "",
        "## 实验二：完整图像检测（完整集合诊断复核）",
        "",
        metric_table(inputs["diagnostic"]),
        "",
        "两数据集均是开发/复核结果。AP是当前门限截断后的输出AP，不是所有负分候选的完整PR上界。匹配IoU仅统计TP，不能单独说明全部GT定位质量。大小、截断/遮挡分层见对应results/ JSON；未存在的标签不补造。",
        "",
        "### 标准窗口分类",
        "",
        "|配置|正/负窗口|AUC|TPR@0|FPR@0|TPR在FPR<=1%下的最大值|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, w in windows.items():
        text.append(
            f"|{name}|{w['positive_n']}/{w['negative_n']}|{w['auc']:.4f}|{w['tpr_at_zero']:.4f}|{w['fpr_at_zero']:.4f}|{w['best_tpr_at_fpr_0.01']:.4f}|"
        )
    text += [
        "",
        "200个标准Test正窗取70x134中心64x128，1000负窗为固定随机原尺寸裁剪。FPR采样分辨率为0.001，不能声称复现1e-4 FPPW。V4窗口接口对二阶段也做Gaussian，而全图接口使用原图ROI；V4_no_preprocess为单独路径差异对照，不偷偷替换正式窗口分数。",
        "",
        "## 实验三：贡献消融",
        "",
        "完整50图固定子集结果见 ABLATIONS.md / experiment_results.csv，图表见charts/ablations.png。每个数据集分别评价，不混合成一个AP。所有候选方案都预先指定，无大范围参数网格或重新训练。",
        "",
        "### V3：分类器、几何与搜索",
        "",
        "|数据|配置|TP/FP/FN|AP|R|覆盖@.5（命中/GT）|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dataset in ("inria_ablation_tolerance", "voc_ablation_tolerance"):
        for name in (
            "V3",
            "V3_builtin",
            "V3_builtin_gamma_true",
            "V3_no_calibration",
            "V3_raw",
            "V3_raw_no_calibration",
            "V3_upsample640",
        ):
            r = lookup[(dataset, name)]
            text.append(
                f"|{dataset.split('_')[0]}|{name}|{r['tp']}/{r['fp']}/{r['fn']}|{r['ap50']:.4f}|{r['recall']:.4f}|{r['coverage']['0.5']}|"
            )
    text += [
        "",
        "builtin保留当前Gamma=False生产基线作为对照，同时另列Gamma=True，避免只与错误特征条件下的基线比较。HNM原始模型始终使用元数据False。标定会改变NMS聚合分组；因此另提供无NMS、同搜索的raw几何对照，及逐GT最大IoU/覆盖率，不能把整套AP增量当纯分类器收益。上采样增加搜索分辨率及耗时，不代表能解决所有坐姿/遮挡。",
        "",
        "### V4：同一候选的精排与过滤",
        "",
        "|数据/阶段|TP/FP/FN|AP|输出数|",
        "|---|---:|---:|---:|",
    ]
    for dataset, phases in inputs["stage2"].items():
        for phase, r in phases.items():
            text.append(
                f"|{dataset}/{phase}|{r['tp']}/{r['fp']}/{r['fn']}|{r['ap50']:.4f}|{r['output_count']}|"
            )
    text += [
        "",
        "|数据|原始候选数|去重候选数|精排调用图片|特征/评分总耗时ms|原始覆盖@.5|去重覆盖@.5|最终覆盖@.5|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in ("inria_tolerance", "voc_tolerance"):
        r = rows[(dataset, "V4")]
        text.append(
            f"|{dataset}|{r['stage1_raw_count']}|{r['stage1_dedup_count']}|{r['stage2_calls']}|{r['stage2_total_ms']:.2f}|{r['stage1_raw_coverage']['0.5']}|{r['stage1_dedup_coverage']['0.5']}|{r['coverage']['0.5']}|"
        )
    text += [
        "",
        "精排在去重候选上只改分数/过滤，不产生新候选；第二次外部WBC可能移动框，因此最终覆盖也需检查。s1_gate0与fused_gate0在相同候选和0门限下比较，融合无门限与有门限分别列出；alpha=1只作对照，原recommended_alpha=.4始终是正式值。stage2_total_ms是实际特征与评分成本，不含探针再次NMS开销；精度实验整体计时含探针，不用于实时结论。",
        "",
        "### V5：准确性与速度权衡",
        "",
        "|数据|配置|TP/FP/FN|AP|R|",
        "|---|---|---:|---:|---:|",
    ]
    for dataset in ("inria_ablation_tolerance", "voc_ablation_tolerance"):
        for name in (
            "V5",
            "V5_full_width",
            "V5_fine_scale",
            "V5_stride16",
            "V5_historical",
            "V5_no_external",
        ):
            r = lookup[(dataset, name)]
            text.append(
                f"|{dataset.split('_')[0]}|{name}|{r['tp']}/{r['fp']}/{r['fn']}|{r['ap50']:.4f}|{r['recall']:.4f}|"
            )
    text += [
        "",
        "检测宽度、尺度、步长、hit门限及外部聚合分别改变单项；模型权重保持一致。V3_gate_only保留外部0分门限但不重复NMS，以区分过滤和聚合；V4已有内部融合0分过滤、V5滑窗hit=0，不能把其框数变化解释为统一外部阈值效应。主视频输入宽640，因此V5限宽在这些视频中不触发；限宽影响主要看原尺寸图片消融。50图计时与探针环境不作实时最终证据，可靠性能在下一节同源视频三轮中比较。",
        "",
        "## 实验四：正式真实视频与性能",
        "",
        "5类场景首轮20段输出；街景及室内单人三轮合计36次；另有四线程街景三轮12次，以及frontalface_alt+V4联合5次。全为同源约5秒片段，不重跑此前全部9374帧。每段MP4均逐帧解码校验数量，并保存哈希。",
        "",
        "### 无人物负片段的逐帧误检",
        "",
        "|配置|出现person输出的帧/总帧|误报帧比例|person框累计数|",
        "|---|---:|---:|---:|",
    ]
    for v in videos:
        if v["source"] == "negative" and v["repeat"] == 1:
            text.append(
                f"|{v['variant']}|{v['frames_with_output']}/{v['frames']}|{v['frames_with_output'] / v['frames']:.4f}|{v['detections_by_class'].get('person', 0)}|"
            )
    text += [
        "",
        "负片段沿用此前确认的无人物素材。恒定误检也可能具有很低的闪烁代理，因此框稳定不等于检测正确。",
        "",
        "|线程/场景/档位|轮次|端到端FPS|检测P50/P95 ms|处理P50/P95 ms|",
        "|---|---:|---:|---:|---:|",
    ]
    for v in videos + four:
        if v["source"] != "shibuya" or v.get("status", "complete") != "complete":
            continue
        d = v["timing"]["detection"]
        p = v["timing"]["processing"]
        text.append(
            f"|{v.get('threads', 1)}/shibuya/{v['variant']}|{v['repeat']}|{v['throughput_fps']:.2f}|{d['p50_ms']:.2f}/{d['p95_ms']:.2f}|{p['p50_ms']:.2f}/{p['p95_ms']:.2f}|"
        )
    text += [
        "",
        "端到端包括读取、处理、渲染/编码、JSONL回调；不含启动/关闭。不等于传感器到屏幕延迟。每轮线程、输入和输出方式固定；四线程复测在图像实验结束后独立运行。CPU见cpu.json，软件版本见environment.json和各run.json。",
        "",
        "### 联合检测实测（四线程 frontalface_alt + V4）",
        "",
        "|场景|状态|实际吞吐FPS|类别检测框累计数（非目标人数）|",
        "|---|---|---:|---|",
    ]
    for v in joint:
        text.append(
            f"|{v['source']}|{v.get('status')}|{v['throughput_fps']:.2f}|{v.get('detections_by_class')}|"
        )
    text += [
        "",
        "联合仅作为候选复核，不修改人脸或行人默认。无人物负样本中的任何person输出即为误检；其他片段没有逐帧GT，不编造TP/FP/FN。视频中的漏检、定位及闪烁还结合contact sheet、逐帧框和adjacent_unmatched_box_ratio代理检查；代理受真实运动及出入画影响，不能代替带GT的跟踪评价。定性观察及限制见 VIDEO_REVIEW.md。",
        "",
        "## 历史复现差异与数据规范",
        "",
        "详细对照见 REPRODUCTION_REPORT.md；数据来源/划分/哈希/坐标/匹配/窗口协议见 DATA_PROTOCOL.md 和datasets/、INRIA_DOWNLOAD.json。组员历史数据与本轮结果始终分开。未重训、引入深度模型、修改生产默认或架构，也未执行commit/push/merge。",
        "",
        "## 交付索引",
        "",
        "- MODEL_AUDIT.md / RESOURCE_MANIFEST.json：资源路径、逐文件哈希和全部模型字段。\n- experiment_results.csv / results/ / predictions/：完整指标与逐图原始分数、候选、计时。\n- ABLATIONS.md / calibration_bootstrap.json / stage2_contributions.json：消融与定位、精排证据。\n- charts/ / cases/ / videos/ / videos_t4/ / video_contact_sheet.jpg：图表、案例和真实输出。\n- commands.jsonl / commands/ / *.log / REPRODUCE.md / scripts/：命令、原始日志与脚本快照。\n- VERIFICATION.json / checks.log：最终针对性检查结果。",
        "",
    ]
    (run / "REPORT.md").write_text("\n".join(text), "utf-8")
    commands = """# 复现命令

在仓库根目录使用已锁定的.venv，创建新的run目录（避免把旧缓存误当重跑结果）。没有安装/升级依赖、重新训练或改动生产配置。Git基线HEAD为103e7b551edc83dfe6fb2a2a8773db8319fdf1ba，保留上一轮未提交诊断文件。

```powershell
.venv/Scripts/python.exe scripts/validate_pedestrian_resources.py --run data/processed/pedestrian_model_validation/NEW_RUN
.venv/Scripts/python.exe scripts/fetch_inria_validation.py --run data/processed/pedestrian_model_validation/NEW_RUN
.venv/Scripts/python.exe scripts/run_pedestrian_model_validation.py --run data/processed/pedestrian_model_validation/NEW_RUN
.venv/Scripts/python.exe scripts/finish_pedestrian_validation.py --run data/processed/pedestrian_model_validation/NEW_RUN
```

联网仅用于固定INRIA子集；fetch脚本验证成员CRC和SHA256并复用已校验下载。该镜像HTTP及无发布者摘要的真实性限制见DATA_PROTOCOL。模型目录仍使用恢复到data/processed/pedestrian_models的真实原始NPZ。

主编排顺序运行正式视频、VOC/INRIA正式图像、显式1e-9像素诊断容差图像、标准窗口、固定消融、四线程三轮街景及联合复核，最后生成报告。每阶段独立日志与commands.jsonl保存实际完整argv和退出码；单独阶段也可用validate_pedestrian_models.py --phase voc/inria/windows/ablation复跑。容差实验必须显式加--diagnostic-tolerance；无此参数即保留正式校验。视频脚本调用cv_object_detection.system.main正式入口，输入与每档实际模型哈希写入run.json。

原始视频复用data/processed/algorithm_diagnosis/20261202_diagnosis_01/videos/inputs，来自此前e2e_validation素材；无需重新下载。numpy/OpenCV版本由pyproject.toml和锁定环境记录。绘图只复用上一轮plot_dependencies，未更新生产依赖；图表不参与指标计算。

初次VOC因正式浮点边界异常中止的日志单独保留voc_initial_failure.log；后续正式评价逐张记录失败以便继续审计，绝不自动切换检测器。最初下载502重试后已完整校验，无坏文件替代。

针对性测试：见checks.log中的真实命令和结果。Windows默认pytest临时路径曾不可写，改用仓库.tmp下全新basetemp后通过；未因这个环境问题改变测试断言。没有重复运行此前大规模工程测试。
"""
    (run / "REPRODUCE.md").write_text(commands, "utf-8")
    print("Generated REPORT.md, acceptance decisions and reproducible commands.")


if __name__ == "__main__":
    main()
