"""Summarize retained predictions and fixed-config results without choosing new settings."""

from __future__ import annotations

# ruff: noqa: E501 -- Report prose and Markdown tables retain readable source paragraphs.
import csv
import hashlib
import json
import sys

import validation_inria_run as v

HISTORY = {
    "V0": 3.46,
    "V0_Daimler": 24.68,
    "V1a": 3.88,
    "V1b": 66.31,
    "V1c": 66.70,
    "V2b": 67.24,
    "V2c": 60.02,
    "V2d": 71.33,
}


def boundary_audit():
    index = json.loads((v.OUT / "IMAGE_INDEX.json").read_text(encoding="utf-8"))
    dimensions = {r["image_id"]: (r["width"], r["height"]) for r in index}
    report = {}
    for path in (v.OUT / "predictions").glob("*.jsonl"):
        if path.name.startswith("VOC_"):
            continue
        count = total = 0
        maximum = 0.0
        examples = []
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            width, height = dimensions[row["image_id"]]
            for detection in row["detections"]:
                x1, y1, x2, y2 = detection["bbox"]
                total += 1
                overshoot = max(0.0, -x1, -y1, x2 - width, y2 - height)
                if overshoot:
                    count += 1
                    maximum = max(maximum, overshoot)
                    if len(examples) < 20:
                        examples.append(
                            {
                                "image_id": row["image_id"],
                                "bbox": detection["bbox"],
                                "image_dimensions": [width, height],
                                "overshoot_px": overshoot,
                            }
                        )
        report[path.stem] = {
            "detections": total,
            "out_of_bounds_count": count,
            "maximum_overshoot_px": maximum,
            "examples_original_values": examples,
            "correction_applied": False,
        }
    v.save(v.OUT / "results/BOUNDARY_AUDIT.json", report)
    return report


def fixed_visual_cases():
    index = json.loads((v.OUT / "IMAGE_INDEX.json").read_text(encoding="utf-8"))

    def rank(row):
        return hashlib.sha256(("20261203:case:" + row["image_id"]).encode()).hexdigest()

    chosen = sorted((r for r in index if r["positive"]), key=rank)[:6]
    chosen += sorted((r for r in index if not r["positive"]), key=rank)[:2]
    predictions = {}
    for name in ("V0", "V1b", "V2d"):
        predictions[name] = {
            r["image_id"]: r["detections"]
            for r in (
                json.loads(line)
                for line in (v.OUT / "predictions" / f"{name}.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            )
        }
    directory = v.OUT / "cases"
    directory.mkdir(exist_ok=True)
    case_manifest = []
    for i, row in enumerate(chosen):
        image = v.read_inria_image(v.ROOT / row["image_path"])
        panels = []
        for name in ("V0", "V1b", "V2d"):
            canvas = image.copy()
            for box in row["gt_boxes"]:
                x1, y1, x2, y2 = map(round, box)
                v.cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), (255, 210, 0), 2)
            for detection in predictions[name][row["image_id"]]:
                if detection["score"] < 0:
                    continue
                x1, y1, x2, y2 = map(round, detection["bbox"])
                v.cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), (0, 230, 50), 2)
            scale = min(400 / canvas.shape[1], 280 / canvas.shape[0])
            resized = v.cv2.resize(
                canvas, (round(canvas.shape[1] * scale), round(canvas.shape[0] * scale))
            )
            panel = v.np.zeros((310, 400, 3), dtype=v.np.uint8)
            panel[30 : 30 + resized.shape[0], : resized.shape[1]] = resized
            v.cv2.putText(
                panel,
                name + " GT:cyan pred:green score>=0",
                (5, 20),
                v.cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )
            panels.append(panel)
        target = directory / f"fixed_case_{i:02d}.jpg"
        v.cv2.imwrite(str(target), v.np.hstack(panels))
        case_manifest.append(
            {
                **row,
                "comparison": target.relative_to(v.OUT).as_posix(),
                "selection": "fixed hash rank, 6 positive + 2 negative, independent of predictions",
            }
        )
    v.save(v.OUT / "cases/CASE_MANIFEST.json", case_manifest)


def main():
    boundary = boundary_audit()
    fixed_visual_cases()
    rows = list(csv.DictReader((v.OUT / "experiment_results.csv").open(encoding="utf-8-sig")))
    results = {
        r["name"]: json.loads((v.OUT / "results" / f"{r['name']}.json").read_text(encoding="utf-8"))
        for r in rows
    }
    voc = json.loads((v.OUT / "results/VOC_CROSS_DATASET.json").read_text(encoding="utf-8"))
    localization = {}
    for name in results:
        data = json.loads(
            (v.OUT / "results" / f"{name}_localization.json").read_text(encoding="utf-8")
        )
        iou = v.np.array([d["best_output_iou_at_score0"] for d in data])
        localization[name] = {
            "n_gt": len(iou),
            "best_iou_mean": float(iou.mean()),
            "best_iou_quantiles": v.np.quantile(iou, [0, 0.25, 0.5, 0.75, 1]).tolist(),
            "gt_with_any_iou_ge05": int((iou >= 0.5).sum()),
        }
    v.save(v.OUT / "results/LOCALIZATION_SUMMARY.json", localization)
    lines = [
        "# INRIA 固定配置原始实验复现",
        "",
        "本轮只运行 OpenCV 内置 Default / Daimler 权重及预先指定 V0/V1/V2 配置；未训练、加载或测试 V3/V4/V5。生产默认与生产代码没有修改。",
        "",
        "## 数据、来源与运行",
        "",
        "完整 Test：288 正图、453 负图，共 741 图和 589 个 GT；另有 1126 个标准裁剪正窗口交给独立窗口诊断任务。"
        "从 [OpenIMAJ 公开镜像](http://datasets.openimaj.org/INRIAPerson.zip) 按 ZIP 成员补齐，"
        "复用既有已校验子集；2155 个文件均核对 ZIP CRC32 并记录 SHA256，清单见 DATA_MANIFEST.json。"
        "HTTP 镜像及无发布者校验和是来源验证边界。原数据来自 INRIA Person；镜像没有独立核实的再分发许可，未上传数据。",
        "原始数据网站为 https://pascal.inrialpes.fr/data/human/，本轮Web工具无法访问。"
        "完整ZIP中央目录10596成员没有README/license/licence/COPYING文件；"
        "许可状态明确记为unknown，研究使用及再分发限制仍待核实，不能视为开放许可或自由分发（LICENSE_AUDIT.json）。",
        "",
        "检测入口 scripts/validation_inria_run.py 复用现有适配器和评价模块，2 个 OpenCV 线程、BLAS/OMP=1，逐图读取，"
        "不把全分辨率 Test 集缓存进内存。当前耗时仅为并行负载下探索数据；正式性能由主 Agent 另测。环境及命令见 environment.json。",
        "V1a/V1b及geometry派生版本的耗时字段沿用同一raw候选生成耗时，未计离线变换/NMS，"
        "不能据此比较这些版本的运行性能；正式性能必须实际运行相应冻结检测器。",
        "",
        "## 全量 Test 指标",
        "",
        "AP 使用连续全点精度包络、IoU>=0.5、一对一匹配；MR^-2 在 FPPI=10^-2 到 10^0 的9个对数等距参考点求漏检率几何均值。"
        "这是仓库固定评价口径，没有使用原官方 INRIA/Dollár evaluator 的完整忽略区/尺寸过滤，不能直接宣称严格论文成绩复现。",
        "",
        "|配置|历史AP%|本轮AP%|差值pp|MR^-2%|P@0%|R@0%|FPPI@0|最佳F1%|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        name = row["name"]
        history = HISTORY.get(name)
        lines.append(
            f"|{name}|{history if history is not None else '—'}|{float(row['ap50']) * 100:.2f}|"
            f"{float(row['ap50']) * 100 - history if history is not None else float('nan'):.2f}|"
            f"{float(row['mr_minus2']) * 100:.2f}|{float(row['precision0']) * 100:.2f}|"
            f"{float(row['recall0']) * 100:.2f}|{float(row['fppi0']):.3f}|{float(row['best_f1']) * 100:.2f}|"
        )
    lines += [
        "",
        "V0 / Daimler / 官方无参对照采用生成门限0和OpenCV内部groupThreshold=2，默认工作点保留全部输出。"
        "V1a/b/c/V2候选生成门限=-0.8，默认评价工作点=0；AP扫描已保留候选分数，不把低于生成门限的窗口视作已观测。"
        "最佳F1及其阈值是Test集的描述性最优工作点，不是独立选择的部署门限。",
        "",
        "## 边框标定专项",
        "",
        "只读使用收到的历史 train_box_calibration.npz：左右0.2095、顶0.0797、底0.1252，989匹配对。"
        "文件与收到的 processed.zip 成员逐字节一致，身份记录见 RECEIVED_CALIBRATION_IDENTITY.json。"
        "当前源码只用614张Train正图、hit=0、group=0、WBC、IoU>=0.30匹配，取边距中位数、水平对称并四舍五入。"
        "原始Train图像和该次执行日志没有保存在当前本地数据中；本轮未重算Train标定，不能验证原生成过程确曾遵守这一划分。",
        "",
        "先对完全相同的 V1a NMS 后框按固定比例变换，保持框数量、分数与排序不变（geometry_after_nms_*），"
        "再用相同OpenCV原始候选，在标定和裁剪后执行NMS得到完整V1b。raw_v1a.jsonl还保存裁剪前raw_bbox，"
        "避免边缘框先裁剪再收缩改变原实验顺序；在12张固定正图上，此缓存变换得到的完整V1b与真实适配器逐值完全相同。",
        "",
        "|配置|AP%|MR^-2%|GT的最佳框IoU均值@0|存在IoU>=0.5框的GT数@0|",
        "|---|---:|---:|---:|---:|",
    ]
    for name in (
        "V1a",
        "geometry_after_nms_historical",
        "geometry_after_nms_existing_npz",
        "V1b_historical",
        "V1b",
    ):
        r = results[name]
        loc = localization[name]
        lines.append(
            f"|{name}|{r['ap_50'] * 100:.2f}|{r['log_avg_miss_rate'] * 100:.2f}|{loc['best_iou_mean']:.3f}|{loc['gt_with_any_iou_ge05']}/589|"
        )
    gain = (results["V1b"]["ap_50"] - results["V1a"]["ap_50"]) * 100
    geometry_gain = (
        results["geometry_after_nms_historical"]["ap_50"] - results["V1a"]["ap_50"]
    ) * 100
    lines += [
        "",
        f"完整标定流程AP增量 {gain:.2f}pp；仅移动同一组NMS后框的AP增量 {geometry_gain:.2f}pp。"
        "后一对照没有改变分类器、候选搜索或分数，所以它直接隔离定位几何影响。"
        "表中每个GT最佳IoU属于覆盖诊断，可以由同一预测覆盖多个GT；它不等于评价的一对一Recall。",
        "",
        "## 冻结配置与历史实验规范",
        "",
        "FROZEN_CONFIGS.json记录所有参数。V1a为stride/padding=(8,8)、scale=1.05、hit=-0.8、group=0、Greedy NMS IoU=.45；"
        "V1b仅加入标定；V1c改为6%反射填充、scale=1.03和WBC；V2b/c/d分别为外部平方根Gamma、LAB-CLAHE(2,8x8)、Gaussian(3x3,sigma0)。"
        "V2a与V1c完全等价，不重复扫描。官方无参cv2.HOGDescriptor()对照采用gammaCorrection=True，实际替换的是无参描述符。",
        "",
        "原 evaluate_pedestrian_experiments.py 用Test AP在V2内选择best_pre_mode，再传入后续版本。"
        "这与历史文档“测试集不参与调参”的绝对表述不一致；本轮只复现预先固定配置，没有依据本轮Test结果追加调参。"
        "这些指标可检查历史现象，不是独立泛化证明。",
        "",
        "## 冻结 VOC val 跨数据集复核",
        "",
        "使用上一轮 DATA_MANIFEST.json 中已冻结的250张stage B VOC val图；保留difficult忽略规则与截断目标，未重新选图或调参。",
        "",
        "|配置|AP% (全部生成分数)|P@0%|R@0%|FPPI@0|截断GT召回%|小于128px GT召回%|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in voc.items():
        a = r["all_generated_scores"]
        d = r["default_score0"]
        s = r["subsets_score0"]
        lines.append(
            f"|{name}|{a['ap50'] * 100:.2f}|{d['precision'] * 100:.2f}|{d['recall'] * 100:.2f}|{d['fppi']:.3f}|{s['truncated']['recall'] * 100:.2f}|{s['small_lt128']['recall'] * 100:.2f}|"
        )
    lines += [
        "",
        "VOC包含坐姿、非直立、局部身体与大量小目标；框标定可能改善部分完整人体的定位，但没有改变HOG分类能力、最小搜索尺度或人体姿态适用范围。"
        "本轮没有把VOC pose=Unspecified虚构为坐姿标签，因此不报告可靠的坐姿子集指标。",
        "",
        "## 复现命令与保留产物",
        "",
        "```powershell",
        ".venv/Scripts/python.exe scripts/validation_inria_data.py",
        ".venv/Scripts/python.exe scripts/validation_inria_run.py",
        ".venv/Scripts/python.exe scripts/validation_inria_voc.py",
        ".venv/Scripts/python.exe scripts/validation_inria_report.py",
        "```",
        "",
        "原始预测predictions/、指标及完整曲线results/、日志data_prepare.log/experiments.log/voc.log、"
        "逐文件来源哈希DATA_MANIFEST.json与固定VOC清单已保留。生产模块建议和评价协议边界见主报告与独立诊断报告。",
    ]
    lines += [
        "",
        "## 预测边界浮点检查",
        "",
        "离线审查保留预测框，未静默夹紧或修改指标。BOUNDARY_AUDIT.json保留越界原始值、尺寸与误差。",
        *[
            f"- {name}: {entry['out_of_bounds_count']}/{entry['detections']}框越界，"
            f"最大{entry['maximum_overshoot_px']:.3g}px。"
            for name, entry in boundary.items()
        ],
    ]
    (v.OUT / "INRIA_REPRODUCTION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_root = (
        v.ROOT / "data/processed/algorithm_diagnosis/20261202_diagnosis_01/plot_dependencies"
    )
    sys.path.append(str(plot_root))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["V0", "V0_Daimler", "V1a", "V1b", "V1c", "V2b", "V2c", "V2d", "V0_official_gamma_true"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].bar(range(len(names)), [results[n]["ap_50"] * 100 for n in names])
    axes[0].set_ylabel("AP@0.5 (%)")
    axes[0].set_xticks(range(len(names)), names, rotation=65, ha="right")
    for name in ["V0", "V1a", "geometry_after_nms_historical", "V1b", "V2d"]:
        r = results[name]
        axes[1].plot(r["pr_recalls"], r["pr_precisions"], label=name)
        axes[2].semilogx(r["fppi_curve"], r["miss_rate_curve"], label=name)
    axes[1].set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    axes[1].legend(fontsize=6)
    axes[2].set(xlabel="FPPI", ylabel="Miss rate", xlim=(0.001, 10), ylim=(0, 1))
    axes[2].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(v.OUT / "INRIA_COMPARISON.png", dpi=160)
    fig.savefig(v.OUT / "INRIA_COMPARISON.svg")
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(7, 4))
    for name in ("V1a", "geometry_after_nms_historical", "V1b", "V2d"):
        rows = json.loads(
            (v.OUT / "results" / f"{name}_localization.json").read_text(encoding="utf-8")
        )
        values = v.np.sort([r["best_output_iou_at_score0"] for r in rows])
        axis.step(values, v.np.arange(1, len(values) + 1) / len(values), label=name)
    axis.axvline(0.5, color="black", linestyle=":", linewidth=1)
    axis.set(
        xlabel="Best output-box IoU per GT (score >= 0)",
        ylabel="Cumulative GT fraction",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend(fontsize=8)
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(v.OUT / "LOCALIZATION_IOU_CDF.png", dpi=160)
    fig.savefig(v.OUT / "LOCALIZATION_IOU_CDF.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
