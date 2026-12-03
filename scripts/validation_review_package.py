"""Assemble a portable review package from completed, frozen experimental evidence."""
# ruff: noqa: E501 -- Markdown report prose.

import csv
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data/processed/algorithm_validation/20261203_validation_01"
PACKAGE = RUN / "review_package"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def csv_write(path, rows):
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def copy(source):
    target = PACKAGE / source.relative_to(RUN)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def main():
    # Derive DET from the saved ROC arrays; this performs no model inference.
    from validation_ped_diag_figures import np, plt

    diagnosis = RUN / "pedestrian_diagnosis"
    with np.load(diagnosis / "window_scores_and_locations.npz") as scores:
        figure, axis = plt.subplots(figsize=(6, 4))
        for name in ("gamma_False", "gamma_True"):
            axis.semilogx(scores[name + "_roc_fpr"], 1 - scores[name + "_roc_tpr"], label=name)
        axis.set(
            xlim=(2e-6, 1),
            ylim=(0, 1),
            xlabel="False positives per window (FPPW)",
            ylabel="Miss rate",
            title="INRIA sampled window DET (500,000 negatives)",
        )
        axis.legend()
        axis.grid(True)
        figure.tight_layout()
        figure.savefig(diagnosis / "charts/window_det.png", dpi=160)
        plt.close(figure)
    PACKAGE.mkdir(parents=True, exist_ok=True)
    folders = ["face_e2e", "pedestrian_inria", "pedestrian_diagnosis"]
    for folder in folders:
        base = RUN / folder
        # Compact numerical evidence; exclude raw per-frame predictions and datasets.
        for path in base.glob("*"):
            if path.is_file() and path.suffix in {".json", ".csv", ".md", ".png", ".svg", ".txt"}:
                copy(path)
        for name in ("charts", "cases", "results", "stages"):
            directory = base / name
            for path in directory.rglob("*") if directory.exists() else []:
                if path.is_file() and path.suffix in {".json", ".png", ".jpg", ".svg", ".csv"}:
                    copy(path)
        report = next(base.glob("*REPORT.md"))
        text = report.read_text(encoding="utf-8")
        text = re.sub(
            r"\]\((?!https?://|#)([^)]+)\)",
            lambda m, folder=folder: f"]({folder}/{m.group(1)})",
            text,
        )
        write(PACKAGE / report.name, text)
        write(RUN / report.name, text)
    for path in (RUN / "face_e2e/review").glob("gt_*.jpg"):
        copy(path)
    # Fixed representative scenes: clear face, new side/cropped faces, hard background;
    # all pedestrian scenes include remaining background/part-body errors.
    selections = []
    for name in (
        "single_face_640",
        "interview_new2_640",
        "building_negative_640",
        "lifts_negative_640",
    ):
        path = RUN / "face_e2e/comparisons" / f"{name}_A0_A1.mp4"
        if not path.is_file():
            raise FileNotFoundError(path)
        copy(path)
        selections.append(
            {
                "path": str(path.relative_to(RUN)),
                "reason": "Preselected scene coverage; includes side/cropped faces and background errors",
            }
        )
    for path in sorted((RUN / "pedestrian_diagnosis/videos_workpoint0").glob("*_comparison.mp4")):
        copy(path)
        selections.append(
            {
                "path": str(path.relative_to(RUN)),
                "reason": "All three standing/walking scenes; single original source, no reliable video GT",
            }
        )
    for path in (RUN / "performance/formal").glob("*"):
        if path.is_file() and path.suffix in {".json", ".csv"}:
            copy(path)
    for name in (
        "RUN_MANIFEST.json",
        "FINAL_VERIFICATION.json",
        "REPRODUCE.md",
        "PREPARATION_LOG.md",
    ):
        copy(RUN / name)
    for name in ("tests_final.log", "ruff_final.log"):
        copy(RUN / name)
    runtime = PACKAGE / "runtime"
    runtime.mkdir(exist_ok=True)
    for name in ("pyproject.toml", "requirements-dev.lock"):
        shutil.copy2(ROOT / name, runtime / name)
    rows = []
    for folder in folders:
        path = RUN / folder / "experiment_results.csv"
        if path.exists():
            for row in csv.DictReader(path.open(encoding="utf-8-sig")):
                rows.append({"experiment_group": folder, **row})
    csv_write(PACKAGE / "accuracy_all_configs.csv", rows)
    shutil.copy2(PACKAGE / "accuracy_all_configs.csv", RUN / "experiment_results.csv")
    perf = load(RUN / "performance/formal/results.json")
    csv_write(
        PACKAGE / "performance_three_rounds.csv",
        [
            {
                "id": r["id"],
                "round": r["repeat"],
                "width": r["size"][0],
                "height": r["size"][1],
                "mean_ms": r["detection"]["mean_ms"],
                "p50_ms": r["detection"]["p50_ms"],
                "p95_ms": r["detection"]["p95_ms"],
                "detection_fps": r["detection"]["fps"],
                "loop_fps": r["loop_fps"],
                "source_fps": r["source_fps"],
                "pipeline_total_p95_ms": r["pipeline_frame_total"]["p95_ms"],
                "cpu_machine_percent": r["cpu_machine_percent"],
                "observed_peak_rss_bytes": r["rss_observed_peak_bytes"],
                "opencv_threads": r["opencv_threads"],
                "observed_os_threads_peak": r["os_threads_observed_peak"],
                "status": r["interference"]["status"],
            }
            for r in perf
        ],
    )
    history = {
        "V0": 3.46,
        "V0_Daimler": 24.68,
        "V1a": 3.88,
        "V1b": 66.31,
        "V1c": 66.70,
        "V2b": 67.24,
        "V2c": 60.02,
        "V2d": 71.33,
    }
    comparisons = []
    for name, previous in history.items():
        result = load(RUN / "pedestrian_inria/results" / f"{name}.json")
        comparisons.append(
            {
                "name": name,
                "history_ap_percent": previous,
                "current_ap_percent": result["ap_50"] * 100,
                "difference_percentage_points": result["ap_50"] * 100 - previous,
                "current_mr_percent": result["log_avg_miss_rate"] * 100,
                "history_source": "hycdocs/03 and 05; fixed configurations, not independent tuning",
            }
        )
    csv_write(PACKAGE / "historical_comparison.csv", comparisons)
    sources = list((ROOT / "scripts").glob("validation_*.py")) + [
        ROOT / "tests/unit/test_algorithm_validation.py",
        ROOT / "tests/unit/test_validation_face.py",
    ]
    file_rows = []
    for source in sources:
        target = PACKAGE / "source" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        file_rows.append(
            {
                "path": source.relative_to(ROOT).as_posix(),
                "change": "added in this run",
                "sha256": sha(source),
            }
        )
    csv_write(PACKAGE / "SOURCE_CHANGES.csv", file_rows)
    write(
        PACKAGE / "SOURCE_CHANGES.md",
        "# 本轮源码变更\n\n仅新增以下实验入口与测试。生产文件哈希核验见 FINAL_VERIFICATION.json；既有.gitignore、diagnosis及另一模型任务文件不归入本轮。未提交或推送。\n\n"
        + "\n".join(f"- [{r['path']}](source/{r['path']})" for r in file_rows)
        + "\n",
    )
    index = []
    for path in RUN.rglob("*"):
        relative = path.relative_to(RUN)
        if (
            not path.is_file()
            or relative.parts[0] in {"review_package", "tmp", "script_snapshot"}
            or path.suffix == ".zip"
        ):
            continue
        index.append(
            {
                "original_artifact": relative.as_posix(),
                "bytes": path.stat().st_size,
                "included": (PACKAGE / relative).is_file(),
            }
        )
    csv_write(PACKAGE / "ORIGINAL_ARTIFACT_INDEX.csv", index)
    write(PACKAGE / "VISUAL_SELECTION.json", json.dumps(selections, ensure_ascii=False, indent=2))
    write(
        PACKAGE / "README.md",
        "# REVIEW_PACKAGE\n\n先读 [REVIEW_SUMMARY.md](REVIEW_SUMMARY.md)，再读四份完整报告。\n\n原始产物索引是相对本轮产物目录的路径，未收录的大视频/逐帧预测需从原始目录取得；不是ZIP内缺失附件。数值JSON、配置、来源、标定、协议审核、图表、失败和困难案例、7段同步对比视频已选入。源数据和第三方媒体的原许可仍适用；INRIA许可尚未完整核实，不附原始数据集或授予再分发权。\n\n性能口径：纯检测来自16固定帧、3预热；主循环包含采集/处理/渲染/编码/JSONL，播放FPS为编码元数据。P95和源帧预算须同时考察。正常后台应用仍存在，无固定频率或物理独占保证。\n\n本包中的脚本是审查快照；实际复现从原仓库根目录执行 REPRODUCE.md，不直接从ZIP内source目录执行。\n",
    )
    shutil.copy2(
        ROOT / "data/processed/pedestrian_models/train_box_calibration.npz",
        PACKAGE / "pedestrian_inria/train_box_calibration.npz",
    )
    copy(RUN / "pedestrian_diagnosis/window_scores_and_locations.npz")
    write(
        PACKAGE / "CALIBRATION_METHOD.md",
        """# 标定参数及证据边界

收到的历史NPZ与原归档逐字节一致，SHA256见 pedestrian_inria/RECEIVED_CALIBRATION_IDENTITY.json。
四侧收缩比例为左/右0.2095、上0.0797、下0.1252；文件记录989匹配对。
现有项目脚本 scripts/train_inria_hog_svm.py 的 calibrate_box_margins_on_train 只读取Train正图及标注：
Default HOG，stride8、padding8、scale1.05、hit0、group0、WBC0.45；
每个GT选择最大IoU预测，要求IoU>=0.30，分别计算(gt左-预测左)/预测宽、
(预测右-gt右)/预测宽、(gt上-预测上)/预测高、(预测下-gt下)/预测高。
四组比例取中位数并clip到[0,0.30]，左右中位数求对称均值，再保留4位小数，保存float32。
文档声称614张Train图和989匹配对，与NPZ一致。该流程没有要求Test标注参与标定。

本轮未执行上述标定或SVM训练，没有取得原始逐对统计、完整Train图或原执行日志。
因此可以确认收到文件身份及方法一致性，不能独立证实其历史统计执行过程；不能称本轮重新标定。
本轮另用文档固定比例，保持候选/分数不变，隔离几何变换；见 GEOMETRY_ISOLATION_VERIFIED.json。
""",
    )
    summary_reports()
    print("Evidence copied; write REPORT.md and REVIEW_SUMMARY.md before final ZIP.")


def summary_reports():
    face = load(RUN / "face_e2e/accuracy_results.json")
    primary = [r for r in face if r.get("scope") == "primary_local_labelled_100_frames"]
    performance = load(RUN / "performance/formal/summary.json")
    header = """# 本轮综合报告与独立审查摘要

## 结论与验收决策

**暂不建议将Alt无条件正式验收为默认模型。** 固定参数结果支持其作为优先候选；
135张实际审核纯负图FP由30降到3，但独立窗户/建筑负视频FP由37升到124，
有误检帧35升到100，误检时间并集1.46升到4.17秒；优势不是跨背景一致。
100主标注帧、132GT来自3条原源，其中单人两时段同源；助手目视标注且存在忽略区，
不是外部权威benchmark。弱光/显著照明变化可靠标注和摄像头验收仍BLOCKED。
证据：[人脸完整报告](FACE_E2E_REPORT.md)、[逐场景精度](face_e2e/accuracy_results.json)、
[负图](face_e2e/negative_image_results.json)、[负视频](face_e2e/negative_video_results.json)、
[变差的同步负例](face_e2e/comparisons/lifts_negative_640_A0_A1.mp4)。

|人脸|主标注TP/FP/FN|Precision|Recall|F1|匹配IoU均值|
|---|---:|---:|---:|---:|---:|
"""
    for r in primary:
        header += f"|{r['mode']}|{r['tp']}/{r['fp']}/{r['fn']}|{r['precision']:.2%}|{r['recall']:.2%}|{r['f1']:.2%}|{r['matched_iou_mean']:.3f}|\n"
    header += """
## 行人：已确认事实与实验推断

**已确认：V0分类器不是完全失效。** 1126正窗+453图500000相关负窗，gammaFalse
ROC AUC0.997397，FPPW=1e-4时检出85.70%；官方gammaTrue为0.998013、87.66%。
dot(HOG,w)+b与OpenCV接口最大误差2.61e-7，未发现权重顺序或偏置符号错误。
仍有姿态拒绝和背景尾部误检；相邻/跨尺度窗口相关，50个FP预算不等于50万独立观测。
证据：[分类数据](pedestrian_diagnosis/window_summary.json)、[ROC](pedestrian_diagnosis/charts/window_roc.png)、
[DET](pedestrian_diagnosis/charts/window_det.png)、[分数分布](pedestrian_diagnosis/charts/window_score_distribution.png)。

**已确认：V1b大幅提升主要来自几何修正。** 完整741图589GT，V1a AP3.88%；同候选同分数、
先NMS后仅收紧框为65.67%；先标定后NMS完整V1b为66.44%。没有更换分类器。
100正图228GT诊断中，原始/标定后NMS候选覆盖108/203；仍有3个几何不足、16个候选分类拒绝、
6个NMS损失、32个0工作点拒绝。候选覆盖不是一对一TP。
证据：[完整复现报告](INRIA_REPRODUCTION_REPORT.md)、[几何隔离核验](pedestrian_inria/results/GEOMETRY_ISOLATION_VERIFIED.json)、
[IoU分布](pedestrian_inria/LOCALIZATION_IOU_CDF.png)、[阶段统计](pedestrian_diagnosis/stages/stage_summary.json)、
[含背景和腿部误检的GT/原框/标定框案例](pedestrian_diagnosis/stages/cases/crop001533_gt_raw_cal.jpg)。

**标定来源部分可核实，原始统计过程尚未独立验证。** NPZ与收到归档一致，记录989匹配对；
代码/文档说明614张Train统计，四侧20.95%/20.95%/7.97%/12.52%。本轮未取得完整Train原图、逐对统计或原执行日志，
没有重新标定，更没有训练SVM。见 [标定方法及边界](CALIBRATION_METHOD.md)、
[来源记录](pedestrian_inria/calibration_provenance.json)。

**跨数据集差距很大；Gaussian的可迁移收益尚未被隔离验证。** INRIA→固定VOC250图，
V0 AP3.46%→0.24%，V1b66.44%→5.22%，V2d71.33%→8.41%（约差3.22/61.21/62.92个百分点）。
VOC包含坐姿、截断、局部身体和不同尺寸/标注分布；这是有案例和分层结果支持的解释，未隔离各因素的因果贡献。
INRIA上V1c→V2d只改变Gaussian，AP66.70%→71.33%；VOC只比较V1b/V2d，亦改变填充、尺度和聚合，
不能将VOC增加归因于Gaussian。见 [跨集原始统计](pedestrian_inria/results/VOC_CROSS_DATASET.json)。

**历史结果大部分复现。** V0、Daimler、V1a、V1c、V2b、V2c、V2d的AP复现至文档两位小数；
V1b66.44%比历史66.31%高0.13个百分点，未强行改参数使其吻合。全部逐项比较见
[历史对照CSV](historical_comparison.csv)。原脚本按Test AP选V2预处理，历史“绝不在Test调参”的表述不受源码支持；
本轮仅复现预固定配置，不把最高结果或最佳F1工作点称为独立泛化/已冻结部署门限。

**发现两类实现/评价问题。** WBC浮点越界触发严格结果校验；实验仅记录后夹紧<=1e-6px，生产未改。
历史FPPW并列负分阈值可超误检预算。INRIA与VOC拥挤匹配规则不同，但本轮V0/V1a/V1b/V2d
离线复算未造成指标差异，因此不能解释大幅提升。半开坐标、IoU、重复框、全局排序、AP和MR9点手算案例通过。
见 [独立审核](pedestrian_diagnosis/evaluation_audit.json)、[真实预测协议复算](pedestrian_diagnosis/full_test_evaluation_protocol_audit.json)、
[边界原值审核](pedestrian_inria/results/BOUNDARY_AUDIT.json)。这是仓库协议复现，不是严格论文评测器复现。

## 准确性与实时性

完整Pipeline：31个人脸运行均完整、A0/A1同帧序列，Alt连续65秒1950帧；3段行人视频9次完整运行，
但仅一条原始行人视频源，缺GT，不能给目标级连续检出率或正式视频精度。完整核验见
[FINAL_VERIFICATION.json](FINAL_VERIFICATION.json)及两份专项报告。

性能固定15个场景配置组合，每组三轮、4 OpenCV线程/BLAS1，纯检测16固定帧+3预热，Pipeline前100帧。
45轮中4轮（四个街景720p/1080p组合的第2轮）有其他计算进程活动，相关汇总标INTERFERED，
不得作为独占正式结论。其余轮仅能说未观察到忙碌实验，仍有普通后台程序、频率/热状态未固定。
编码播放FPS不是吞吐。P50/P95汇总为各轮统计值的均值，逐轮原值另给。

|配置场景|纯检测FPS|主循环FPS均值[三轮范围]|源FPS|状态|
|---|---:|---:|---:|---|
"""
    for r in performance:
        header += f"|{r['id']}|{r['detection_fps']:.2f}|{r['loop_fps_mean']:.2f} [{r['loop_fps_min']:.2f}, {r['loop_fps_max']:.2f}]|{r['source_fps']:.2f}|{r['status']}|\n"
    header += """

Alt在两段640宽素材中三轮吞吐均超过源30/25FPS；720p和1080p未达到源FPS。
这只是所测片段的吞吐证据，逐帧尾延迟需看P95，不能保证任意视频稳定实时。
行人V0/V1b/V2d在640近景的三轮最低吞吐约21.56/20.72/10.47FPS，均未稳定满足25FPS。
V1b/V2d提高定位精度，同时0工作点背景输出仍多，Test最佳F1不是部署阈值。
所有均值、P50/P95、波动、CPU/RSS、线程、后台记录见 [45轮CSV](performance_three_rounds.csv)、
[完整性能结果](performance/formal/results.json)、[汇总CSV](performance/formal/summary.csv)。

## 尚未解决与建议边界

BLOCKED/未验证：真实摄像头；弱光/光照变化可靠GT；跨源独立站立行人视频GT；
完整历史Train标定执行链；OpenCV内部预裁剪搜索网格/分组成员；严格论文协议对标。
仍需解决姿态、小脸/小行人、遮挡、背景误检、WBC浮点返回边界、FPPW并列阈值及工作点校准。
本轮不继续调参、不修改生产默认、不训练/执行V3/V4/V5。协议修复和更强验收均只是建议。
本轮原有相关测试41通过，新增实验边界2通过，人脸评价4通过；原setup失败及报告缺失输入失败日志保留。
生产43个源文件/配置哈希及分支核验未变。新增源码及测试见 [SOURCE_CHANGES.md](SOURCE_CHANGES.md)。

## 审查导航

- [人脸完整报告](FACE_E2E_REPORT.md)
- [INRIA完整复现报告](INRIA_REPRODUCTION_REPORT.md)
- [行人完整诊断报告](PEDESTRIAN_DIAGNOSIS_REPORT.md)
- [全部配置精度CSV](accuracy_all_configs.csv)、[模型及配置](pedestrian_inria/FROZEN_CONFIGS.json)、[人脸模型来源](face_e2e/model_inventory.json)
- [案例选择说明](VISUAL_SELECTION.json)、[原始产物索引](ORIGINAL_ARTIFACT_INDEX.csv)、[复现命令](REPRODUCE.md)

表格/JSON是已观察结果；机制解释按上文标为推断；未验证项和阻塞项不计作通过。
"""
    for name in ("REPORT.md", "REVIEW_SUMMARY.md"):
        write(PACKAGE / name, header)
        # At run root, evidence links target the portable review package.
        root_text = re.sub(
            r"\]\((?!https?://|#)([^)]+)\)", lambda m: f"](review_package/{m.group(1)})", header
        )
        write(RUN / name, root_text)


def archive():
    files = sorted(
        p for p in PACKAGE.rglob("*") if p.is_file() and p.name != "PACKAGE_MANIFEST.csv"
    )
    csv_write(
        PACKAGE / "PACKAGE_MANIFEST.csv",
        [
            {"path": p.relative_to(PACKAGE).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)}
            for p in files
        ],
    )
    destination = RUN / "REVIEW_PACKAGE.zip"
    with zipfile.ZipFile(
        destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4
    ) as output:
        for path in sorted(PACKAGE.rglob("*")):
            if path.is_file():
                output.write(path, "review_package/" + path.relative_to(PACKAGE).as_posix())
    with zipfile.ZipFile(destination) as output:
        assert output.testzip() is None
        for row in csv.DictReader((PACKAGE / "PACKAGE_MANIFEST.csv").open(encoding="utf-8-sig")):
            assert (
                hashlib.sha256(output.read("review_package/" + row["path"])).hexdigest()
                == row["sha256"]
            )
    write(RUN / "REVIEW_PACKAGE.sha256", sha(destination) + "  REVIEW_PACKAGE.zip\n")
    print(f"ZIP verified: {destination.stat().st_size} bytes")


if __name__ == "__main__":
    import sys

    archive() if "--archive" in sys.argv else main()
