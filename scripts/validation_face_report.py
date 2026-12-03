"""Freeze source audit, inspectable cases and evidence-based face validation report."""
# ruff: noqa: E501 -- Markdown paragraphs and report tables.

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from validation_face_analysis import bbox, load_json
from validation_face_e2e import OLD, ROOT, montage, sha, write_json

from cv_object_detection.postprocessing.nms import compute_iou_matrix


def source_audit():
    old = {r["id"]: r for r in load_json(OLD / "sources_verified.json")}
    new = {r["id"]: r for r in load_json(ROOT / "sources.json")}
    records = []
    for name in sorted({r["source"] for r in load_json(ROOT / "video_inputs.json")}):
        r = new.get(name, old.get(name))
        records.append(dict(id=name, reused=name in old, metadata=r))
    write_json(
        ROOT / "DATA_SOURCES.json",
        dict(
            videos=records,
            video_intervals="video_inputs.json",
            negative_images="negative_image_manifest.json",
            positive_frames="positive_annotations.json",
            VOC=dict(
                source="https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/",
                archive="data/raw/VOCtrainval_06-Nov-2007.tar",
                sha256=sha(Path("data/raw/VOCtrainval_06-Nov-2007.tar")),
                terms="Original images retain source copyright; research/educational use; local derived audit only, no new blanket license assigned. Original person labels used only for candidate selection, all face-negative labels visually reviewed.",
            ),
        ),
    )
    write_json(
        ROOT / "acquisition_attempts.json",
        dict(
            note="Reconstructed from observed tool output, not an original stdout byte stream. Final successful metadata/download records retained separately.",
            attempts=[
                dict(
                    command=".venv/Scripts/python.exe scripts/validation_face_fetch.py",
                    status="FAILED",
                    error="All five initial network requests failed with PermissionError 13 / WinError 10013 under sandbox networking",
                ),
                dict(
                    command="same command with require_escalated",
                    status="PARTIAL",
                    downloaded=[
                        "interview_new",
                        "interview_new2",
                        "building_negative",
                        "lifts_negative",
                    ],
                    error="water_negative HTTP 429 Too Many Requests",
                ),
                dict(
                    command=".venv/Scripts/python.exe scripts/validation_face_fetch.py --only water_negative with require_escalated",
                    status="PASS",
                    bytes=353815,
                ),
            ],
        ),
    )
    model = []
    for mode, filename in [
        ("A0", "haarcascade_frontalface_default.xml"),
        ("A1", "haarcascade_frontalface_alt.xml"),
    ]:
        path = Path(cv2.data.haarcascades) / filename
        model.append(
            dict(
                mode=mode,
                filename=filename,
                sha256=sha(path),
                opencv=cv2.__version__,
                source="opencv-python==4.12.0.88 packaged Haar XML",
                source_url=f"https://github.com/opencv/opencv/blob/4.12.0/data/haarcascades/{filename}",
                model_license="Intel Open Source Computer Vision Library License, as embedded in XML; retain original notice",
                actual_use="Load published model and call OpenCV CascadeClassifier; no training, no self-implemented Viola-Jones",
            )
        )
        (ROOT / f"{mode}_model_license.txt").write_text(
            path.read_text(encoding="utf8").split("-->")[0] + "-->", encoding="utf8"
        )
    write_json(ROOT / "model_inventory.json", model)


def cases():
    entries = load_json(ROOT / "positive_annotations.json")["entries"]
    rows = load_json(ROOT / "positive_frame_results.json")
    records = {}
    for e in entries:
        for mode in ["A0", "A1"]:
            key = (e["video"], mode)
            if key not in records:
                path = ROOT / "runs" / e["video"] / mode / "frames.jsonl"
                records[key] = {
                    r["frame"]: r for r in [json.loads(s) for s in path.read_text().splitlines()]
                }
    selected = {}
    for row in rows:
        e = next(e for e in entries if e["id"] == row["id"])
        if e["annotation_scope"] != "exhaustive_visible_foreground_local":
            continue
        if row["tp"] > 0:
            selected.setdefault("success", e)
        if row["fn"] > 0:
            selected.setdefault("miss", e)
        if row["fp"] > 0:
            selected.setdefault("false_positive_or_localization", e)
        ds = records[(e["video"], row["mode"])][e["frame"]]["detections"]
        gs = [o["bbox"] for o in e["objects"] if not o["ignore"]]
        if ds and gs:
            overlaps = compute_iou_matrix(np.array([bbox(d) for d in ds]), np.array(gs))
            if np.any((overlaps > 0.2) & (overlaps < 0.5)):
                selected.setdefault("localization_error_candidate", e)
    output = []
    for category, e in selected.items():
        tiles = [("RAW", cv2.imread(e["image"]))]
        for mode in ["A0", "A1"]:
            image = cv2.imread(e["image"])
            for o in e["objects"]:
                x1, y1, x2, y2 = o["bbox"]
                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2 - 1, y2 - 1),
                    (255, 0, 255) if not o["ignore"] else (0, 140, 255),
                    2,
                )
            for d in records[(e["video"], mode)][e["frame"]]["detections"]:
                x1, y1, x2, y2 = map(int, bbox(d))
                cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), (0, 220, 0), 2)
            tiles.append((mode, image))
        path = ROOT / "cases" / f"labelled_{category}_{e['id']}.jpg"
        montage(tiles, path, cols=3, size=(640, 680 if e["height"] > e["width"] else 400))
        output.append(
            dict(
                category=category,
                id=e["id"],
                frame=e["frame"],
                video=e["video"],
                path=str(path),
                note="Magenta=manual GT, orange=explicit ignore, green=detector output; category is metric-selected candidate pending visual interpretation",
            )
        )
    # Fixed adjacent frames around an A1 output disappearance in the verified single-face clip.
    video = "single_face_640"
    a1 = records[(video, "A1")]
    indices = sorted(a1)
    event = next(
        (i for i in indices[2:-3] if len(a1[i]["detections"]) == 0 and a1[i - 1]["detections"]),
        None,
    )
    if event is not None:
        item = next(v for v in load_json(ROOT / "video_inputs.json") if v["id"] == video)
        cap = cv2.VideoCapture(item["path"])
        tiles = []
        try:
            for i in range(max(0, event - 3), min(item["frames"], event + 4)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, image = cap.read()
                if not ok:
                    raise OSError(item["path"])
                for mode in ["A0", "A1"]:
                    work = image.copy()
                    for d in records[(video, mode)][i]["detections"]:
                        x1, y1, x2, y2 = map(int, bbox(d))
                        cv2.rectangle(work, (x1, y1), (x2 - 1, y2 - 1), (0, 220, 0), 2)
                    tiles.append((f"{mode} f={i}", work))
        finally:
            cap.release()
        path = ROOT / "cases/temporal_single_face_output_disappearance.jpg"
        montage(tiles, path, cols=2, size=(640, 390))
        output.append(
            dict(
                category="adjacent_output_disappearance_candidate",
                video=video,
                event_frame=event,
                path=str(path),
                note="Output-count transition only; interpret actual images; no target tracking accuracy computed",
            )
        )
    write_json(ROOT / "case_manifest.json", output)


def charts():
    # Reuse already installed, isolated plotting dependency from the preceding run.
    deps = Path("data/processed/algorithm_diagnosis/20261202_diagnosis_01/plot_dependencies")
    sys.path.insert(0, str(deps))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = load_json(ROOT / "negative_image_results.json")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, key, title in zip(
        axes,
        ["false_positives", "images_with_fp"],
        ["False-positive boxes / 135 negative images", "Images with false positives / 135"],
        strict=True,
    ):
        values = [r[key] for r in rows]
        bars = ax.bar(["Default", "Alt"], values, color=["#557b9d", "#d88b38"])
        ax.set_title(title, fontsize=10)
        ax.bar_label(bars)
        ax.set_ylim(0, max(values) * 1.2 + 1)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    (ROOT / "charts").mkdir(exist_ok=True)
    fig.savefig(ROOT / "charts/negative_image_comparison.png", dpi=180)
    fig.savefig(ROOT / "charts/negative_image_comparison.svg")
    plt.close(fig)


def report():
    video = load_json(ROOT / "video_results.json")
    accuracy = load_json(ROOT / "accuracy_results.json")
    neg = load_json(ROOT / "negative_image_results.json")
    negvideo = load_json(ROOT / "negative_video_results.json")
    ann = load_json(ROOT / "positive_annotations.json")
    checks = load_json(ROOT / "output_validation.json")
    camera = load_json(ROOT / "camera_probe.json")
    primary = [r for r in accuracy if r["scope"] == "primary_local_labelled_100_frames"]
    primaryvideos = {
        "single_face_640",
        "single_face_later_640",
        "interview_new2_640",
        "building_negative_640",
    }
    primaryentries = [e for e in ann["entries"] if e["video"] in primaryvideos]
    primarygt = sum(not o["ignore"] for e in primaryentries for o in e["objects"])
    posframes = sum(any(not o["ignore"] for o in e["objects"]) for e in primaryentries)
    lines = [
        "# 人脸固定双模型端到端验收报告",
        "",
        "本轮只使用已有 OpenCV Haar 适配器和正式 PipelineRunner / DetectionManager / 默认 ValidateResults / OpenCVRenderer；完整走视频解码、采集、检测、结果校验、绘框及 MP4 编码。未修改生产代码、参数、配置或模型，未训练，未调用行人检测器，未测试 V3/V4/V5。",
        "",
        "## 配置与判定边界",
        "",
        "A0=frontalface_default；A1=frontalface_alt。二者 scale_factor=1.1、min_neighbors=3、min_size=(24,24)、仅灰度；公共预处理关闭，不加分数门限，不搜索参数。分数为 OpenCV level weight，非概率。OpenCV 4.12.0，opencv-python 4.12.0.88，准确性/端到端探索阶段2 OpenCV线程，BLAS环境变量1。没有测试min_size64高速档。",
        "",
        "## 数据与可靠标签核查",
        "",
        f"11段不同时间区间的10秒短片，来自8个原始视频；另有同源65秒真实说话连续片段。两段代表短片另做640/720p/1080p，总{len(checks)}个输入、{len(video)}次模型运行。单人两个10秒间隔同源，街景远近两间隔同源，不能当独立泛化来源。五个新原源含2采访、桥梁水面、建筑窗户、建筑/雕像及路人；来源API、作者、许可、SHA256、原始分辨率、选取帧区间见 DATA_SOURCES.json / video_inputs.json / sources.json。",
        "",
        "保持原始画面纵横比，无本轮额外补边；目标640表示横屏宽度或竖屏长边。interview和interview_new2原源已内嵌黑边，new2还含原源Filmora水印，本轮没有去除或掩蔽。纯负窗户片底缘后段有后脑，不是可见正/侧人脸；建筑候选负片发现真实路人后改列混合正场景，原ID保留，不计入纯负分母。",
        "",
        f"按预测前冻结规则抽取原图，累计150帧实际目视录入显式矩形并回看GT叠图。主评价100帧，含{posframes}个有可见可量化脸的帧、{primarygt}个有效GT；其余为该混合视频中真实无人脸帧。主评价来自3个原始视频，其中单人50帧同源。另25帧笔记本遮挡/边缘碎片只作带ignore诊断；另25帧户外拥挤采访远景小脸未穷尽，仅作diagnostic_incomplete_crowd，不进入主总体P/R/F1和尺度分母。",
        "",
        "手工标注来自助手查看无预测原图，未从检测框初始化、未做线性插值生成真值。主Agent另抽查new2和single_face_later两张各25格GT联系表，共50帧二次目视检查；这不是独立重新标注。框按可见额头至下巴、含耳不含头发；半开xyxy像素；保留侧脸及裁切脸，包括约26px小脸。new2阴影背景及过小/遮挡儿童明确ignore。固定IoU>=0.5、分数降序一对一匹配；重复FP；未匹配输出若与ignore IoU>=0.5则忽略。近似框、有限原源和单轮人工标注意味着结果为本地验收证据，不是外部标准基准或官方FDDB evaluator，也不能直接与上一轮FDDB F1数值比较。",
        "",
        "135张独立纯负图片：从本地VOC2007 val原始非person候选固定SHA256排序取160，实际目视审核四张40格联系表，25张在查看预测前因照片/人影/车船乘员不确定或卡通脸保守排除。全部160预测和排除原因仍保留，不按检测成败删图。135张覆盖家具、窗户、文字、建筑、自然纹理、动物及交通背景。审核尺度300px联系图，小脸不可绝对认证，局限明确保留。",
        "",
        "## 主标注帧结果（固定工作点）",
        "",
        "|模型|帧数|TP|FP|FN|Precision|Recall|F1|匹配IoU均值|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def pct(x):
        return "—" if x is None else f"{100 * x:.2f}%"

    for r in primary:
        lines.append(
            f"|{r['mode']}|{r['frames']}|{r['tp']}|{r['fp']}|{r['fn']}|{pct(r['precision'])}|{pct(r['recall'])}|{pct(r['f1'])}|{r['matched_iou_mean']:.3f}|"
        )
    lines += [
        "",
        "按原场景拆分（同源later不增加独立源数量）：",
        "",
        "|视频|模型|TP|FP|FN|P|R|F1|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in accuracy:
        if r["scope"] in primaryvideos:
            lines.append(
                f"|{r['scope']}|{r['mode']}|{r['tp']}|{r['fp']}|{r['fn']}|{pct(r['precision'])}|{pct(r['recall'])}|{pct(r['f1'])}|"
            )
    lines += [
        "",
        "尺度结果只统计主标注集，尺度按手工可见脸高度 small<32、medium32–95、large>=96；逐尺度GT/TP/Recall在scale_results.json。拥挤户外不完整标注结果仅在accuracy_results.json的diagnostic scope，禁止将该总体行当正式精度。",
        "",
        "## 纯负图片核查",
        "",
        "|模型|图片|FP框|有误检图片|比例|每图FP|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in neg:
        lines.append(
            f"|{r['mode']}|{r['n']}|{r['false_positives']}|{r['images_with_fp']}|{pct(r['hit_fraction'])}|{r['fp_per_image']:.4f}|"
        )
    lines += [
        "",
        "Alt仍有3个误检：餐桌椅/架子两框、墙面木板纹理一框；没有达到零背景误检。Default的30框还涉及桌布、窗帘、草木、动物、轮胎、自行车、飞机烟迹等。案例cases/negative_image_fp_A0.jpg、negative_image_fp_A1.jpg均实际查看。",
        "",
        "## 三源纯负连续视频核查",
        "",
        "三个原源分别为马陆地面、暮色桥梁水面、住宅窗户/起重机。审核联系表覆盖每个输入帧，不只抽查有预测的帧。每帧输出均为FP。持续时间为“有任意FP的帧”的时间并集，不把相邻框认成同一真实/假目标。",
        "",
        "|来源|模型|帧数|FP框|有FP帧|比例|有FP时长s|最长连续FP段s|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in negvideo:
        lines.append(
            f"|{r['id']}|{r['mode']}|{r['frames']}|{r['false_positives']}|{r['frames_with_fp']}|{pct(r['hit_fraction'])}|{r['union_fp_seconds']:.3f}|{r['longest_fp_bout_seconds']:.3f}|"
        )
    lines += [
        "",
        "不能用三段各10秒负视频推断所有室内家具、文字密集或长期摄像头背景的误检率；室内家具负视频覆盖不足，家具及文字主要由负图片提供。窗户/水面/马陆的结果分别保留，不合并成一个来源。",
        "",
        "## 工程完整性、时序与摄像头",
        "",
        f"{sum(x['passed'] for x in checks)}/{len(checks)}输入满足输出完全解码帧数=输入帧数=JSONL行数；详见output_validation.json。A0/A1同视频使用完全相同派生MP4帧序列。每轮模型完整输出runs/<input>/<A0|A1>/detections.mp4、run.json、frames.jsonl；同步并排视频comparisons/逐帧从左右对应已渲染视频生成。65秒Alt轮保留完整1950帧输出，未循环、未丢帧、未按源FPS限时提前停止。正常EOF后由PipelineRunner释放源/检测器/Renderer；编码封装由完整回读验证。没有由65秒试验声称无长期内存泄漏。",
        "",
        f"摄像头：{camera['status']}，只尝试一次，记录camera_probe.json；不反复排查硬件。",
        "",
        "时序输出统计在temporal_output_statistics.json：任何框/无框、连续无输出区间等只属输出层统计。真实单人脸可见时的检出闪断、侧脸转动、多人漏检需结合实际连续帧图和完整视频查看；没有密集可靠目标对应，未计算正式目标级连续检出率，也未把真实头动造成的框位移误称为检测抖动指标。",
        "",
        "## 分辨率探索记录与正式性能边界",
        "",
        "下列仅为并行阶段2线程探索耗时，含采集、绘制和编码的主循环吞吐；processing排除采集/渲染，不是传感器端到端延迟。视频播放FPS是容器参数，不能当处理FPS。正式三轮4线程独立测量由主Agent统一写入../performance/，本子报告不以这里的单轮结果宣称稳定实时。",
        "",
        "|输入|模型|源FPS|检测均值ms|Processing FPS|主循环FPS|P95 processing ms|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in video:
        if r["input"]["source"] in {"single_face", "shibuya"}:
            lines.append(
                f"|{r['id']}|{r['mode']}|{r['input']['fps']:.2f}|{r['detection_mean_ms']:.2f}|{r['processing_fps']:.2f}|{r['throughput_fps']:.2f}|{r['processing_p95_ms']:.2f}|"
            )
    lines += [
        "",
        "## 验收答复与尚缺证据",
        "",
        "1. Alt是否在不同场景保持优势：按上表逐场景判断，不能将负样本优势推成所有姿态/尺度均优。A0/A1固定参数结果全部保留。",
        "2. 背景误检：135负图片FP从30降至3，有误检图从27降至2，支持Alt在该固定独立背景样本显著减少误检；三源纯负视频见各自结果，不用框数替代精度。",
        "3. 召回：以100主标注帧同GT结果判断；新2侧脸/裁切与建筑远脸单列，不能只引用容易单人正脸；标注和原源规模仍不足以证明所有场景无退化。",
        "4. 能力边界：两者为正脸Haar；远小脸、多姿态、部分遮挡、裁切、复杂背景仍有漏检/短暂输出。原源黑边/画板/水印等如实保留。弱光人脸、显著照明变化的可靠标注覆盖不足（BLOCKED），未合成亮度视频冒充真实场景。",
        "5. 正式三轮性能已完成：4 OpenCV线程/BLAS1，Alt在两段640宽视频三轮吞吐均超过源30/25FPS；720p、1080p未达到源FPS。四个高分辨率街景组合第2轮受后台干扰，标INTERFERED；其余未观察到忙碌实验，不保证物理独占。纯检测、P95与主循环详情见主目录performance/formal/summary.csv及results.json。",
        "6. 暂不建议无条件正式默认：Alt主标注F1由51.45%升至58.37%，Recall46.97%降至46.21%；135负图FP30降至3，但窗户建筑负视频FP37升至124、误检时间1.46升至4.17秒。背景优势不一致，弱光与摄像头等证据仍缺。可作为优先候选，生产默认未修改。",
        "",
        "## 检查与复现",
        "",
        "独立评价新增4个手算单元测试：完全重合/重复、一对一、ignore及FP、半开贴边、FP时间并集，4 passed in 0.12s（本轮pytest.log以最终日志为准）。独立scripts/validation_face*.py与新测试Ruff通过；未修改其他Agent脚本。完整冻结脚本副本及SHA在scripts/、script_sha256.json。模型源/许可见model_inventory.json与A0/A1_model_license.txt，调用现成Haar属于第三方模型集成，不是本项目训练或自研Viola–Jones。",
        "",
        "```powershell",
        "$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'",
        ".venv/Scripts/python.exe scripts/validation_face_fetch.py",
        ".venv/Scripts/python.exe scripts/validation_face_e2e.py prepare",
        ".venv/Scripts/python.exe scripts/validation_face_annotations.py review_negatives",
        ".venv/Scripts/python.exe scripts/validation_face_annotations.py add_later_clip",
        ".venv/Scripts/python.exe scripts/validation_face_annotations.py annotate_positives",
        ".venv/Scripts/python.exe scripts/validation_face_e2e.py run",
        ".venv/Scripts/python.exe scripts/validation_face_analysis.py negative_images",
        ".venv/Scripts/python.exe scripts/validation_face_analysis.py all",
        ".venv/Scripts/python.exe scripts/validation_face_e2e.py compare",
        ".venv/Scripts/python.exe scripts/validation_face_report.py",
        "```",
        "",
        "输出路径为本轮固定常量；已有MP4拒绝覆盖，复现需拷贝脚本并把ROOT改为新独立目录。人工标注不可自动泛化到其他素材；本轮annotation输入和显式坐标保留供复核。所有时段和候选预先固定，未因本轮结果调参或修改IoU阈值。",
    ]
    (ROOT / "FACE_E2E_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    csvrows = []
    for r in primary:
        csvrows.append(
            dict(
                task="face",
                scope=r["scope"],
                mode=r["mode"],
                tp=r["tp"],
                fp=r["fp"],
                fn=r["fn"],
                precision=r["precision"],
                recall=r["recall"],
                f1=r["f1"],
                images=r["frames"],
            )
        )
    for r in neg:
        csvrows.append(
            dict(
                task="face",
                scope="negative_images",
                mode=r["mode"],
                fp=r["false_positives"],
                images=r["n"],
                images_with_fp=r["images_with_fp"],
            )
        )
    for r in negvideo:
        csvrows.append(
            dict(
                task="face",
                scope=r["id"],
                mode=r["mode"],
                fp=r["false_positives"],
                frames=r["frames"],
                frames_with_fp=r["frames_with_fp"],
            )
        )
    fields = sorted({k for r in csvrows for k in r})
    with (ROOT / "experiment_results.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(csvrows)


def main():
    cv2.setNumThreads(1)
    source_audit()
    cases()
    charts()
    report()
    snapshot = ROOT / "scripts"
    snapshot.mkdir(exist_ok=True)
    hashes = {}
    for path in sorted(Path("scripts").glob("validation_face*.py")):
        shutil.copy2(path, snapshot / path.name)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(ROOT / "script_sha256.json", hashes)


if __name__ == "__main__":
    main()
