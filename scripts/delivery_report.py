"""Summarize saved production outputs and assemble delivery evidence."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

from cv_object_detection.postprocessing.nms import compute_iou_matrix

ROOT = Path("data/processed/delivery_acceptance/20261203_delivery_01")


def read(path):
    return json.loads(path.read_text("utf8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", "utf8")


def rows(name):
    return [json.loads(s) for s in (ROOT / "runs" / name / "frames.jsonl").read_text().splitlines()]


def match(objects, detections):
    ordered = sorted(detections, key=lambda d: -d["score"])
    boxes = np.array([[d["bbox"][k] for k in ("x1", "y1", "x2", "y2")] for d in ordered]).reshape(
        -1, 4
    )
    truth = np.array([o["bbox"] for o in objects]).reshape(-1, 4)
    overlaps = (
        compute_iou_matrix(boxes, truth)
        if len(boxes) and len(truth)
        else np.zeros((len(boxes), len(truth)))
    )
    used = set()
    tp = fp = 0
    for values in overlaps:
        valid = [i for i, o in enumerate(objects) if not o["ignore"]]
        best = max(valid, key=lambda i: values[i]) if valid else None
        if best is not None and values[best] >= 0.5:
            if best in used:
                fp += 1
            else:
                used.add(best)
                tp += 1
        elif not any(o["ignore"] and values[i] >= 0.5 for i, o in enumerate(objects)):
            fp += 1
    gt = sum(not o["ignore"] for o in objects)
    return dict(tp=tp, fp=fp, fn=gt - tp, gt=gt)


def accuracy():
    selection = read(ROOT / "independent/selection.json")["entries"]
    output = []
    for mode in ("face_default", "face_alt", "pedestrian", "both_default", "both_alt"):
        records = rows("independent_" + mode)
        for index, entry in enumerate(selection):
            sx, sy, dx, dy = entry["transform"]
            for kind, field in (("person", "objects"), ("face", "face_objects")):
                if entry[field] is None:
                    continue
                if (
                    mode.startswith("face")
                    and kind != "face"
                    or mode == "pedestrian"
                    and kind != "person"
                ):
                    continue
                objects = []
                for obj in entry[field]:
                    x1, y1, x2, y2 = obj["bbox"]
                    objects.append(
                        dict(
                            bbox=[x1 * sx + dx, y1 * sy + dy, x2 * sx + dx, y2 * sy + dy],
                            ignore=obj["ignore"],
                        )
                    )
                detections = [d for d in records[index]["detections"] if d["class_name"] == kind]
                output.append(
                    dict(
                        id=entry["id"],
                        mode=mode,
                        kind=kind,
                        scope=entry["posture_scope"],
                        **match(objects, detections),
                    )
                )
    summary = []
    for mode in sorted({r["mode"] for r in output}):
        for kind in ("face", "person"):
            for scope in ("all_reviewed", "standing_walking_application", "negative_background"):
                group = [
                    r
                    for r in output
                    if r["mode"] == mode
                    and r["kind"] == kind
                    and (scope == "all_reviewed" or r["scope"] == scope)
                ]
                if not group:
                    continue
                stats = {k: sum(r[k] for r in group) for k in ("tp", "fp", "fn", "gt")}
                tp, fp, fn = (stats[k] for k in ("tp", "fp", "fn"))
                summary.append(
                    dict(
                        mode=mode,
                        kind=kind,
                        scope=scope,
                        images=len(group),
                        **stats,
                        precision=tp / (tp + fp) if tp + fp else None,
                        recall=tp / (tp + fn) if tp + fn else None,
                    )
                )
    write(ROOT / "accuracy.json", dict(rows=output, summary=summary))
    return summary


def equivalence():
    result = []
    for source in ("near_face", "multiple", "street", "negative", "independent"):
        person = rows(source + "_pedestrian")
        for face_name in ("default", "alt"):
            face = rows(source + "_face_" + face_name)
            both = rows(source + "_both_" + face_name)

            def canonical(detections):
                return sorted(json.dumps(d, sort_keys=True) for d in detections)

            matched = sum(
                canonical(a["detections"] + b["detections"]) == canonical(c["detections"])
                for a, b, c in zip(face, person, both, strict=True)
            )
            result.append(
                dict(
                    source=source,
                    face=face_name,
                    matched_frames=matched,
                    frames=len(both),
                    status="PASS" if matched == len(both) else "PARTIAL",
                )
            )
    write(ROOT / "mode_equivalence.json", result)


def snapshot():
    source = ROOT / "source"
    tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
    extras = [
        "scripts/delivery_acceptance.py",
        "scripts/delivery_report.py",
        "tests/unit/test_delivery_regressions.py",
        "docs/delivery_baseline.md",
    ]
    hashes = {}
    for name in sorted(set(tracked + extras)):
        file = Path(name)
        if not file.is_file():
            continue
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
        hashes[name] = hashlib.sha256(file.read_bytes()).hexdigest()
    (ROOT / "delivery.patch").write_bytes(subprocess.check_output(["git", "diff", "HEAD"]))
    write(
        ROOT / "code_identity.json",
        dict(
            git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            branch=subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
            status=subprocess.check_output(["git", "status", "--short"], text=True),
            source_sha256=hashes,
            note="Source snapshot is authoritative; patch records uncommitted tracked changes.",
        ),
    )
    (ROOT / "requirements_installed.txt").write_bytes(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"])
    )
    shutil.copy2(
        Path("data/processed/algorithm_diagnosis/20261202_diagnosis_01/plot_requirements.lock"),
        ROOT / "plot_requirements.lock",
    )
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    for file in Path("data/processed/pedestrian_models").glob("*.npz"):
        shutil.copy2(file, models / file.name)
    for name in ("default", "alt"):
        file = Path(cv2.data.haarcascades) / f"haarcascade_frontalface_{name}.xml"
        shutil.copy2(file, models / file.name)
    write(
        ROOT / "model_hashes.json",
        {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in models.iterdir()},
    )
    write(
        ROOT / "environment.json",
        dict(
            python=platform.python_version(),
            platform=platform.platform(),
            opencv=cv2.__version__,
            numpy=np.__version__,
            opencv_threads=4,
            blas_threads=1,
            scope="Sequential subprocess runs. CP"
            "U frequency, thermal state and"
            " ordi"
            "nary background load uncontrol"
            "led; sandbox process telemetry"
            " has "
            "limited host visibility.",
        ),
    )
    freeze = read(ROOT / "runs/street_both_default/run.json")
    write(
        ROOT / "FROZEN_CONFIG.json",
        dict(
            models=freeze["models"],
            public_blur_kernel=None,
            threads=4,
            display_score_threshold=0,
            selection="Preserve previously verified V"
            "1b working point; no threshold"
            " swee"
            "p. Independent sample is too s"
            "mall and pose-mixed to estimat"
            "e a r"
            "eliable new optimum.",
            face_alt_model="haarcascade_frontalface_alt.xml",
            offline_preset="two_stage_best",
            baseline_preset="baseline",
        ),
    )


def previews():
    tiles = []
    for name in (
        "near_face_both_default",
        "multiple_both_default",
        "street_both_default",
        "negative_both_alt",
        "independent_both_default",
    ):
        cap = cv2.VideoCapture(str(ROOT / "runs" / name / "detections.mp4"))
        count = int(cap.get(7))
        for index in (0, count // 2, count - 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = cap.read()
            assert ok
            image = cv2.resize(image, (480, 320))
            cv2.putText(image, name + " #" + str(index), (5, 20), 0, 0.45, (0, 0, 255), 1)
            tiles.append(image)
        cap.release()
    cv2.imwrite(
        str(ROOT / "review_contact.jpg"),
        np.vstack([np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)]),
    )


def report():
    results = read(ROOT / "results.json")
    acc = accuracy()
    equivalence()
    snapshot()
    previews()
    lines = [
        "# 交付端到端验收报告",
        "",
        "总体状态 PARTIAL。工程修复与视频处理完整性通过，"
        "复杂街景25FPS目标失败，算法效果与摄像头等验收仍有缺口。"
        "配置快照供复核与回退使用，正式交付验收尚未全部通过。",
        "",
        "本包通过正式入口 python -m cv_object_d"
        "etection.system 执行。算法冻结为 Defau"
        "lt Ha"
        "ar + V1b，Alt 显式可选，V0 基线和 V4 离线"
        "方案保留。输入、编码输出、JSONL、执行命令和原始日志均在"
        "包内。",
        "",
        "## 缺陷修复与工程验收",
        "",
        "|项目|状态|证据及边界|",
        "|---|---|---|",
        "|WBC 内外浮点边界|PASS|regression.js"
        "on：同9个真实输入旧聚合9次失败，修复后9次通过；旧实现来"
        "自14b2"
        "2c8，逐次traceback保留|",
        "|严格合法性校验|PASS|保留输入校验，聚合结果限制在成员"
        "坐标范围；合成、负分、缩放、贴边单测覆盖|",
        "|V4 二阶段窗口取样|PASS|窗口评分使用预处理前原提案"
        "，单测与生产refine路径核对；V4效果未重跑全数据集|",
        "|FPPW同分预算|PASS|超过预算的同分边界用nextafter排除，三类负分并列回归|",
        "|历史Test参数选择表述|PASS|修订hycdocs 01/03/05，保留历史数值及其开发复核性质|",
        "|自动化测试|PASS|logs/tests_before.log及tests_final.log，前121项，最终以日志项数为准|",
        "|五种入口组合和输出完整性|PASS|results.jso"
        "n及runs，逐次核对输入/JSONL/完整解码帧数，全部坐"
        "标合法|",
        "|异常输入|PASS|abnormal.json，损坏/缺失文件非零退出；损坏文件保存failed状态|",
        "|摄像头|NOT TESTED|camera:0无法打开，原错误保留|",
        "|独立静态样本效果|PARTIAL|accuracy.jso"
        "n；VOC train未参与历史候选选择的30图，原图审核先"
        "于预测；标"
        "注范围见selection.json|",
        "|弱光场景|PARTIAL|独立静态暗室图009813，无独立真实弱光连续视频及密集GT|",
        "|复杂街景效果|PARTIAL|完整真实视频输出保留，缺密集GT，存在远处漏检、人体部件/背景误检|",
        "|25FPS稳定性能目标|FAIL|同源三轮结果如下，最终联合配置未在街景稳定达到25FPS|",
        "|连续运行|PASS|两种联合模式各完整65秒1950帧，运行完整性通过；不构成长周期内存无泄漏证明|",
        "",
        "## 同源街景三轮性能",
        "",
        "输入为960×540、25FPS的同一150帧街景，4 Op"
        "enCV线程、BLAS1，无窗口，含解码/绘制/MP4编码和"
        "JSONL"
        "回调。全部模式使用同一冻结输入。P50/P95/P99为采集"
        "至渲染结束的total计时，主循环另含回调和EOF，不代表传"
        "感器到屏幕"
        "延迟。",
        "",
        "|模式轮次|完整主循环FPS|P50 ms|P95 ms|P99 ms|帧数|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        if row["source"] != "street":
            continue
        v = row["stages_ms"]["total"]
        lines.append(
            f"|{row['name']}|{row['throughput_fps']:.2f}|{v['p50']:.2f}|{v['p95']:.2f}|{v['p99']:.2f}|{row['frames']}|"
        )
    lines += [
        "",
        "## 连续运行",
        "",
        "|模式|输入/处理/输出帧|主循环FPS|P95 ms|",
        "|---|---:|---:|---:|",
    ]
    for row in results:
        if row["source"] == "long":
            lines.append(
                f"|{row['name']}|{row['frames']}/{row['frames']}/{row['output_frames']}|{row['throughput_fps']:.2f}|{row['stages_ms']['total']['p95']:.2f}|"
            )
    lines += [
        "",
        "## 独立静态样本",
        "",
        "从VOC2007 train按固定哈希排序，排除历史diag"
        "nosis清单及既有样图。保留全部30候选，6张无perso"
        "n标注图先"
        "目视审核，24张person候选包含骑行/骑马/坐姿/遮挡，"
        "原图审核仅000793、004033、007398归入站立步"
        "行应用子集"
        "。所有原图/XML/审核记录均保留。人脸只标注3张图6个可见"
        "脸、4张审核负图，由助手看原图手工近似标注，无独立标注者复核"
        "。其他人脸"
        "不计算精度。",
        "",
        "以下为独立图片序列通过正式入口输出的固定工作点，IoU>=."
        "5、按分数降序匹配、一对一、difficult忽略。图片序列"
        "不作运动和连续跟踪证据。",
        "",
        "|模式|类别/范围|图数|TP|FP|FN|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in acc:
        if row["mode"].startswith("both"):
            lines.append(
                f"|{row['mode']}|{row['kind']}/{row['scope']}|{row['images']}|{row['tp']}|{row['fp']}|{row['fn']}|"
            )
    lines += [
        "",
        "## 工作点、能力边界和性能瓶颈",
        "",
        "保留已验证V1b候选门限-.8和展示门限0，不使用历史Tes"
        "t最佳F1阈值。此次独立样本量小且姿态混合，未据其搜索新门限"
        "。该工作点"
        "优先保留候选，同时仍有背景误检，精度验收为PARTIAL。完"
        "整直立行人目标范围与广义person标注存在差异。V1b未使"
        "用Gaus"
        "sian、反射填充或WBC；Default/Alt使用sca"
        "le1.1、neighbors3、min24、仅灰度。",
        "",
        "各模块逐帧和分布见results.json。街景联合检测为主"
        "要开销。下一步可对冻结算法单独验证降低输入分辨率或受限ROI"
        "的收益与小"
        "目标损失，再评估线程配置。任何降采样、ROI或跳帧均需另行确"
        "认和同源验收。当前高分辨率复杂街景25FPS目标未通过。",
        "",
        "## 来源、许可与复现边界",
        "",
        "Haar XML和内置HOG SVM来自opencv-pyt"
        "hon 4.12.0.88，使用范围为第三方模型加载和检测。"
        "标定NPZ"
        "来自组员原processed.zip，SHA256与历史交付"
        "一致，原Train逐对执行链尚缺。V4权重采用组员原NPZ，"
        "未重训。模"
        "型哈希和实际配置分别在model_hashes.json及F"
        "ROZEN_CONFIG.json。XML含原Intel许可"
        "，组员权重"
        "、INRIA和VOC材料的再分发许可未完全核实，本包为本地审"
        "查归档，不据此授权公开发布。",
        "",
        "自然输入沿用已有来源，DATA_SOURCES.json/V"
        "IDEO_SOURCES.json及inputs.json记"
        "录来源/哈"
        "希。独立样本仅静态图。主机普通后台、频率和热状态未固定，ho"
        "st_during.json的沙箱进程可见性有限，无法保证物"
        "理独占。所"
        "有逐轮计时保留，未剔除慢轮。",
        "",
        "代码身份见code_identity.json及source"
        "/完整快照。摄像头、真实弱光连续精度、跨源独立行人视频精度、"
        "长周期泄漏"
        "均未验收。显示窗口q逻辑由自动化模拟覆盖，本轮正式验收无窗口"
        "，人工交互体验未验收。",
    ]
    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n", "utf8")
    (ROOT / "README.md").write_text(
        "# 交付验收成果包\n\n先读REPORT.md。perform"
        "ance.csv为逐次吞吐及total P50/P95/P9"
        "9，res"
        "ults.json含所有阶段分布。runs/含真实检测输出、"
        "run.json、逐帧JSONL；inputs/保留实际输入"
        "。inde"
        "pendent/保留原图、XML和人工审核，review_c"
        "ontact.jpg保留各场景固定首/中/尾帧。\n\n"
        "logs/保留自动化、回归、系统异常和全部执行命令。regr"
        "ession.json比较旧版/修复版的9个真实输入，reg"
        "ressi"
        "on_inputs/保存原输入。models/与model_"
        "hashes.json提供实际模型，source/提供代码与"
        "测试快照，"
        "code_identity.json记录Git身份。PACK"
        "AGE_MANIFEST.json及ZIP外sha256用于"
        "完整性校验"
        "。\n\n"
        "复核时将source/还原到独立checkout根目录，按p"
        "yproject.toml和requirements-dev"
        ".lock"
        "安装依赖。模型复制到data/processed/pedes"
        "trian_models（XML也可由wheel提供）。本包"
        "解压至da"
        "ta/processed/delivery_acceptan"
        "ce/20261203_delivery_01。使用新的输出"
        "目录，原入"
        "口拒绝覆盖。\n\n"
        "```powershell\n"
        ".venv/Scripts/python.exe -m py"
        "test -q --basetemp .tmp/delive"
        "ry-rerun\n"
        ".venv/Scripts/python.exe scrip"
        "ts/delivery_acceptance.py regr"
        "ession\n"
        ".venv/Scripts/python.exe -m cv"
        "_object_detection.system --vid"
        "eo da"
        "ta/processed/delivery_acceptan"
        "ce/20261203_delivery_01/inputs"
        "/stre"
        "et.mp4 --mode both --face-casc"
        "ade default --pedestrian-prese"
        "t v1b"
        " --opencv-threads 4 --video-fp"
        "s 25 --output data/processed/d"
        "elive"
        "ry_rerun\n"
        "```\n\n"
        "其他模式/轮次的完整原命令见logs/*_execution"
        ".json。批量脚本run会复核已完成缓存，独立重跑请先在脚"
        "本副本中把"
        "ROOT改为新目录，并复制inputs.json、indep"
        "endent/及inputs/到该目录。旧帧输出不作为新运行"
        "证据。大体"
        "积产物不进入Git，源码不包含训练数据。\n",
        "utf8",
    )
    # Matplotlib is already available in the earlier isolated plotting environment.
    dependencies = Path(
        "data/processed/algorithm_diagnosis/20261202_diagnosis_01/plot_dependencies"
    )
    sys.path.insert(0, str(dependencies.resolve()))
    cache = Path(".tmp/delivery-matplotlib")
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache.resolve())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    street = [r for r in results if r["source"] == "street"]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(range(len(street)), [r["throughput_fps"] for r in street])
    ax.axhline(25, color="red", linestyle="--", label="25 FPS target")
    ax.set_xticks(
        range(len(street)),
        [r["name"].removeprefix("street_") for r in street],
        rotation=65,
        ha="right",
    )
    ax.set_ylabel("Full-loop throughput (FPS)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "performance.png", dpi=160)
    plt.close(fig)
    manifest = {}
    for file in sorted(ROOT.rglob("*")):
        if (
            file.is_file()
            and file.name not in {"PACKAGE_MANIFEST.json", "report_build.log"}
            and "tmp" not in file.parts
        ):
            manifest[file.relative_to(ROOT).as_posix()] = dict(
                bytes=file.stat().st_size, sha256=hashlib.sha256(file.read_bytes()).hexdigest()
            )
    write(ROOT / "PACKAGE_MANIFEST.json", manifest)
    archive_path = ROOT.parent / (ROOT.name + "_ACCEPTANCE.zip")
    with zipfile.ZipFile(
        archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
    ) as archive:
        for name in [*manifest, "PACKAGE_MANIFEST.json"]:
            archive.write(ROOT / name, ROOT.name + "/" + name)
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        for name, meta in manifest.items():
            assert (
                hashlib.sha256(archive.read(ROOT.name + "/" + name)).hexdigest() == meta["sha256"]
            )
    archive_path.with_suffix(".zip.sha256").write_text(
        hashlib.sha256(archive_path.read_bytes()).hexdigest() + "  " + archive_path.name + "\n"
    )
    print(archive_path, archive_path.stat().st_size, flush=True)


if __name__ == "__main__":
    report()
