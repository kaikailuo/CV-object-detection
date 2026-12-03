"""Summarize observed model validation artifacts without converting missing work into PASS."""
# ruff: noqa: E501

import argparse
import importlib.metadata
import json
import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from diagnosis_eval import match_image, overlap_matrix, summarize
from validate_pedestrian_models import MODELS, PREVIOUS, collect_csv, coverage, make_detector
from validate_pedestrian_resources import sha256, write_json

from cv_object_detection.datasets.inria_person import read_inria_image
from cv_object_detection.detection.third_party.pedestrian_features import (
    extract_combined_pedestrian_feature,
)


def read(path):
    return json.loads(path.read_text("utf-8"))


def load_records(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def runtime_audit(run):
    dependencies = {}
    for package in ("numpy", "opencv-python"):
        metadata = importlib.metadata.metadata(package)
        dependencies[package] = {
            "version": metadata["Version"],
            "license_expression": metadata.get("License-Expression"),
            "license_metadata_excerpt": metadata.get("License", "")[:250],
            "classifiers": [c for c in metadata.get_all("Classifier", []) if "License" in c],
        }
    write_json(run / "DEPENDENCY_LICENSES.json", dependencies)
    cap = cv2.VideoCapture(str(PREVIOUS / "videos/inputs/walking.mp4"))
    try:
        ok, image = cap.read()
        if not ok:
            raise OSError("Missing real video audit input")
    finally:
        cap.release()
    patch = cv2.resize(image, (64, 128))
    evidence = {}
    with np.load(MODELS / "inria_hnm_linear_svm.npz", allow_pickle=False) as archive:
        weights = archive["svm_detector"].copy()
    for name in ("V0", "V3", "V4", "V5"):
        detector, _ = make_detector(name)
        detector.load()
        try:
            row = {
                "gamma": detector._hog.gammaCorrection,
                "hog_dimension": detector._hog.getDescriptorSize(),
                "alpha": detector.config.stage2_alpha,
                "loaded_original_weights_exactly": bool(
                    np.array_equal(np.asarray(detector._hog.svmDetector).ravel(), weights)
                )
                if name != "V0"
                else None,
                "real_image_outputs": len(detector.detect(image)),
                "feature_dimension": int(extract_combined_pedestrian_feature(patch).size),
            }
            if name != "V0":
                feature = detector._hog.compute(patch).ravel()
                manual = float(feature @ weights[:-1] + weights[-1])
                _, scores = detector._hog.detect(
                    patch, hitThreshold=-1e6, winStride=(8, 8), padding=(0, 0)
                )
                row["manual_opencv_score_difference"] = abs(manual - float(scores[0]))
                if (
                    not row["loaded_original_weights_exactly"]
                    or row["manual_opencv_score_difference"] > 1e-4
                ):
                    raise AssertionError("Original SVM weight/sign compatibility failed")
            if name == "V4":
                feature = extract_combined_pedestrian_feature(patch)
                with np.load(MODELS / "inria_stage2_multifeature_svm.npz", allow_pickle=False) as z:
                    manual = float(
                        ((feature - z["feature_mean"]) / np.maximum(z["feature_std"], 1e-6))
                        @ z["weights"]
                        + z["bias"]
                    )
                observed = detector._stage2_verifier.score(patch)
                row["stage2_manual_difference"] = abs(manual - observed)
                assert row["stage2_manual_difference"] < 1e-5
            evidence[name] = row
        finally:
            detector.release()
    entries = read(run / "datasets/inria_tolerance.json")
    records = load_records(run / "predictions/inria_tolerance_V5.jsonl")
    chosen = next(r["id"] for r in records if r["predictions"])
    entry = next(e for e in entries if e["id"] == chosen)
    image = read_inria_image(Path(entry["path"]))
    image = cv2.resize(image, (1280, max(256, round(image.shape[0] * 1280 / image.shape[1]))))
    original, _ = make_detector("V5")
    detector = type(original)(replace(original.config, nms_method="none"))
    detector.load()
    recorded = {}
    real_hog = detector._hog

    class RecordingHog:
        def detectMultiScale(self, work, **kwargs):
            result = real_hog.detectMultiScale(work, **kwargs)
            recorded.update(
                shape=work.shape, rectangles=np.asarray(result[0]).reshape(-1, 4).tolist()
            )
            return result

    detector._hog = RecordingHog()
    try:
        detections = detector.detect(image)
        target_w = 640
        target_h = max(128, round(image.shape[0] * target_w / image.shape[1]))
        pad_x, pad_y = round(target_w * 0.04), round(target_h * 0.04)
        sx, sy = image.shape[1] / target_w, image.shape[0] / target_h
        cfg = detector.config
        expected = []
        for x, y, w, h in recorded["rectangles"]:
            box = [
                (x - pad_x + w * cfg.shrink_left) * sx,
                (y - pad_y + h * cfg.shrink_top) * sy,
                (x - pad_x + w * (1 - cfg.shrink_right)) * sx,
                (y - pad_y + h * (1 - cfg.shrink_bottom)) * sy,
            ]
            box = np.clip(box, 0, [image.shape[1], image.shape[0]] * 2)
            if box[2] - box[0] >= 1 and box[3] - box[1] >= 1:
                expected.append(box)
        observed = [list(vars(d.bbox).values()) for d in detections]
        assert len(expected) == len(observed) and len(observed) > 0
        difference = float(np.max(np.abs(np.array(expected) - observed)))
        assert difference < 1e-8
        evidence["real_npz_coordinate_restoration"] = {
            "id": chosen,
            "original_shape": list(image.shape),
            "work_shape": list(recorded["shape"]),
            "raw_count": len(recorded["rectangles"]),
            "valid_count": len(observed),
            "max_coordinate_difference": difference,
            "scale_x": sx,
            "scale_y": sy,
            "scope": "Real V5 weights; raw sliding windows, shrink, resize/padding restoration; no NMS",
        }
    finally:
        detector.release()
    write_json(run / "runtime_model_audit.json", evidence)
    return evidence


def stage2_analysis(run):
    results = {}
    for dataset in ("inria", "voc"):
        entry_path = run / f"datasets/{dataset}_tolerance.json"
        prediction_path = run / f"predictions/{dataset}_tolerance_V4.jsonl"
        if not entry_path.exists() or not prediction_path.exists():
            continue
        entries, records = read(entry_path), load_records(prediction_path)
        alpha = read(run / f"configs/{dataset}_tolerance_V4.json")["config"]["stage2_alpha"]
        phases = {
            name: []
            for name in (
                "raw_stage1",
                "dedup_stage1",
                "dedup_s1_gate0",
                "fused_ungated",
                "fused_gate0",
                "final",
            )
        }
        for r in records:
            trace = r["trace"]
            candidates = trace.get("stage1_dedup", [])
            scores = trace.get("stage2_scores", [])
            fused = [
                {**p, "score": (1 - alpha) * p["score"] + alpha * s}
                for p, s in zip(candidates, scores, strict=True)
            ]
            groups = {
                "raw_stage1": trace.get("stage1_raw", []),
                "dedup_stage1": candidates,
                "dedup_s1_gate0": [p for p in candidates if p["score"] >= 0],
                "fused_ungated": fused,
                "fused_gate0": [p for p in fused if p["score"] >= 0],
                "final": r["predictions"],
            }
            for phase, predictions in groups.items():
                phases[phase].append(
                    {
                        "id": r["id"],
                        "ms": r["ms"],
                        "predictions": sorted(predictions, key=lambda p: -p["score"]),
                    }
                )
        results[dataset] = {
            name: summarize(entries, phase_records) for name, phase_records in phases.items()
        }
    write_json(run / "stage2_contributions.json", results)
    return results


def calibration_bootstrap(run):
    output = {}
    rng = np.random.default_rng(20261202)
    for dataset in ("inria", "voc"):
        tag = dataset + "_ablation_tolerance"
        entries = read(run / f"datasets/{tag}.json")
        first = load_records(run / f"predictions/{tag}_V3.jsonl")
        second = load_records(run / f"predictions/{tag}_V3_no_calibration.jsonl")
        denominators = np.array(
            [sum(not o.get("ignore", False) for o in e["objects"]) for e in entries]
        )
        deltas = np.array(
            [
                match_image(e, a["predictions"])["tp"] - match_image(e, b["predictions"])["tp"]
                for e, a, b in zip(entries, first, second, strict=True)
            ]
        )
        indices = rng.integers(len(entries), size=(5000, len(entries)))
        denominator = denominators[indices].sum(axis=1)
        samples = deltas[indices].sum(axis=1)[denominator > 0] / denominator[denominator > 0]
        output[dataset] = {
            "paired_recall_delta": float(deltas.sum() / denominators.sum()),
            "image_bootstrap_95ci": np.quantile(samples, [0.025, 0.975]).tolist(),
            "replicates": 5000,
            "images": len(entries),
            "scope": "Fixed development subset; not proof of external generalization",
        }
        geometry = {}
        for variant in ("V3_raw", "V3_raw_no_calibration"):
            records = load_records(run / f"predictions/{tag}_{variant}.jsonl")
            maxima = []
            for entry, record in zip(entries, records, strict=True):
                matrix = overlap_matrix(entry, record["predictions"])
                values = matrix.max(axis=0) if len(matrix) else np.zeros(len(entry["objects"]))
                maxima.extend(
                    float(values[j])
                    for j, obj in enumerate(entry["objects"])
                    if not obj.get("ignore", False)
                )
            geometry[variant] = {
                "mean_per_gt_max_iou": float(np.mean(maxima)),
                "coverage": {
                    str(t): float(np.mean(np.array(maxima) >= t)) for t in (0.1, 0.3, 0.5, 0.7)
                },
                "gt": len(maxima),
            }
        output[dataset]["same_search_without_nms_geometry"] = geometry
    write_json(run / "calibration_bootstrap.json", output)
    return output


def metric_table(rows):
    text = [
        "|数据/配置|图数/失败|TP/FP/FN|P/R/F1|AP@.5|FPPI|负图误检比例|匹配IoU|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def f(value):
        return "—" if value is None else f"{value:.4f}"

    for r in rows:
        text.append(
            f"|{r['dataset']} / {r['variant']}|{r['n_evaluated']}/{r.get('failed_images', 0)}|"
            f"{r['tp']}/{r['fp']}/{r['fn']}|{f(r['precision'])}/{f(r['recall'])}/{f(r['f1'])}|"
            f"{f(r['ap50'])}|{f(r['fppi'])}|{f(r['negative_hit_ratio'])}|{f(r['matched_iou'])}|"
        )
    return "\n".join(text)


def charts(run, rows, windows, videos):
    # Reuse the plotting runtime already downloaded for the previous diagnosis.
    sys.path.append(str(PREVIOUS / "plot_dependencies"))
    os.environ["MPLCONFIGDIR"] = str((run / "charts/matplotlib_cache").resolve())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = run / "charts"
    output.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, dataset in zip(axes, ("inria_tolerance", "voc_tolerance"), strict=True):
        group = [r for r in rows if r["dataset"] == dataset]
        ax.bar([r["variant"] for r in group], [r["ap50"] for r in group])
        ax.set_title(dataset + " AP@0.5 (diagnostic)")
        ax.tick_params(axis="x", rotation=35)
        ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(output / "full_image_ap.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, dataset in zip(
        axes, ("inria_ablation_tolerance", "voc_ablation_tolerance"), strict=True
    ):
        group = [r for r in rows if r["dataset"] == dataset]
        ax.barh([r["variant"] for r in group], [r["ap50"] for r in group])
        ax.set_title(dataset + " AP@0.5")
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(output / "ablations.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3))
    for ax, name in zip(axes, ("V0", "V3", "V4", "V5"), strict=True):
        w = windows[name]
        ax.hist(w["negative_scores"], bins=35, density=True, alpha=0.6, label="negative")
        ax.hist(w["positive_scores"], bins=35, density=True, alpha=0.6, label="positive")
        ax.axvline(0, color="black", linewidth=0.7)
        ax.set_title(f"{name} window AUC={w['auc']:.3f}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "window_scores.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    for name in PRESETS_ORDER:
        group = [
            v
            for v in videos
            if v["variant"] == name
            and v["source"] == "shibuya"
            and v.get("status", "complete") == "complete"
        ]
        ax.plot(
            [v["repeat"] for v in group], [v["throughput_fps"] for v in group], "o-", label=name
        )
    ax.axhline(25, color="gray", linestyle="--", label="25 FPS reference")
    ax.set(
        xlabel="repeat", ylabel="end-to-end encoded FPS", title="Shibuya 640x480, one OpenCV thread"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "video_repeats.png", dpi=180)
    plt.close(fig)


PRESETS_ORDER = ("V0", "V3", "V4", "V5")


def recompute_candidate_coverage(run):
    """Include GT in empty-proposal images in every candidate coverage denominator."""
    for result_path in (run / "results").glob("*.json"):
        result = read(result_path)
        tag, name = result["dataset"], result["variant"]
        config = read(run / f"configs/{tag}_{name}.json")
        if config["config"]["stage2_verifier_path"] is None:
            continue
        entries = {e["id"]: e for e in read(run / f"datasets/{tag}.json")}
        records = load_records(run / f"predictions/{tag}_{name}.jsonl")
        for phase in ("stage1_raw", "stage1_dedup"):
            values = [
                coverage(entries[r["id"]], r["trace"].get(phase, []))
                for r in records
                if "error" not in r
            ]
            result[phase + "_coverage"] = {
                str(t): [sum(v[str(t)][j] for v in values) for j in (0, 1)]
                for t in (0.1, 0.3, 0.5, 0.7)
            }
        write_json(result_path, result)
    collect_csv(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    cv2.setNumThreads(1)
    recompute_candidate_coverage(run)
    audit = runtime_audit(run)
    manifest = read(run / "RESOURCE_MANIFEST.json")
    rows = [read(p) for p in sorted((run / "results").glob("*.json"))]
    windows = read(run / "window_results.json")
    videos = read(run / "video_results.json")
    stages = stage2_analysis(run)
    bootstrap = calibration_bootstrap(run)
    charts(run, rows, windows, videos)
    formal = [r for r in rows if r["dataset"] in ("voc", "inria")]
    diagnostic = [r for r in rows if r["dataset"] in ("voc_tolerance", "inria_tolerance")]
    ablation = [r for r in rows if "ablation" in r["dataset"]]
    (run / "ABLATIONS.md").write_text(
        "# 固定样本消融（诊断数值容差）\n\n"
        + metric_table(ablation)
        + "\n\n配对图像 bootstrap：\n\n```json\n"
        + json.dumps(bootstrap, indent=2)
        + "\n```\n\n每组为事先固定的30张正图+20张负图，不进行参数选择；不修改生产代码。"
        + "\n原始候选与精排阶段指标见 stage2_contributions.json；覆盖率见各 results JSON。\n",
        "utf-8",
    )
    model_lines = [
        "# 真实模型与训练产物审查",
        "",
        "资源恢复 PASS：61个文件逐项通过 ZIP CRC、原解压文件及目标 SHA256 一致性校验；0个同名内容冲突。原始资源保留，ZIP备份于 data/processed/received_archives。",
        "",
        "## 模型字段与哈希",
        "",
        "详见 RESOURCE_MANIFEST.json，以下列出全部实际字段。",
        "",
    ]
    for name, value in manifest["models"].items():
        model_lines += [
            f"### {name}",
            "",
            f"SHA256: `{value['sha256']}`",
            "",
            "|字段|shape|dtype|范围/标量|有限|",
            "|---|---|---|---|---|",
        ]
        for key, v in value["fields"].items():
            model_lines.append(
                f"|{key}|{v['shape']}|{v['dtype']}|{v['value'] if v['value'] is not None else [v['min'], v['max']]}|{v['finite']}|"
            )
        model_lines.append("")
    model_lines += [
        "## 运行兼容性",
        "",
        "```json",
        json.dumps(audit, indent=2),
        "```",
        "",
        "原始真实权重与 OpenCV 实际 svmDetector 逐元素完全相同；手工点积与 OpenCV 滑窗得分误差<1e-4。二阶段手工标准化评分与现有实现一致。未训练、生成替代权重或使用测试夹具。零图像检查只在初筛用于尺寸核对；本次运行审查使用真实 walking 视频图像。",
        "",
        "特征顺序：Fine HOG(3780)、Coarse HOG(756)各自L2后拼接再次L2；Uniform LBP(1888)；LAB(252)。总计6676。LAB内部顺序为网格均值、网格标准差、4组三通道绝对差、前景3通道直方图、背景3通道直方图。评分：(features-mean)/max(std,1e-6) @ weights+bias；融合=(1-alpha)*s1+alpha*s2。std最小值约1e-6且均为正。分数均非概率。",
        "",
        "标定左右0.2095、上0.0797、下0.1252，单边非负、左右及上下之和均<1；NPZ记录989配对。推理先缩放/填充逆变换，再按原窗口宽高收缩并裁剪。二阶段在原图上按聚合后紧框逆收缩裁剪，边界裁剪会使逆变换不完全可逆。",
        "",
        "## 来源与审计边界",
        "",
        "提供者为组员，原始交付 processed.zip；训练日志称使用 INRIA Train、2416正窗口、30824最终负窗口、两轮HNM，C=.05；二阶段C=.001、alpha=.4。日志与NPZ字段一致，但没有训练输入清单、训练环境锁文件、签名或原始逐轮日志，不能独立证明这些权重的训练全过程、许可证或不存在数据重复。模型来源/再分发许可待负责人补齐。",
        "",
        "现有训练脚本只显式读取Train进行权重拟合及标定。V4留出验证按全图idx%5，但所有标准Train正裁剪先加入训练特征，可能包含验证全图中的同一人物；上游V3也已在全Train训练。因而不能称严格按原图隔离的验证。需要原图级分组与out-of-fold候选策略后才可确认，当前禁止重训。V3顺序80/20窗口切分也未提供原图/镜像分组去重证据。",
        "",
    ]
    model_lines += [
        "## 第三方与项目实现边界",
        "",
        "HOG描述符、金字塔滑窗和默认SVM来自OpenCV；训练脚本使用第三方scikit-learn LinearSVC。项目实现的是训练采样/HNM调度、参数标定、特征组合、线性评分封装、后处理及系统集成，不是从零实现SVM训练器，也不是Viola–Jones行人检测。已安装依赖的版本与许可证元数据见DEPENDENCY_LICENSES.json；组员NPZ和训练数据的独立再分发许可尚未提供。",
        "",
    ]
    (run / "MODEL_AUDIT.md").write_text("\n".join(model_lines), "utf-8")
    (run / "REPRODUCTION_REPORT.md").write_text(
        """# 历史实验与当前复核差异

## 三类证据

组员历史结果来自恢复的 pedestrian_experiments/experiment_summary.md 与 hycdocs/03、05。当前正式配置来自 pedestrian_presets.py；本轮结果只以本目录原始JSONL/JSON为准。

## 配置差异

|项目|历史离线脚本|当前正式预设|
|---|---|---|
|V3 hit_threshold|-0.8|-0.2|
|V4 hit_threshold|-0.5|-0.4|
|V5 hit_threshold|-0.4|0.0|
|V4 fused门限|保留负分用于AP，默认工作点再筛0|检测器stage2_min_score=0，外部再筛0|
|后处理|检测器内部WBC|内部WBC后再次外部WBC及score>=0|
|预处理|在Test上按AP选gaussian|固定gaussian|
|Gamma|HNM模型元数据False；二阶段HOG固定False|实际False，不仅仅读配置字段|
|alpha|模型recommended_alpha|实际约0.400000006|
|环境|Python3.13.5 / OpenCV4.13.0 / NumPy2.4.2|见environment.json|

历史选择gaussian的循环明确使用test_images和test ground_truths，因此“Test绝不参与调参”的历史文字不成立。标准化均值和标准差在二阶段内部验证时由训练特征计算，最终重拟合合并内部验证样本本身合理，但原图/人物级隔离仍不足。

本轮历史阈值消融仅在固定50张子集上复核，不冒称完整741张历史实验复现。只控制单项阈值，其他参数仍按当前预设；不能将其当作旧版本精确重放。历史AP、最佳F1、FPPW不等于本轮工作点。不同版本/硬件/线程、子集与评价实现均可能造成差异，无法仅归因某个库版本。

历史窗口使用全金字塔负窗，本轮200正窗与1000随机原尺寸负窗，分辨率只足以报告1% FPR附近；不报告1e-4 FPPW，不与历史表或原论文直接数值比较。全图AP也不与窗口AUC直接比较。“超越论文”结论缺少一致协议支持。

## 正式入口异常与诊断容差

errors/ 保存正式框越界失败及<=1e-9像素的具体浮点超界坐标。正式结果失败帧被明确标记并从条件指标中排除，不能据此声称完成250张验收。独立 *_tolerance 实验预先限定仅纠正<=1e-9像素超界，所有修正逐项记录；它不修改生产代码，不是自动降级，不计入正式系统PASS。正式视频始终运行未修改的系统入口。
""",
        "utf-8",
    )
    (run / "DATA_PROTOCOL.md").write_text(
        """# 数据清单与评价协议

INRIA：OpenIMAJ项目公开镜像 http://datasets.openimaj.org/INRIAPerson.zip 。固定种子20261202对ZIP成员名SHA256排序选150正图、100负图、200个70x134标准Test正窗；标注按文件名完整配对。仅下载所需ZIP区间，验证206、大小、CRC并记录每文件SHA256、服务器ETag和中央目录SHA256。镜像为HTTP且无发布者SHA256，因此无法提供原发布者级真实性校验；不用于模型训练。来源文档：https://openimaj.org/apidocs/org/openimaj/image/objectdetection/datasets/INRIAPersonDataset.html 。详细版本、成员名、路径、哈希见INRIA_DOWNLOAD.json。数据集使用许可需按原提供者要求核实；不提交数据。

INRIA全图标注通过现有adapter将PAS 1-based inclusive转换为0-based半开像素框；没有重新标注或缩放GT。正窗严格取70x134中心64x128，不由紧致GT拉伸。负窗固定rng20261202，每张Test负图采10个原尺寸64x128窗口，坐标保存window_negatives.json。窗口存在同源相关性，1000负窗不能可靠测量1e-4 FPR。

VOC：完全复用上一轮冻结B集250图（175正/75负），图像及GT SHA256保留；沿用diagnosis_eval.py的按分数排序、一对一IoU>=.5匹配、difficult忽略、连续插值AP、同分组阈值协议。不得视为新的最终独立测试。INRIA采用同一全图评价函数，原始框来自INRIA；不把指标称为INRIA标准行人基准的完整复现。

检测分数为SVM决策或线性融合，均非概率。AP是当前输出截断后的AP，不是放开全部负分候选的完整PR上界。完整逐GT候选覆盖率在0.1/.3/.5/.7 IoU下记录分子分母；包括所有非ignore GT。VOC的nontruncated不是完整直立人体的等价标签，occluded字段取决于原标注可用性。视频无逐帧GT，不报告其TP/FP/FN或把闪烁代理当准确率。

视频：上一轮5段各约5秒素材，见原video_inputs.json及本轮commands/中的输入SHA256。场景为街景、室内单人、无人物、采访及行走；远处/遮挡来自街景与行走。正式系统入口、主视频OpenCV线程固定1、补充街景及联合测试固定4，OpenCL关闭、相同MP4编码和原播放帧率。street与indoor各做3轮；系统吞吐含解码、复制、检测、后处理、渲染编码及JSONL回调，不含初始化/关闭，不是传感器到显示延迟。检测P50/P95来自原始逐帧嵌套计时，不能相加。图像主表固定1线程、消融固定4线程（environment_ablation.json），实际每组线程也写入configs/。图像精度实验有观察探针开销，其FPS不用于证明实时。

消融：每个数据集固定30正+20负，以id SHA256排序，结果前选定，不因效果改变。包含SVM来源、合法Gamma对照、标定、聚合、预处理、阈值、二阶段评分、限宽/尺度/步长和外部聚合。校准配对bootstrap按图重采样5000次，只对该开发子集成立。二阶段候选如果未覆盖GT，精排不能生成新框；WBC会移动框，应看逐GT覆盖变化。
""",
        "utf-8",
    )
    # Keep report assembly separate so acceptance wording can follow observed results.
    write_json(
        run / "report_inputs.json",
        {"formal": formal, "diagnostic": diagnostic, "stage2": stages, "bootstrap": bootstrap},
    )
    for path in list(Path("scripts").glob("*pedestrian*validation*.py")) + [
        Path("scripts/validate_pedestrian_models.py"),
        Path("scripts/validate_pedestrian_resources.py"),
        Path("scripts/validate_pedestrian_video.py"),
        Path("scripts/diagnosis_eval.py"),
        Path("scripts/fetch_inria_validation.py"),
        Path("scripts/inspect_pedestrian_outputs.py"),
    ]:
        destination = run / "scripts" / path.name
        destination.parent.mkdir(exist_ok=True)
        shutil.copy2(path, destination)
    write_json(
        run / "source_snapshot_sha256.json",
        {
            str(p): sha256(p)
            for p in list(Path("src").rglob("*.py")) + list((run / "scripts").glob("*.py"))
        },
    )
    print("Generated model audit, reproduction, data protocol, ablation report and charts.")


if __name__ == "__main__":
    main()
