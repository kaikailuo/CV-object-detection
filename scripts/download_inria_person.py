"""下载、解压并校验 INRIA Person 行人检测数据集的脚本。

本脚本从公开镜像下载完整的 INRIA Person 数据集压缩包到 ``data/raw/INRIAPerson_archive.zip``，
解压至 ``data/raw/INRIAPerson/``，并自动检查训练集与测试集关键目录的文件数量，
同时抽样读取原始 PASannotation 标注文件以验证格式与图像尺寸。
所有状态与结果均以自然语言中文输出。
"""

from __future__ import annotations

import argparse
import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path

from cv_object_detection.visualization.opencv_renderer import read_image

# 仓库根目录（scripts/ 的上一级目录）
REPO_ROOT = Path(__file__).resolve().parents[1]

# 已验证可访问的 INRIA Person 数据集公开归档下载地址（包含完整 Train / Test 原始目录树）
DEFAULT_DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/hanxunyu828/inriaperson"
EXPECTED_ARCHIVE_BYTES = 1008673570

# 预期的关键子目录及文献记录的标准样本数量，用于自动核对数据完整性
EXPECTED_SUBDIRS: tuple[tuple[str, tuple[str, ...], int], ...] = (
    ("测试集正样本全图", ("Test/images", "Test/pos"), 288),
    ("测试集全图标注", ("Test/annotations",), 288),
    ("测试集负样本全图", ("Test/neg",), 453),
    ("测试集裁剪正样本窗口 (70x134, 中心 64x128)", ("70X134H96/Test/pos",), 1126),
    ("训练集正样本全图", ("Train/pos", "Train/images"), 614),
    ("训练集全图标注", ("Train/annotations",), 614),
    ("训练集负样本全图", ("Train/neg",), 1218),
    ("训练集裁剪正样本窗口 (96x160, 中心 64x128)", ("96X160H96/Train/pos",), 2416),
)

logger = logging.getLogger(__name__)


def _count_files(directory: Path) -> int:
    """统计指定目录下的普通文件数量（忽略隐藏元数据文件）。"""
    if not directory.is_dir():
        return 0
    return sum(
        1 for item in directory.iterdir() if item.is_file() and not item.name.startswith(".")
    )


def _resolve_existing_subdir(dataset_root: Path, candidates: tuple[str, ...]) -> Path | None:
    """按候选路径顺序查找实际存在的子目录。"""
    for rel in candidates:
        candidate = dataset_root / rel
        if candidate.is_dir():
            return candidate
    return None


def download_archive(url: str, archive_path: Path, *, force: bool = False) -> None:
    """流式下载数据集压缩包，支持断点跳过并在终端汇报自然语言进度。"""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if archive_path.is_file() and not force:
        size_mb = archive_path.stat().st_size / (1024 * 1024)
        if archive_path.stat().st_size >= EXPECTED_ARCHIVE_BYTES * 0.99:
            logger.info(
                "检测到本地压缩包已完整存在：%s（约 %.2f MB），跳过下载。",
                archive_path,
                size_mb,
            )
            return
        logger.warning("本地压缩包大小异常（%.2f MB），将重新下载。", size_mb)

    temp_path = archive_path.with_suffix(".zip.part")
    logger.info("开始从公开镜像下载 INRIA Person 数据集：%s", url)
    with urllib.request.urlopen(url, timeout=60) as response:
        total_header = response.headers.get("Content-Length")
        total_bytes = int(total_header) if total_header and total_header.isdigit() else 0
        downloaded = 0
        next_report_percent = 10
        chunk_size = 1024 * 1024  # 每次读取 1 MB

        with temp_path.open("wb") as out_file:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                out_file.write(chunk)
                downloaded += len(chunk)
                if total_bytes > 0:
                    percent = int(downloaded * 100 / total_bytes)
                    if percent >= next_report_percent:
                        logger.info(
                            "下载进度：%d%%（已下载 %.1f MB / 共 %.1f MB）",
                            percent,
                            downloaded / (1024 * 1024),
                            total_bytes / (1024 * 1024),
                        )
                        next_report_percent += 10
                elif downloaded % (50 * 1024 * 1024) < chunk_size:
                    logger.info("已下载 %.1f MB...", downloaded / (1024 * 1024))

    temp_path.replace(archive_path)
    logger.info(
        "数据集压缩包下载完成：%s（总计 %.2f MB）。",
        archive_path,
        archive_path.stat().st_size / (1024 * 1024),
    )


def extract_archive(archive_path: Path, dataset_root: Path, *, force: bool = False) -> None:
    """将 ZIP 压缩包安全解压到目标目录，并自动消除多余的嵌套顶层目录。"""
    if dataset_root.is_dir() and (dataset_root / "Test").is_dir() and not force:
        logger.info("检测到数据集目录已解压且结构完整：%s，跳过解压。", dataset_root)
        return

    if force and dataset_root.exists():
        logger.info("按 --force 参数清理旧目录后重新解压：%s", dataset_root)
        shutil.rmtree(dataset_root)

    # 先解压到固定语义临时目录，再检查顶层是否已包含 INRIAPerson/ 文件夹
    staging_dir = dataset_root.parent / "_inria_extract_staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    logger.info("正在解压归档文件至临时目录，请稍候...")
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(staging_dir)

    nested_root = staging_dir / "INRIAPerson"
    if nested_root.is_dir() and (nested_root / "Test").is_dir():
        if dataset_root.exists():
            shutil.rmtree(dataset_root)
        nested_root.rename(dataset_root)
        shutil.rmtree(staging_dir, ignore_errors=True)
    else:
        if dataset_root.exists():
            shutil.rmtree(dataset_root)
        staging_dir.rename(dataset_root)

    logger.info("数据集解压完成，目录位于：%s", dataset_root)


def verify_and_summarize(dataset_root: Path) -> bool:
    """核验 INRIA Person 各关键子目录的文件数、抽样标注和图像分辨率，并打印中文总结。"""
    print("\n================ INRIA Person 数据集完整性校验报告 ================")
    print(f"数据集根目录：{dataset_root}")
    all_matched = True
    for desc, candidates, expected in EXPECTED_SUBDIRS:
        found = _resolve_existing_subdir(dataset_root, candidates)
        if found is None:
            print(f"- [缺失] {desc}：未找到目录（尝试路径：{', '.join(candidates)}）")
            all_matched = False
            continue
        actual = _count_files(found)
        status = "符合预期" if actual == expected else f"数量差异（预期 {expected}）"
        if actual != expected:
            all_matched = False
        rel_path = found.relative_to(dataset_root)
        print(f"- {desc}（{rel_path}）：共 {actual} 个文件 —— {status}")

    # 随机抽取（按排序首尾各取 1 份，保证确定性）2 份测试集标注核验格式与图片尺寸
    ann_dir = dataset_root / "Test" / "annotations"
    img_dir = _resolve_existing_subdir(dataset_root, ("Test/images", "Test/pos"))
    if ann_dir.is_dir() and img_dir is not None:
        ann_files = sorted(p for p in ann_dir.iterdir() if p.is_file() and p.suffix == ".txt")
        sample_files = [ann_files[0], ann_files[-1]] if len(ann_files) >= 2 else ann_files
        print("\n---------------- 抽样标注与图像读取验证 ----------------")
        for ann_path in sample_files:
            content = ann_path.read_text(encoding="latin-1")
            lines = [line.strip() for line in content.splitlines() if line.strip()]
            bbox_lines = [line for line in lines if line.startswith("Bounding box for object")]
            # 查找对应图像文件（INRIA 原始测试图通常为 .png，部分镜像可能为 .jpg）
            matching_img = None
            for ext in (".png", ".jpg", ".jpeg", ".bmp"):
                candidate = img_dir / f"{ann_path.stem}{ext}"
                if candidate.is_file():
                    matching_img = candidate
                    break
            if matching_img is not None:
                image = read_image(matching_img)
                h, w = image.shape[:2]
                img_desc = f"{matching_img.name}，实测图像尺寸 宽={w} x 高={h}"
            else:
                img_desc = "未找到对应图片"
            print(f"- 标注样本 {ann_path.name}（{img_desc}）：包含 {len(bbox_lines)} 条边界框记录")
            for bbox_line in bbox_lines[:2]:
                print(f"  示例行：{bbox_line}")

    print("====================================================================\n")
    return all_matched


def main() -> None:
    """命令行主入口：解析参数并执行下载、解压与核验。"""
    parser = argparse.ArgumentParser(description="下载并校验 INRIA Person 行人检测数据集")
    parser.add_argument(
        "--url",
        default=DEFAULT_DOWNLOAD_URL,
        help="数据集归档下载地址（默认使用可免登录直连下载的公开镜像）",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=REPO_ROOT / "data/raw/INRIAPerson_archive.zip",
        help="本地压缩包保存路径",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data/raw/INRIAPerson",
        help="数据集解压后的根目录路径",
    )
    parser.add_argument("--force-download", action="store_true", help="强制重新下载压缩包")
    parser.add_argument("--force-extract", action="store_true", help="强制重新解压目录")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    download_archive(args.url, args.archive, force=args.force_download)
    extract_archive(args.archive, args.output, force=args.force_extract)
    ok = verify_and_summarize(args.output)
    if ok:
        logger.info("INRIA Person 数据集全部目录数量与格式核验通过！")
    else:
        logger.warning("部分目录文件数与标准预期存在差异，请检查上方校验报告。")


if __name__ == "__main__":
    main()
