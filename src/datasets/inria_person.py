"""INRIA Person 行人检测数据集适配器。

本模块负责解析 INRIA Person 数据集（Dalal & Triggs, CVPR 2005）的
PASannotation 1.00 文本标注文件，并将其统一转换为仓库核心协议定义的
``GroundTruth`` / ``GroundTruthObject`` / ``BoundingBox`` 数据结构，
同时提供全图评测划分（Test / Train 正负样本）与标准裁剪正样本窗口加载工具。

坐标契约说明：
- INRIA PASannotation 原始边界框采用 1-based inclusive 像素坐标 `(Xmin, Ymin) - (Xmax, Ymax)`；
- 本仓库核心协议采用 0-based half-open 像素区间 `[x1, x2) x [y1, y2)`；
- 转换时对极少数原始文本中存在 `0` 起点或越界 1 像素的历史标注瑕疵做安全裁剪，
  保证所有返回的 ``BoundingBox`` 均严格满足非负、正面积与图像边界约束。
"""

from __future__ import annotations

import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.core.models import (
    BoundingBox,
    GroundTruth,
    GroundTruthObject,
    Image,
)
from src.visualization.opencv_renderer import read_image


def read_inria_image(path: Path) -> Image:
    """读取 INRIA 图像文件，自动兼容中文路径及老旧 zlib 窗口头的 PNG 裁剪样本。

    说明：INRIA 官方提供的 ``70X134H96`` 与 ``96X160H96`` 裁剪 PNG 由早期工具生成，
    其 zlib 头字节（``0x48``）声明的滑窗小于实际回溯距离，新版 libpng 会拒绝解码。
    本函数仅在检测到该非标准 zlib 头时，使用 Python 标准库 ``zlib`` 在内存中无损重打包
    IDAT 流，再交由 OpenCV 解码，确保像素与原始图像逐比特一致且零额外依赖。
    """
    raw = path.read_bytes()
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        pos = 8
        needs_zlib_repack = False
        while pos + 12 <= len(raw):
            chunk_len = struct.unpack(">I", raw[pos : pos + 4])[0]
            chunk_type = raw[pos + 4 : pos + 8]
            if chunk_type == b"IDAT" and chunk_len >= 2:
                if raw[pos + 8] != 0x78:
                    needs_zlib_repack = True
                break
            pos += 12 + chunk_len
        if needs_zlib_repack:
            pos = 8
            rebuilt: list[bytes] = [raw[:8]]
            idat_chunks: list[bytes] = []
            idat_slot: int | None = None
            while pos + 12 <= len(raw):
                chunk_len = struct.unpack(">I", raw[pos : pos + 4])[0]
                chunk_type = raw[pos + 4 : pos + 8]
                chunk_data = raw[pos + 8 : pos + 8 + chunk_len]
                if chunk_type == b"IDAT":
                    if idat_slot is None:
                        idat_slot = len(rebuilt)
                        rebuilt.append(b"")
                    idat_chunks.append(chunk_data)
                else:
                    rebuilt.append(raw[pos : pos + 12 + chunk_len])
                pos += 12 + chunk_len
            if idat_slot is not None:
                zstream = b"".join(idat_chunks)
                raw_pixels = zlib.decompress(zstream[2:], wbits=-15)
                repacked = zlib.compress(raw_pixels, level=1)
                crc = zlib.crc32(b"IDAT" + repacked) & 0xFFFFFFFF
                rebuilt[idat_slot] = (
                    struct.pack(">I", len(repacked)) + b"IDAT" + repacked + struct.pack(">I", crc)
                )
                raw = b"".join(rebuilt)
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"无法解码 INRIA 图像：{path}")
            return image
    return read_image(path)


# 匹配图像文件名：Image filename : "Test/pos/crop001501.png"
_FILENAME_PATTERN = re.compile(r'^\s*Image filename\s*:\s*"([^"]+)"', re.MULTILINE)
# 匹配图像尺寸：Image size (X x Y x C) : 640 x 480 x 3
_SIZE_PATTERN = re.compile(
    r"^\s*Image size\s*\(\s*X\s*x\s*Y\s*x\s*C\s*\)\s*:\s*(\d+)\s*x\s*(\d+)\s*x\s*(\d+)",
    re.MULTILINE,
)
# 匹配目标边界框行：
# Bounding box for object 1 "PASperson" (Xmin, Ymin) - (Xmax, Ymax) : (123, 45) - (234, 412)
_BBOX_PATTERN = re.compile(
    r'^\s*Bounding box for object\s+\d+\s+"([^"]+)"\s*'
    r"\(\s*Xmin\s*,\s*Ymin\s*\)\s*-\s*\(\s*Xmax\s*,\s*Ymax\s*\)\s*:\s*"
    r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)\s*-\s*"
    r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)",
    re.MULTILINE,
)

# 支持读取的常见图像扩展名
_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".ppm", ".tif", ".tiff")


@dataclass(frozen=True)
class InriaSample:
    """INRIA 全图级样本描述结构，封装图像路径、标注路径及标准化真值。"""

    image_id: str
    image_path: Path
    annotation_path: Path | None
    is_positive: bool
    ground_truth: GroundTruth


def _normalize_inria_class_name(raw_label: str) -> str:
    """将 INRIA 标注中的各类行人标签统一映射为系统内部类别名称 ``person``。"""
    lowered = raw_label.strip().lower()
    if "person" in lowered or "pedestrian" in lowered:
        return "person"
    return raw_label.strip()


def parse_inria_annotation(
    text: str,
    *,
    image_width: int | None = None,
    image_height: int | None = None,
    fallback_filename: str | None = None,
) -> GroundTruth:
    """解析 INRIA PASannotation 1.00 文本内容为仓库统一 ``GroundTruth``。

    参数：
        text: 标注文件完整文本内容。
        image_width: 可选外部实测图像宽度；传入时优先用于边界校验。
        image_height: 可选外部实测图像高度；传入时优先用于边界校验。
        fallback_filename: 当文本缺失 ``Image filename`` 字段时使用的备选文件名。
    """
    filename_match = _FILENAME_PATTERN.search(text)
    if filename_match is not None:
        raw_filename = Path(filename_match.group(1)).name
    elif fallback_filename is not None:
        raw_filename = fallback_filename
    else:
        raise ValueError("INRIA 标注缺少 Image filename 字段")

    size_match = _SIZE_PATTERN.search(text)
    if image_width is not None and image_height is not None:
        width, height = image_width, image_height
    elif size_match is not None:
        width = int(size_match.group(1))
        height = int(size_match.group(2))
    else:
        raise ValueError(f"INRIA 标注缺少图像尺寸信息：{raw_filename}")

    if width < 1 or height < 1:
        raise ValueError(f"图像尺寸必须为正整数，当前为 {width}x{height}")

    objects: list[GroundTruthObject] = []
    for match in _BBOX_PATTERN.finditer(text):
        raw_label = match.group(1)
        xmin = float(match.group(2))
        ymin = float(match.group(3))
        xmax = float(match.group(4))
        ymax = float(match.group(5))

        # INRIA 为 1-based inclusive 标注，转换为 0-based half-open 区间 [x1, x2) x [y1, y2)；
        # 同时兼容极少数历史标注中 xmin/ymin=0 或 xmax/ymax 越界 1px 的情况，裁剪至合法图像范围。
        x1 = max(0.0, xmin - 1.0)
        y1 = max(0.0, ymin - 1.0)
        x2 = min(float(width), xmax)
        y2 = min(float(height), ymax)
        if x2 <= x1 or y2 <= y1:
            continue
        bbox = BoundingBox(x1, y1, x2, y2)
        bbox.validate_bounds(width, height)
        objects.append(
            GroundTruthObject(
                class_name=_normalize_inria_class_name(raw_label),
                bbox=bbox,
            )
        )

    return GroundTruth(
        image_id=Path(raw_filename).stem,
        filename=raw_filename,
        width=width,
        height=height,
        objects=tuple(objects),
    )


def load_inria_annotation(
    path: Path,
    *,
    image_width: int | None = None,
    image_height: int | None = None,
) -> GroundTruth:
    """从磁盘路径加载并解析 INRIA PASannotation 文本文件。"""
    # INRIA 原始标注包含欧洲姓名字符，使用 latin-1 可避免 UTF-8 解码异常
    text = path.read_text(encoding="latin-1")
    return parse_inria_annotation(
        text,
        image_width=image_width,
        image_height=image_height,
        fallback_filename=f"{path.stem}.png",
    )


def _find_matching_image(image_dir: Path, stem: str) -> Path | None:
    """在指定目录中根据文件名主干查找对应图片文件。"""
    for ext in _IMAGE_EXTENSIONS:
        candidate = image_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def _list_image_files(directory: Path) -> list[Path]:
    """按文件名升序列出目录中的所有图像文件，保证样本顺序完全确定。"""
    if not directory.is_dir():
        return []
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS),
        key=lambda p: p.name,
    )


def _resolve_positive_image_dir(dataset_root: Path, split: str) -> Path:
    """兼容不同镜像中的正样本目录命名（pos 或 images）。"""
    for subdir_name in ("pos", "images"):
        candidate = dataset_root / split / subdir_name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"在 {dataset_root / split} 下未找到正样本图像目录（尝试了 pos 与 images）"
    )


def load_inria_full_image_split(
    dataset_root: Path,
    split: str = "Test",
    *,
    include_negatives: bool = True,
    positive_dir: Path | None = None,
    annotation_dir: Path | None = None,
    negative_dir: Path | None = None,
) -> list[InriaSample]:
    """加载 INRIA Person 完整图像测试或训练划分。

    参数：
        dataset_root: 解压后的 ``INRIAPerson`` 根目录。
        split: 划分名称，通常为 ``"Test"`` 或 ``"Train"``。
        include_negatives: 是否包含无行人负样本全图（``<split>/neg``）。

    返回：
        按正样本优先、文件名字典序排列的 ``InriaSample`` 列表。
    """
    pos_img_dir = positive_dir or _resolve_positive_image_dir(dataset_root, split)
    ann_dir = annotation_dir or dataset_root / split / "annotations"
    if not ann_dir.is_dir():
        raise FileNotFoundError(f"未找到标注目录：{ann_dir}")

    samples: list[InriaSample] = []
    pos_images = _list_image_files(pos_img_dir)
    for img_path in pos_images:
        ann_path = ann_dir / f"{img_path.stem}.txt"
        if not ann_path.is_file():
            raise FileNotFoundError(f"正样本图像 {img_path.name} 缺少对应标注：{ann_path}")
        # 读取真实图像尺寸（使用支持中文路径与老旧 PNG 的 read_inria_image），避免文本与真实像素偏差
        image = read_inria_image(img_path)
        height, width = image.shape[:2]
        gt = load_inria_annotation(ann_path, image_width=width, image_height=height)
        samples.append(
            InriaSample(
                image_id=f"{split}/pos/{img_path.stem}",
                image_path=img_path,
                annotation_path=ann_path,
                is_positive=True,
                ground_truth=gt,
            )
        )

    if include_negatives:
        neg_dir = negative_dir or dataset_root / split / "neg"
        if not neg_dir.is_dir():
            raise FileNotFoundError(f"未找到负样本目录：{neg_dir}")
        for img_path in _list_image_files(neg_dir):
            image = read_inria_image(img_path)
            height, width = image.shape[:2]
            gt = GroundTruth(
                image_id=img_path.stem,
                filename=img_path.name,
                width=width,
                height=height,
                objects=(),
            )
            samples.append(
                InriaSample(
                    image_id=f"{split}/neg/{img_path.stem}",
                    image_path=img_path,
                    annotation_path=None,
                    is_positive=False,
                    ground_truth=gt,
                )
            )

    return samples


def load_inria_cropped_positive_windows(dataset_root: Path, split: str = "Test") -> list[Path]:
    """加载 INRIA 标准化行人裁剪正样本图像路径列表（用于窗口级训练与 FPPW 评测）。

    - ``Test`` 对应 ``70X134H96/Test/pos``（70×134，中心 64×128 为标准窗口）；
    - ``Train`` 对应 ``96X160H96/Train/pos``（96×160，中心 64×128 为标准窗口）。
    """
    if split == "Test":
        crop_dir = dataset_root / "70X134H96" / "Test" / "pos"
    elif split == "Train":
        crop_dir = dataset_root / "96X160H96" / "Train" / "pos"
    else:
        raise ValueError(f"不支持的划分名称：{split!r}，仅支持 'Test' 或 'Train'")

    if not crop_dir.is_dir():
        raise FileNotFoundError(f"未找到裁剪正样本目录：{crop_dir}")
    return _list_image_files(crop_dir)


def extract_center_64x128(image: Image) -> Image:
    """从 INRIA 裁剪正样本（如 70×134 或 96×160）提取中心标准 64×128 窗口。

    Dalal & Triggs (2005) 规定测试与训练正样本窗口中心对齐为宽 64、高 128，
    四周分别保留了 3px（测试集）或 16px（训练集）边界上下文以防止梯度截断效应。
    """
    height, width = image.shape[:2]
    if width >= 64 and height >= 128:
        start_x = (width - 64) // 2
        start_y = (height - 128) // 2
        return image[start_y : start_y + 128, start_x : start_x + 64].copy()
    return cv2.resize(image, (64, 128), interpolation=cv2.INTER_LINEAR)


def configured_full_images(
    dataset_root: Path, definition: dict, split: str, *, include_negatives=True
):
    """Apply dataset.json layout at the adapter boundary."""
    prefix = "train" if split == "Train" else "test"
    positive = definition[f"{prefix}_positive"]
    candidates = positive if isinstance(positive, list) else [positive]
    directory = next((dataset_root / p for p in candidates if (dataset_root / p).is_dir()), None)
    if directory is None:
        raise FileNotFoundError(f"Configured {split} positive directory missing: {candidates}")
    return load_inria_full_image_split(
        dataset_root,
        definition[f"{prefix}_split"],
        include_negatives=include_negatives,
        positive_dir=directory,
        annotation_dir=dataset_root / definition[f"{prefix}_annotations"],
        negative_dir=dataset_root / definition[f"{prefix}_negative"],
    )


def configured_positive_crops(dataset_root: Path, definition: dict, split="Train"):
    prefix = "train" if split == "Train" else "test"
    directory = dataset_root / definition[f"{prefix}_cropped_positive"]
    paths = _list_image_files(directory)
    if not paths:
        raise FileNotFoundError(f"Configured positive crop directory empty or missing: {directory}")
    return paths
