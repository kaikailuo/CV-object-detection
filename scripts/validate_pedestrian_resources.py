"""Safely restore received artifacts without overwriting distinct existing versions."""

import argparse
import hashlib
import json
import platform
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath

import cv2
import numpy as np


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def encode(item):
        if isinstance(item, Path):
            return str(item)
        raise TypeError(f"Unsupported JSON value: {type(item).__name__}")

    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=encode), encoding="utf-8"
    )


def restore(archive: Path, extracted: Path, destination: Path, run: Path) -> dict:
    manifest = {"archive": str(archive), "archive_sha256": sha256(archive), "files": []}
    with zipfile.ZipFile(archive) as package:
        seen = set()
        for info in package.infolist():
            name = PurePosixPath(info.filename)
            if (
                name.is_absolute()
                or ".." in name.parts
                or ":" in info.filename
                or "\\" in info.filename
                or stat.S_ISLNK(info.external_attr >> 16)
                or not name.parts
                or name.parts[0] != "processed"
            ):
                raise ValueError(f"Unsafe ZIP entry: {info.filename}")
            if info.is_dir():
                continue
            relative = Path(*name.parts[1:])
            if str(relative).casefold() in seen:
                raise ValueError(f"Duplicate ZIP entry: {relative}")
            seen.add(str(relative).casefold())
            original = extracted / relative
            payload_hash = hashlib.sha256(package.read(info)).hexdigest()
            if not original.is_file() or sha256(original) != payload_hash:
                raise ValueError(f"Extracted resource differs from archive: {original}")
            target = destination / relative
            conflict = target.is_file() and sha256(target) != payload_hash
            if conflict:
                target = run / "conflicting_received_versions" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and sha256(target) != payload_hash:
                raise ValueError(f"Conflict preservation destination occupied: {target}")
            if not target.exists():
                shutil.copy2(original, target)
            assert sha256(target) == payload_hash
            manifest["files"].append(
                {
                    "source": str(original),
                    "destination": str(target),
                    "sha256": payload_hash,
                    "bytes": info.file_size,
                    "conflict": conflict,
                }
            )
    backup = destination / "received_archives" / archive.name
    backup.parent.mkdir(parents=True, exist_ok=True)
    if backup.exists() and sha256(backup) != manifest["archive_sha256"]:
        backup = backup.with_name(f"{archive.stem}_{manifest['archive_sha256'][:12]}.zip")
    if not backup.exists():
        shutil.copy2(archive, backup)
    assert sha256(backup) == manifest["archive_sha256"]
    manifest["archive_backup"] = str(backup)
    manifest["originals_retained"] = True
    return manifest


def audit(models: Path) -> dict:
    result = {}
    for path in sorted(models.glob("*.npz")):
        fields = {}
        with np.load(path, allow_pickle=False) as data:
            for key in data.files:
                value = data[key]
                numeric = value.dtype.kind in "biufc"
                fields[key] = {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "finite": bool(np.isfinite(value).all()) if numeric else None,
                    "min": float(value.min()) if numeric else None,
                    "max": float(value.max()) if numeric else None,
                    "value": value.tolist() if value.size < 10 else None,
                }
        result[path.name] = {"sha256": sha256(path), "fields": fields}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    manifest = restore(
        Path("processed.zip"), Path("processed/processed"), Path("data/processed"), args.run
    )
    manifest["models"] = audit(Path("data/processed/pedestrian_models"))
    manifest["environment"] = {
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    write_json(args.run / "RESOURCE_MANIFEST.json", manifest)
    print(f"Verified {len(manifest['files'])} restored files; originals retained.")


if __name__ == "__main__":
    main()
