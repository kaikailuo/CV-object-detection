"""Download documented sources and prepare configured training datasets."""

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from src.configuration import load_config, project_path


def download(url: str, destination: Path, expected_sha256: str | None = None):
    if destination.exists():
        raise FileExistsError(f"Refusing to replace existing source: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    if partial.exists():
        raise FileExistsError(f"Existing partial download: {partial}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("xb") as stream:
            shutil.copyfileobj(response, stream)
        if expected_sha256 and hashlib.sha256(partial.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError(f"Source archive hash mismatch: {url}")
        partial.rename(destination)
    finally:
        partial.unlink(missing_ok=True)


def prepare_cbcl(archive_path: Path, output: Path, settings: dict):
    """Extract only the fixed CBCL data subtree, never the mirror's algorithm code."""
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if digest != settings["archive_sha256"]:
        raise ValueError("CBCL mirror archive hash differs from the documented version")
    if output.exists():
        raise FileExistsError(f"Choose a new CBCL root: {output}")
    prefix = settings["archive_prefix"]
    selected = []
    with zipfile.ZipFile(archive_path) as archive:
        for entry in archive.infolist():
            if not entry.filename.startswith(prefix) or entry.is_dir():
                continue
            relative = PurePosixPath(entry.filename[len(prefix) :])
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or "\\" in str(relative)
                or ":" in str(relative)
            ):
                raise ValueError("Unsafe CBCL archive path")
            if str(relative) != "README" and not (
                len(relative.parts) == 3
                and relative.parts[0] in {"train", "test"}
                and relative.parts[1] in {"face", "non-face"}
                and relative.suffix == ".pgm"
            ):
                continue
            selected.append((entry, relative))
        if not selected:
            raise ValueError("CBCL data subtree missing in archive")
        output.mkdir(parents=True)
        for entry, relative in selected:
            destination = output.joinpath(*relative.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "download-cbcl",
            "prepare-cbcl",
            "download-mit-cmu",
            "prepare-mit-cmu",
            "prepare-haar",
            "inspect-inria",
        ),
    )
    parser.add_argument("--config", type=Path, help="dataset.json")
    parser.add_argument("--face-config", type=Path)
    parser.add_argument("--preset")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        settings = load_config("dataset", args.config)
        datasets = settings["datasets"]
        if args.command in {"download-cbcl", "prepare-cbcl"}:
            cbcl = datasets["cbcl"]
            destination = args.output or project_path(cbcl["root"], args.config)
            archive = args.archive or destination.parent / "cbcl-mirror.zip"
            if args.command == "download-cbcl":
                download(cbcl["download_url"], archive, cbcl["archive_sha256"])
            prepare_cbcl(archive, destination, cbcl)
        elif args.command in {"download-mit-cmu", "prepare-mit-cmu"}:
            mit = datasets["mit_cmu"]
            raw = project_path(mit["raw"], args.config)
            if args.command == "download-mit-cmu":
                for filename in mit["files"]:
                    download(mit["source_url"] + filename, raw / filename)
            else:
                from .mit_cmu import prepare_mit_cmu

                output = args.output or project_path(mit["prepared"], args.config)
                prepare_mit_cmu(raw / "images.tar", raw / "list.html", output)
        elif args.command == "prepare-haar":
            from .haar_preparation import prepare

            output = args.output or project_path(
                settings["haar_preparation"]["output"], args.config
            )
            prepare(output, args.config, args.face_config, args.preset)
        else:
            from .inria_person import (
                configured_full_images,
                configured_positive_crops,
            )

            root = project_path(datasets["inria"]["root"], args.config)
            print(
                json.dumps(
                    {
                        "train_images": len(
                            configured_full_images(root, datasets["inria"], "Train")
                        ),
                        "train_crops": len(
                            configured_positive_crops(root, datasets["inria"], "Train")
                        ),
                    }
                )
            )
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
