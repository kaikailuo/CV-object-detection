"""Prepare the complete frozen INRIA Test split, reusing CRC-verified cached files."""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import logging
import struct
import urllib.request
import zipfile
import zlib
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/algorithm_validation/20261203_validation_01/pedestrian_inria"
CACHE = ROOT / "data/processed/pedestrian_model_validation/20261202_models_01/inria_subset"
URL = "http://datasets.openimaj.org/INRIAPerson.zip"


def fetch(start: int, end: int) -> bytes:
    request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                data = response.read(end - start + 2)
                if response.status != 206 or len(data) != end - start + 1:
                    raise OSError("Invalid bounded ZIP response")
                return data
        except (OSError, TimeoutError):
            if attempt == 2:
                raise
    raise AssertionError


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.FileHandler(OUT / "data_prepare.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    with urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"), timeout=30) as r:
        size = int(r.headers["Content-Length"])
        headers = dict(r.headers)
    tail = fetch(size - 65536, size - 1)
    end_record = tail[tail.rfind(b"PK\x05\x06") :]
    fields = struct.unpack("<4s4H2LH", end_record[:22])
    cd_size, offset = fields[5:7]
    central = fetch(offset, offset + cd_size - 1)
    (OUT / "zip_central_directory.bin").write_bytes(central)
    with zipfile.ZipFile(io.BytesIO(central + end_record)) as z:
        infos = z.infolist()
    for info in infos:
        info.header_offset += offset
    prefixes = (
        "INRIAPerson/Test/pos/",
        "INRIAPerson/Test/neg/",
        "INRIAPerson/Test/annotations/",
        "INRIAPerson/70X134H96/Test/pos/",
    )
    selection = [
        i
        for i in infos
        if not i.is_dir()
        and i.filename.startswith(prefixes)
        and Path(i.filename).suffix.lower() in {".png", ".jpg", ".ppm", ".txt"}
    ]
    groups = {p: sum(i.filename.startswith(p) for i in selection) for p in prefixes}
    if list(groups.values()) != [288, 453, 288, 1126]:
        raise ValueError(f"Unexpected complete Test counts: {groups}")
    logging.info("Selected %s", groups)

    def download(info: zipfile.ZipInfo) -> dict:
        parts = PurePosixPath(info.filename).parts
        if ".." in parts or PurePosixPath(info.filename).is_absolute():
            raise ValueError("Unsafe member")
        target = OUT.joinpath("dataset", *parts)
        cache = CACHE.joinpath(*parts)
        source = "download"
        if target.exists():
            data = target.read_bytes()
            source = "verified_existing"
        elif cache.exists():
            data = cache.read_bytes()
            source = "prior_subset"
        else:
            start = info.header_offset
            raw = fetch(
                start,
                min(
                    size - 1,
                    start
                    + 30
                    + len(info.filename.encode())
                    + len(info.extra)
                    + info.compress_size
                    + 1024,
                ),
            )
            local = struct.unpack("<4s5H3L2H", raw[:30])
            if local[0] != b"PK\x03\x04":
                raise ValueError("Invalid local ZIP header")
            data_start = 30 + local[-2] + local[-1]
            packed = raw[data_start : data_start + info.compress_size]
            data = zlib.decompress(packed, -15) if info.compress_type == 8 else packed
        if len(data) != info.file_size or zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
            raise ValueError(f"CRC mismatch: {info.filename}")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return {
            "member": info.filename,
            "path": target.relative_to(ROOT).as_posix(),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "crc32": info.CRC,
            "obtained": source,
        }

    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for i, record in enumerate(pool.map(download, selection)):
            records.append(record)
            if i % 100 == 0:
                logging.info("Verified %d/%d", i + 1, len(selection))
    manifest = {
        "url": URL,
        "original_dataset_site": "https://pascal.inrialpes.fr/data/human/",
        "headers": headers,
        "archive_bytes": size,
        "groups": groups,
        "central_directory_sha256": hashlib.sha256(central).hexdigest(),
        "integrity": "HTTP mirror ZIP CRC32 and local SHA256; no publisher checksum",
        "license": (
            "unknown; original use/research and redistribution restrictions pending verification"
        ),
        "files": records,
    }
    (OUT / "DATA_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logging.info("COMPLETE %d files", len(records))


if __name__ == "__main__":
    main()
