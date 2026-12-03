"""Fetch a deterministic Test subset via bounded ZIP ranges from the OpenIMAJ mirror."""

import argparse
import io
import json
import struct
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from validate_pedestrian_resources import sha256, write_json

URL = "http://datasets.openimaj.org/INRIAPerson.zip"


def get_range(start: int, end: int) -> bytes:
    request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=40) as response:
                if response.status != 206:
                    raise OSError("Server did not honor bounded range")
                data = response.read(end - start + 2)
                if len(data) != end - start + 1:
                    raise OSError("Unexpected range length")
                return data
        except (urllib.error.URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(attempt + 1)
    raise AssertionError("Unreachable")


def rank(name: str) -> str:
    import hashlib

    return hashlib.sha256(f"20261202:{name}".encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    with urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"), timeout=30) as r:
        size = int(r.headers["Content-Length"])
        headers = dict(r.headers)
    tail = get_range(size - 65536, size - 1)
    end_record = tail[tail.rfind(b"PK\x05\x06") :]
    eocd = struct.unpack("<4s4H2LH", end_record[:22])
    cd_size, offset = eocd[5:7]
    central = get_range(offset, offset + cd_size - 1)
    # zipfile compensates for the omitted prefix; restore offsets for range reads below.
    with zipfile.ZipFile(io.BytesIO(central + end_record)) as package:
        infos = package.infolist()
    for info in infos:
        info.header_offset += offset
    groups = {}
    for key, prefix, count in [
        ("positive", "INRIAPerson/Test/pos/", 150),
        ("negative", "INRIAPerson/Test/neg/", 100),
        ("window", "INRIAPerson/70X134H96/Test/pos/", 200),
    ]:
        candidates = [
            i
            for i in infos
            if i.filename.startswith(prefix)
            and Path(i.filename).suffix.lower() in {".png", ".jpg", ".ppm"}
        ]
        groups[key] = sorted(candidates, key=lambda i: rank(i.filename))[:count]
        if len(groups[key]) != count:
            raise ValueError(f"Incomplete source group: {key}")
    annotations = {
        Path(i.filename).stem: i
        for i in infos
        if i.filename.startswith("INRIAPerson/Test/annotations/") and i.filename.endswith(".txt")
    }
    selection = sum(groups.values(), [])
    selection += [annotations[Path(i.filename).stem] for i in groups["positive"]]
    dest = args.run / "inria_subset"

    def download(info: zipfile.ZipInfo) -> dict:
        relative = PurePosixPath(info.filename)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe member")
        path = dest.joinpath(*relative.parts)
        if not path.exists():
            start = info.header_offset
            header = get_range(start, start + 29)
            fields = struct.unpack("<4s5H3L2H", header)
            if fields[0] != b"PK\x03\x04":
                raise ValueError("Invalid local ZIP header")
            payload_start = start + 30 + fields[-2] + fields[-1]
            compressed = get_range(payload_start, payload_start + info.compress_size - 1)
            if info.compress_type == zipfile.ZIP_DEFLATED:
                data = zlib.decompress(compressed, -15)
            elif info.compress_type == zipfile.ZIP_STORED:
                data = compressed
            else:
                raise ValueError("Unsupported compression")
            if len(data) != info.file_size or zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
                raise ValueError("ZIP CRC verification failed")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        else:
            data = path.read_bytes()
            if len(data) != info.file_size or zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
                raise ValueError(f"Cached member failed CRC: {path}")
        return {
            "member": info.filename,
            "path": str(path),
            "sha256": sha256(path),
            "crc32": info.CRC,
            "bytes": info.file_size,
        }

    records = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for index, result in enumerate(pool.map(download, selection)):
            records.append(result)
            if index % 25 == 0:
                print(f"INRIA verified {index + 1}/{len(selection)}", flush=True)
    write_json(
        args.run / "INRIA_DOWNLOAD.json",
        {
            "url": URL,
            "headers": headers,
            "archive_size": size,
            "central_directory_sha256": __import__("hashlib").sha256(central).hexdigest(),
            "selection_seed": 20261202,
            "groups": {k: len(v) for k, v in groups.items()},
            "integrity_limit": (
                "HTTP mirror; ZIP CRC and local SHA256, no publisher SHA256 available"
            ),
            "files": records,
        },
    )
    print(json.dumps({k: len(v) for k, v in groups.items()}), flush=True)


if __name__ == "__main__":
    main()
