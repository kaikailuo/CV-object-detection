"""Bounded single-owner acquisition of face-validation video sources."""

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path("data/processed/algorithm_validation/20261203_validation_01/face_e2e")
SOURCES = {
    "interview_new": "Entrevista 02.webm",
    "interview_new2": "Entrevista (Parte 1).webm",
    "water_negative": "Water.webm",
    "building_negative": "Pontifical Academy of Sciences, Vatican City - building (video).ogv",
    "lifts_negative": "2012 11 110071 (t1) - video - lifts.webm",
}


def get(url):
    return urllib.request.urlopen(
        urllib.request.Request(
            url, headers={"User-Agent": "CV-course-validation/1.0 (local educational research)"}
        ),
        timeout=45,
    )


def main():
    out = ROOT / "sources"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--only")
    args = parser.parse_args()
    for key, title in SOURCES.items():
        if args.only and key != args.only:
            continue
        query = urllib.parse.urlencode(
            dict(
                action="query",
                format="json",
                prop="imageinfo",
                iiprop="url|extmetadata|size",
                titles="File:" + title,
            )
        )
        api = "https://commons.wikimedia.org/w/api.php?" + query
        try:
            with get(api) as r:
                meta = json.load(r)
            (out / f"{key}_metadata.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8"
            )
            info = next(iter(meta["query"]["pages"].values()))["imageinfo"][0]
            target = out / (key + Path(title).suffix)
            if not target.exists():
                with (
                    get(info["url"]) as r,
                    target.with_suffix(target.suffix + ".part").open("wb") as f,
                ):
                    while block := r.read(1024 * 1024):
                        f.write(block)
                target.with_suffix(target.suffix + ".part").replace(target)
            record = dict(
                id=key,
                title=title,
                path=str(target),
                url=info["url"],
                page=info["descriptionurl"],
                metadata=info.get("extmetadata"),
                sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                bytes=target.stat().st_size,
            )
        except (OSError, KeyError, ValueError) as e:
            record = dict(id=key, title=title, status="BLOCKED", error=repr(e), api=api)
        records.append(record)
        print(key, record.get("bytes", record.get("error")), flush=True)
        path = ROOT / "sources.json"
        old = json.loads(path.read_text(encoding="utf8")) if path.exists() else []
        combined = [r for r in old if r["id"] not in {v["id"] for v in records}] + records
        path.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
