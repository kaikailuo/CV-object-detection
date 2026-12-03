"""Verify deliverable consistency, frozen data and original resource integrity."""

import argparse
import json
import math
import subprocess
from pathlib import Path

from validate_pedestrian_resources import sha256, write_json


def read(path):
    return json.loads(path.read_text("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    manifest = read(run / "RESOURCE_MANIFEST.json")
    for item in manifest["files"]:
        assert sha256(Path(item["source"])) == item["sha256"]
        assert sha256(Path(item["destination"])) == item["sha256"]
    assert sha256(Path(manifest["archive"])) == manifest["archive_sha256"]
    assert sha256(Path(manifest["archive_backup"])) == manifest["archive_sha256"]
    download = read(run / "INRIA_DOWNLOAD.json")
    for item in download["files"]:
        assert sha256(Path(item["path"])) == item["sha256"]
    rows = [read(p) for p in (run / "results").glob("*.json")]
    failed = 0
    prediction_images = 0
    for result in rows:
        tag, name = result["dataset"], result["variant"]
        entries = {e["id"]: e for e in read(run / f"datasets/{tag}.json")}
        records = [
            json.loads(line)
            for line in (run / f"predictions/{tag}_{name}.jsonl").read_text("utf-8").splitlines()
        ]
        assert len(records) == len(entries)
        assert {r["id"] for r in records} == set(entries)
        prediction_images += len(records)
        for record in records:
            if "error" in record:
                failed += 1
                continue
            e = entries[record["id"]]
            for pred in record["predictions"]:
                x1, y1, x2, y2 = pred["bbox"]
                assert all(math.isfinite(v) for v in [x1, y1, x2, y2, pred["score"]])
                assert 0 <= x1 < x2 <= e["width"] and 0 <= y1 < y2 <= e["height"]
        if "tolerance" in tag:
            assert result["failed_images"] == 0
        if name == "V4":
            assert result["stage1_raw_coverage"]["0.5"][1] == result["gt"]
            assert result["stage1_dedup_coverage"]["0.5"][1] == result["gt"]
    assert len(rows) == 70, len(rows)
    videos = []
    for filename, expected in [
        ("video_results.json", 36),
        ("video_results_t4.json", 12),
        ("joint_video_results_t4.json", 5),
    ]:
        results = read(run / filename)
        assert len(results) == expected
        for video in results:
            assert video["status"] == "complete"
            assert video["frames"] == video["decoded_frames"]
            assert sha256(Path(video["output"]) / "detections.mp4") == video["video_sha256"]
        videos.extend(results)
    windows = read(run / "window_results.json")
    for result in windows.values():
        assert result["positive_n"] == 200 and result["negative_n"] == 1000
        assert all(math.isfinite(s) for s in result["positive_scores"] + result["negative_scores"])
    for required in [
        "REPORT.md",
        "MODEL_AUDIT.md",
        "REPRODUCTION_REPORT.md",
        "DATA_PROTOCOL.md",
        "REPRODUCE.md",
        "ABLATIONS.md",
        "VIDEO_REVIEW.md",
        "experiment_results.csv",
        "runtime_model_audit.json",
        "stage2_contributions.json",
        "calibration_bootstrap.json",
        "video_contact_sheet.jpg",
        "checks.log",
    ]:
        assert (run / required).is_file() and (run / required).stat().st_size > 0, required
    for source, expected in read(run / "source_snapshot_sha256.json").items():
        assert sha256(Path(source)) == expected, source
    diff = subprocess.run(
        ["git", "diff", "--name-only", "--", "src"], capture_output=True, text=True, check=True
    )
    assert not diff.stdout.strip(), "Production source unexpectedly modified"
    ignored = subprocess.run(
        [
            "git",
            "check-ignore",
            "processed.zip",
            "processed/processed",
            "data/processed/pedestrian_models/inria_hnm_linear_svm.npz",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert len(ignored.stdout.splitlines()) == 3
    write_json(
        run / "VERIFICATION.json",
        {
            "status": "PASS",
            "restored_files": len(manifest["files"]),
            "inria_downloaded_members": len(download["files"]),
            "metric_rows": len(rows),
            "image_configuration_evaluations": prediction_images,
            "formal_failed_images": failed,
            "verified_videos": len(videos),
            "video_frames": sum(v["frames"] for v in videos),
            "production_source_modified": False,
            "originals_retained": True,
            "scope": (
                "Artifact consistency PASS; not a claim that the detection algorithm "
                "passed all acceptance checks"
            ),
        },
    )
    print(
        "PASS: resource/data hashes, metrics, video decoding/hashes, snapshots and delivery files."
    )


if __name__ == "__main__":
    main()
