"""Run validation stages sequentially, keeping CPU benchmarks isolated from other stages."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from validate_pedestrian_resources import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--await-existing-videos", action="store_true")
    args = parser.parse_args()
    if args.await_existing_videos:
        deadline = time.monotonic() + 1800
        while True:
            path = args.run / "video_results.json"
            if path.exists() and len(json.loads(path.read_text("utf-8"))) == 36:
                break
            if time.monotonic() > deadline:
                raise TimeoutError("Existing video run did not finish")
            time.sleep(2)
    stages = [
        ("video_verification", "validate_pedestrian_video.py", []),
        ("voc_formal", "validate_pedestrian_models.py", ["--phase", "voc"]),
        ("inria_formal", "validate_pedestrian_models.py", ["--phase", "inria"]),
        (
            "voc_diagnostic",
            "validate_pedestrian_models.py",
            ["--phase", "voc", "--diagnostic-tolerance"],
        ),
        (
            "inria_diagnostic",
            "validate_pedestrian_models.py",
            ["--phase", "inria", "--diagnostic-tolerance"],
        ),
        ("windows", "validate_pedestrian_models.py", ["--phase", "windows"]),
        (
            "ablation",
            "validate_pedestrian_models.py",
            ["--phase", "ablation", "--diagnostic-tolerance"],
        ),
        ("benchmark_t4", "validate_pedestrian_video.py", ["--threads", "4", "--benchmark-only"]),
        ("joint_t4", "validate_pedestrian_video.py", ["--threads", "4", "--joint", "V4"]),
        ("contact_sheet", "inspect_pedestrian_outputs.py", []),
        ("reports", "report_pedestrian_validation.py", []),
    ]
    for name, script, options in stages:
        command = [sys.executable, str(Path("scripts") / script), "--run", str(args.run), *options]
        state = {"stage": name, "command": command, "status": "running"}
        write_json(args.run / "QUEUE_STATUS.json", state)
        with (args.run / "commands.jsonl").open("a", encoding="utf-8") as history:
            history.write(json.dumps(state) + "\n")
        print(f"Starting {name}", flush=True)
        with (args.run / f"{name}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        state.update(
            status="complete" if result.returncode == 0 else "failed", returncode=result.returncode
        )
        write_json(args.run / "QUEUE_STATUS.json", state)
        if result.returncode:
            raise RuntimeError(f"Validation stage failed: {name}; see {name}.log")
        print(f"Finished {name}", flush=True)


if __name__ == "__main__":
    main()
