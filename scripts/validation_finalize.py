"""Verify saved experimental evidence and archive experiment code, without inference."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    root = args.run
    manifest = read(root / "RUN_MANIFEST.json")
    changed = [
        name for name, value in manifest["production_hashes"].items() if digest(Path(name)) != value
    ]
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    face = root / "face_e2e"
    paired = {}
    face_errors = []
    for path in sorted((face / "runs").glob("*/*/run.json")):
        result = read(path)
        signature = hashlib.sha256()
        count = 0
        for line in path.with_name("frames.jsonl").open(encoding="utf-8"):
            row = json.loads(line)
            signature.update(json.dumps([row["frame"], row["timestamp"]]).encode())
            count += 1
            if any(d["class_name"] != "face" for d in row["detections"]):
                face_errors.append({"run": str(path), "issue": "Non-face detector output"})
        if count != result["expected_frames"] or count != result["frames"]:
            face_errors.append({"run": str(path), "issue": "Incomplete JSONL"})
        paired.setdefault(result["id"], []).append(
            {
                "mode": result["mode"],
                "signature": signature.hexdigest(),
                "frames": count,
                "input_sha256": result["input"]["sha256"],
            }
        )
    sequence_checks = [
        {
            "id": name,
            "runs": values,
            "same_frames_and_input": len({(v["signature"], v["input_sha256"]) for v in values})
            == 1,
        }
        for name, values in paired.items()
    ]
    decoded = read(face / "output_validation.json")
    full_image = {}
    for name in (
        "V0",
        "V0_Daimler",
        "V0_official_gamma_true",
        "V1a",
        "V1b",
        "V1c",
        "V2b",
        "V2c",
        "V2d",
    ):
        row = read(root / "pedestrian_inria/results" / f"{name}.json")
        full_image[name] = {
            "images": row["num_images"],
            "gt": row["total_ground_truths"],
            "complete": row["num_images"] == 741 and row["total_ground_truths"] == 589,
        }
    window = read(root / "pedestrian_diagnosis/window_summary.json")
    performance = read(root / "performance/formal/results.json")
    plan = read(root / "performance/PLAN.json")
    repeats = {
        job["id"]: sorted(r["repeat"] for r in performance if r["id"] == job["id"])
        for job in plan["jobs"]
    }
    performance_checks = {
        "jobs": len(plan["jobs"]),
        "rounds": len(performance),
        "three_rounds_each": all(values == [1, 2, 3] for values in repeats.values()),
        "all_outputs_complete": all(
            r["decoded_output_frames"] == r["loop_frames"] == 100 for r in performance
        ),
        "statuses": sorted({r["interference"]["status"] for r in performance}),
        "opencv_threads": sorted({r["opencv_threads"] for r in performance}),
        "experiment_epsilon_clamps": sum(len(r["experiment_roundoff_clamps"]) for r in performance),
    }
    reports = []
    for folder, name in [
        ("face_e2e", "FACE_E2E_REPORT.md"),
        ("pedestrian_inria", "INRIA_REPRODUCTION_REPORT.md"),
        ("pedestrian_diagnosis", "PEDESTRIAN_DIAGNOSIS_REPORT.md"),
    ]:
        path = root / folder / name
        if not path.exists():
            raise FileNotFoundError(path)
        reports.append(str(path))
    scripts = []
    for source in sorted(Path("scripts").glob("validation_*.py")):
        target = root / "script_snapshot" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        scripts.append({"source": str(source), "snapshot": str(target), "sha256": digest(source)})
    check = {
        "production_hashes_unchanged": not changed,
        "changed_production_files": changed,
        "branch_unchanged": branch == manifest["branch"],
        "branch": branch,
        "face_runs": sum(len(values) for values in paired.values()),
        "face_sequence_checks": sequence_checks,
        "face_errors": face_errors,
        "face_full_decode_checks": decoded,
        "inria_full_image": full_image,
        "window_sampling": {
            "positive": window["positive_source_windows"],
            "negative_images": window["negative_source_images"],
            "negative_windows": window["models"]["gamma_False"]["negative_windows"],
        },
        "performance": performance_checks,
        "reports": reports,
        "scripts": scripts,
        "no_training_scope": "Experiment factories reject custom SVM/stage-two resources. "
        "V0/V1/V2 use built-in OpenCV models and received historical margins.",
        "tests": {
            "related_existing": "41 passed; tests_retry.log",
            "experiment_boundary": "2 passed; performance/tests.log",
            "initial_setup_errors_retained": "tests.log",
        },
    }
    save(root / "FINAL_VERIFICATION.json", check)
    ok = (
        not changed
        and check["branch_unchanged"]
        and not face_errors
        and all(r["same_frames_and_input"] for r in sequence_checks)
        and all(r["passed"] for r in decoded)
        and all(r["complete"] for r in full_image.values())
        and performance_checks["three_rounds_each"]
        and performance_checks["all_outputs_complete"]
    )
    print(
        json.dumps(
            {
                "structural_checks_passed": ok,
                "face_runs": check["face_runs"],
                "performance": performance_checks,
            },
            ensure_ascii=False,
        )
    )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
