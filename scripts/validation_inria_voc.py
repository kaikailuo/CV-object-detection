"""Frozen cross-dataset check on the previous diagnosis's exact VOC val selection."""

from __future__ import annotations

import json
import time

import validation_inria_run as v
from diagnosis_eval import match_image, summarize


def main():
    v.cv2.setNumThreads(2)
    previous = v.ROOT / "data/processed/algorithm_diagnosis/20261202_diagnosis_01"
    manifest = json.loads((previous / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    entries = [e for e in manifest["entries"] if e["task"] == "pedestrian" and e["stage"] == "B"]
    v.save(v.OUT / "VOC_FIXED_SELECTION.json", entries)
    configs = v.frozen_configs()
    results = {}
    for name in ("V0", "V1b", "V2d"):
        path = v.OUT / "predictions" / f"VOC_{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        detector = v.HogSvmPedestrianDetector(configs[name])
        detector.load()
        records = []
        try:
            with path.open("w") as f:
                for e in entries:
                    image = v.read_inria_image(previous / e["image"])
                    start = time.perf_counter()
                    ds = detector.detect(image)
                    ms = (time.perf_counter() - start) * 1000
                    record = {"id": e["id"], "predictions": v.serialized(ds), "ms": ms}
                    records.append(record)
                    f.write(json.dumps(record) + "\n")
        finally:
            detector.release()
        all_scores = summarize(entries, records)
        point0 = [
            {**r, "predictions": [d for d in r["predictions"] if d["score"] >= 0]} for r in records
        ]
        subsets = {}
        for label, predicate in [
            ("truncated", lambda o: o.get("truncated", False)),
            ("small_lt128", lambda o: o["bbox"][3] - o["bbox"][1] < 128),
            ("large_ge128", lambda o: o["bbox"][3] - o["bbox"][1] >= 128),
        ]:
            matched = total = 0
            for e, r in zip(entries, point0, strict=True):
                m = match_image(e, r["predictions"])
                for i, o in enumerate(e["objects"]):
                    if o.get("ignore") or not predicate(o):
                        continue
                    total += 1
                    matched += int(i in m["matched_gt"])
            subsets[label] = {
                "tp": matched,
                "gt": total,
                "recall": matched / total if total else None,
            }
        results[name] = {
            "all_generated_scores": all_scores,
            "default_score0": summarize(entries, point0),
            "subsets_score0": subsets,
        }
        print(name, results[name]["all_generated_scores"]["ap50"], flush=True)
    v.save(v.OUT / "results/VOC_CROSS_DATASET.json", results)


if __name__ == "__main__":
    main()
