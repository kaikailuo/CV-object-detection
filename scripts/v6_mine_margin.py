"""Additional distinct-source near-margin negatives; preserves first mining pass."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from v6_candidates import V6CandidateCapture
from v6_run import MODELS, ROOT, read, save

CAP = None


def init():
    global CAP
    cv2.setNumThreads(2)
    CAP = V6CandidateCapture(MODELS)


def run(e):
    from cv_object_detection.datasets.inria_person import read_inria_image

    im = read_inria_image(Path(e["path"]))
    ds, x = CAP.extract(im)
    s1 = np.array([d.score for d in ds])
    s2 = CAP.detector._stage2_verifier.score_features(x) if len(x) else np.empty(0)
    fused = 0.6 * s1 + 0.4 * s2
    order = np.argsort(-fused)
    keep = [int(i) for i in order if s1[i] >= 0][:3]
    out = ROOT / "mining_margin"
    out.mkdir(exist_ok=True)
    p = out / (e["id"].replace("/", "_") + ".npz")
    np.savez_compressed(p, X=x[keep], s1=s1[keep], old_fused=fused[keep])
    rows = []
    for j, i in enumerate(keep):
        crop = out / (e["id"].replace("/", "_") + f"_{j}.png")
        cv2.imwrite(str(crop), CAP.rois[i])
        rows.append(
            dict(
                source=e["id"],
                index=j,
                cache=str(p),
                crop=str(crop),
                old_fused=float(fused[i]),
                old_stage1=float(s1[i]),
                mining_kind="survives_old_V4"
                if fused[i] >= 0
                else "stage1_false_positive_old_V4_rejected",
            )
        )
    return rows


if __name__ == "__main__":
    data = [e for e in read(ROOT / "dataset.json")["entries"] if e["split"] == "hnm_train"]
    allrows = []
    with ProcessPoolExecutor(max_workers=4, initializer=init) as pool:
        for i, rows in enumerate(pool.map(run, data, chunksize=4)):
            allrows += rows
            if i % 100 == 0:
                print("mining margin", i, len(allrows), flush=True)
    save(ROOT / "margin_candidates.json", allrows)
    print("total", len(allrows), flush=True)
