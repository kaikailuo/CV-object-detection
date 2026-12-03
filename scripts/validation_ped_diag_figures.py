"""Generate static scientific figures and conditional hard-window diagnostics offline."""

# ruff: noqa: E402, E501 -- Configure writable plotting runtime before importing it.
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from validation_ped_diag_core import dump, stats

# isort: split

import numpy as np

PLOT_DEPS = Path("data/processed/algorithm_diagnosis/20261202_diagnosis_01/plot_dependencies")
MPL_CACHE = Path(
    "data/processed/algorithm_validation/20261203_validation_01/pedestrian_diagnosis/tmp/matplotlib"
)
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(MPL_CACHE.resolve())
sys.path.insert(0, str(PLOT_DEPS.resolve()))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out
    data = np.load(out / "window_scores_and_locations.npz")
    names = ["gamma_False", "gamma_True"]
    n = len(data[names[0] + "_negative"])
    hard = np.unique(
        np.r_[
            np.argpartition(data[names[0] + "_negative"], -max(1, n // 100))[-max(1, n // 100) :],
            np.argpartition(data[names[1] + "_negative"], -max(1, n // 100))[-max(1, n // 100) :],
        ]
    )
    hard_record = {
        "definition": "Union of top1% natural-sample scores under either gamma model; same conditional locations for both. Diagnostic selection, not independent test/FPPW.",
        "negative_count": len(hard),
        "indices_in_natural_sample": hard.tolist(),
        "models": {},
    }
    for name in names:
        summary, _ = stats(data[name + "_positive"], data[name + "_negative"][hard])
        summary["fppw_points_are_conditional_only"] = True
        hard_record["models"][name] = summary
    dump(out / "hard_window_diagnostic.json", hard_record)
    charts = out / "charts"
    charts.mkdir(exist_ok=True)
    colors = ["#3174a5", "#e68536"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for name, color in zip(names, colors, strict=True):
        fpr = data[name + "_roc_fpr"]
        tpr = data[name + "_roc_tpr"]
        auc = float(np.trapezoid(tpr, fpr))
        axes[0].plot(fpr, tpr, label=f"{name} AUC={auc:.5f}", color=color)
        axes[1].semilogx(np.maximum(fpr, 1 / n), tpr, label=name, color=color)
    axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=0.8)
    for ax in axes:
        ax.set_xlabel("False positives / sampled negative windows")
        ax.set_ylabel("Detection rate /1126 positive windows")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes[0].set_title("Natural-background window ROC")
    axes[1].set_title("Low FPPW region (correlated sample)")
    axes[1].set_xlim(1 / n, 0.1)
    fig.tight_layout()
    fig.savefig(charts / "window_roc.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True)
    for ax, name, color in zip(axes, names, colors, strict=True):
        ax.hist(
            data[name + "_negative"],
            bins=100,
            density=True,
            alpha=0.55,
            label="Natural background",
            color=color,
        )
        ax.hist(
            data[name + "_positive"],
            bins=50,
            density=True,
            alpha=0.55,
            label="Positive center windows",
            color="#4e916f",
        )
        ax.axvline(0, color="black", lw=0.7)
        ax.set_title(name)
        ax.legend(fontsize=8)
        ax.set_xlabel("SVM decision score (not probability)")
    axes[0].set_ylabel("Probability density")
    fig.tight_layout()
    fig.savefig(charts / "window_score_distribution.png", dpi=180)
    plt.close(fig)
    stage = json.loads((out / "stages/stage_summary.json").read_text(encoding="utf-8"))
    labels = ["All native windows", "Score >= -0.8", "Greedy NMS"]
    raw = [stage["stage_counts"][k] for k in ["all_raw", "raw_ge_minus08", "nms_raw"]]
    cal = [stage["stage_counts"][k] for k in ["all_cal", "cal_ge_minus08", "nms_cal"]]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    xs = np.arange(3)
    ax.bar(xs - 0.18, raw, 0.36, label="Original search-window geometry", color=colors[0])
    ax.bar(xs + 0.18, cal, 0.36, label="Train-calibration geometry", color=colors[1])
    for x, y in zip(xs - 0.18, raw, strict=True):
        ax.text(x, y + 2, str(y), ha="center")
    for x, y in zip(xs + 0.18, cal, strict=True):
        ax.text(x, y + 2, str(y), ha="center")
    ax.set_xticks(xs, labels)
    ax.set_ylim(0, stage["gt"] + 30)
    ax.set_ylabel(f"GT with at least one IoU>=0.5 candidate /{stage['gt']}")
    ax.set_title("100 fixed INRIA positive images: per-GT oracle coverage")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(charts / "stage_geometry_coverage.png", dpi=180)
    plt.close(fig)
    print(
        json.dumps(
            {"charts": 3, "hard_negative_windows": len(hard), "natural_negative_windows": n}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
