from dataclasses import replace

import pytest

from cv_object_detection.detection.custom.haar.image import GrayImage
from cv_object_detection.detection.custom.haar.training import TrainConfig, train_cascade


def test_process_training_matches_sequential_including_ties():
    def patch(a, b, n):
        return GrayImage(
            8,
            8,
            bytes(
                120 + (a if x < 4 else -a) + (b if y < 4 else -b) + (x + y + n) % 3
                for y in range(8)
                for x in range(8)
            ),
        )

    pos = [patch(25, 25, n) for n in range(3)]
    neg = [patch(25, -25, n) for n in range(3)]
    neg += [patch(-25, 25, n) for n in range(3)]
    config = TrainConfig(
        window_size=8, feature_step=4, max_features=4, max_stages=3, max_weak_per_stage=1
    )
    sequential, _ = train_cascade(pos, neg, config)
    parallel, report = train_cascade(pos, neg, replace(config, workers=2))
    assert parallel == sequential
    assert all(len(set(s["parallel"]["worker_pids"])) == 2 for s in report["stages"])
    assert all(s["parallel"]["search_cpu_seconds"] >= 0 for s in report["stages"])


@pytest.mark.parametrize("options", [{"workers": 0}, {"stage_weak_limits": (1, 2)}])
def test_parallel_configuration_validation(options):
    with pytest.raises(ValueError):
        TrainConfig(**options)


def test_cli_uses_reference_profile_and_explicit_pilot(monkeypatch, tmp_path):
    from cv_object_detection.detection.custom.haar.cli import main

    observed = []
    monkeypatch.setattr(
        "cv_object_detection.detection.custom.haar.cli.train_directory",
        lambda *a, **kw: observed.append((a[3], kw)),
    )
    common = [
        "train",
        "--positives",
        str(tmp_path),
        "--negatives",
        str(tmp_path),
        "--output",
        str(tmp_path / "out"),
    ]
    main(common)
    assert observed[-1][0].max_stages == 25
    assert observed[-1][0].max_features == 162336
    assert observed[-1][0].require_stage_target
    main(common + ["--pilot", "--workers", "2", "--negative-crops"])
    assert observed[-1][0].max_stages == 1
    assert observed[-1][0].max_features == 4096
    assert observed[-1][0].workers == 2
    assert observed[-1][1]["negative_crops"]
