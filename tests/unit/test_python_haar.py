"""Independent numeric oracles and standard-library-only end-to-end execution."""

import itertools
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from cv_object_detection.detection.custom.haar.detector import (
    Candidate,
    ScanConfig,
    detect,
    group_candidates,
    pyramid_windows,
)
from cv_object_detection.detection.custom.haar.evaluation import match_counts, summarize
from cv_object_detection.detection.custom.haar.features import (
    HaarFeature,
    IntegralImage,
    Rectangle,
    generate_features,
)
from cv_object_detection.detection.custom.haar.image import GrayImage, read_pgm, write_pgm
from cv_object_detection.detection.custom.haar.model import (
    CascadeModel,
    Stage,
    WeakClassifier,
    load_model,
    save_model,
)
from cv_object_detection.detection.custom.haar.training import (
    TrainConfig,
    best_stump,
    mine_negatives,
    train_cascade,
)


def _feature():
    return HaarFeature((Rectangle(0, 0, 2, 4, 1), Rectangle(2, 0, 2, 4, -1)))


def _model():
    # Bright left, dark right -> positive feature; equality belongs to the right leaf.
    return CascadeModel(4, (_feature(),), (Stage((WeakClassifier(0, 0.1, -1, 1.0),), 0.5),))


def _image(rows):
    return GrayImage(len(rows[0]), len(rows), bytes(itertools.chain.from_iterable(rows)))


def test_integral_and_features_against_direct_pixel_sums():
    rng = random.Random(7)
    image = GrayImage(8, 8, bytes(rng.randrange(256) for _ in range(64)))
    integral = IntegralImage(image)
    for y, x, height, width in itertools.product(range(4), repeat=4):
        height, width = height + 1, width + 1
        pixels = [
            image.pixels[j * 8 + i] for j in range(y, y + height) for i in range(x, x + width)
        ]
        assert integral.rectangle_sum(x, y, width, height) == sum(pixels)
        assert integral.rectangle_sum(x, y, width, height, square=True) == sum(
            p * p for p in pixels
        )
    for feature in generate_features(8, step=2, limit=1000):
        direct = sum(
            r.weight
            * sum(
                image.pixels[y * 8 + x]
                for y in range(r.y, r.y + r.height)
                for x in range(r.x, r.x + r.width)
            )
            for r in feature.rectangles
        )
        norm = integral.normalization(0, 0, 8)
        assert integral.feature_value(feature, 0, 0, norm) == pytest.approx(direct / norm)
        constant = IntegralImage(GrayImage(8, 8, bytes([100]) * 64))
        assert constant.feature_value(feature, 0, 0, constant.normalization(0, 0, 8)) == 0
    with pytest.raises(ValueError):
        integral.rectangle_sum(7, 7, 2, 2)


def test_pgm_binary_whitespace_pixels_comments_and_invalid_input(tmp_path):
    image = GrayImage(3, 2, bytes([10, 13, 32, 35, 0, 255]))
    path = tmp_path / "binary.pgm"
    write_pgm(path, image)
    assert read_pgm(path) == image
    path.write_bytes(b"P2\n# comment\n3 1\n15\n0 7 15 # trailing comment\n")
    assert read_pgm(path).pixels == bytes([0, 119, 255])
    for bad in (
        b"P5\n1 1\n255\n",
        b"P5\n1 1\n256\nx",
        b"P2 1 1 255 2 3",
        b"P2 1 1 255 -1",
        b"P5 0 1 255\n",
        b"PNG",
    ):
        path.write_bytes(bad)
        with pytest.raises(ValueError):
            read_pgm(path)
    resized = _image([[0, 100], [100, 200]]).resize(3, 3)
    assert resized.pixels[4] == 100
    assert resized.pixels[0] == 0 and resized.pixels[-1] == 200


@pytest.mark.parametrize("seed", range(12))
def test_weighted_stump_is_global_optimum_including_tied_values(seed):
    rng = random.Random(seed)
    values = [[rng.randrange(4) for _ in range(9)] for _ in range(3)]
    labels = [1] * 4 + [-1] * 5
    weights = [rng.random() for _ in labels]
    total = sum(weights)
    weights = [w / total for w in weights]
    index, threshold, polarity, error = best_stump(values, labels, weights)
    actual_error = sum(
        w
        for value, label, w in zip(values[index], labels, weights, strict=True)
        if (polarity if value < threshold else -polarity) != label
    )
    oracle = min(
        sum(
            w
            for value, label, w in zip(column, labels, weights, strict=True)
            if (p if value < t else -p) != label
        )
        for column in values
        for t in list(set(column)) + [max(column) + 1]
        for p in (-1, 1)
    )
    assert actual_error == pytest.approx(oracle)
    assert error == pytest.approx(oracle)


def test_model_roundtrip_stage_rejection_and_malformed_parameters(tmp_path):
    model = _model()
    positive = _image([[200, 200, 20, 20]] * 4)
    negative = _image([[20, 20, 200, 200]] * 4)
    assert model.classify(IntegralImage(positive), 0, 0)[0]
    assert not model.classify(IntegralImage(negative), 0, 0)[0]
    two_stages = CascadeModel(
        4, model.features, model.stages + (Stage((WeakClassifier(0, 0.1, 1, 1.0),), 0.5),)
    )
    assert not two_stages.classify(IntegralImage(positive), 0, 0)[0]
    path = tmp_path / "model.json"
    save_model(path, model)
    assert load_model(path) == model
    document = json.loads(path.read_text())
    for key, bad in (("alpha", float("nan")), ("feature_index", 999), ("polarity", 0)):
        changed = json.loads(json.dumps(document))
        changed["model"]["stages"][0]["weak_classifiers"][0][key] = bad
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError):
            load_model(path)
    path.write_text('{"schema_version": 99}')
    with pytest.raises(ValueError):
        load_model(path)


def test_scanning_exact_window_edges_coordinates_and_similar_rectangle_groups():
    positive = _image([[200, 200, 20, 20]] * 4)
    assert [c.bbox for c in detect(positive, _model())] == [(0, 0, 4, 4)]
    assert detect(GrayImage(3, 3, bytes(9)), _model()) == []
    image = GrayImage(11, 9, bytes(99))
    windows = list(pyramid_windows(image, 4, ScanConfig(stride=3)))
    assert any(level.width == 11 and x == 7 and y == 5 for level, _, x, y, _, _ in windows)
    assert all(x + 4 <= level.width and y + 4 <= level.height for level, _, x, y, _, _ in windows)
    # Very small scale increments must still make finite progress.
    assert len(list(pyramid_windows(positive, 4, ScanConfig(scale_factor=1.0000000001)))) == 1
    candidates = [
        Candidate((0, 0, 10, 10), 1),
        Candidate((1, 1, 11, 11), 2),
        Candidate((30, 30, 40, 40), 3),
    ]
    grouped = group_candidates(candidates, ScanConfig(min_support=2))
    assert grouped == [Candidate((1, 1, 11, 11), 2, 2)]


def test_maximum_matching_avoids_greedy_failure_and_counts_empty_cases():
    # First prediction fits either target; second fits only the first.
    predictions = [(0, 0, 15, 10), (0, 0, 10, 10)]
    targets = [(0, 0, 10, 10), (5, 0, 15, 10)]
    assert match_counts(predictions, targets) == {"tp": 2, "fp": 0, "fn": 0}
    assert match_counts(predictions * 2, targets) == {"tp": 2, "fp": 2, "fn": 0}
    assert summarize(0, 0, 0)["recall"] is None


def test_two_stages_actually_train_and_mine_surviving_negatives():
    def patch(a, b, noise):
        return _image(
            [
                [
                    120 + (a if x < 4 else -a) + (b if y < 4 else -b) + ((x + y + noise) % 3)
                    for x in range(8)
                ]
                for y in range(8)
            ]
        )

    positives = [patch(25, 25, n) for n in range(3)]
    negatives = [patch(25, -25, n) for n in range(3)]
    negatives += [patch(-25, 25, n) for n in range(3)]
    config = TrainConfig(
        window_size=8, feature_step=4, max_features=4, max_stages=3, max_weak_per_stage=1
    )
    model, report = train_cascade(positives, negatives, config)
    assert len(model.stages) == 2
    assert 0 < report["stages"][1]["mined_negatives"] < len(negatives)
    assert report["stop_reason"] == "negative_pool_exhausted"
    assert all(model.classify(IntegralImage(p), 0, 0)[0] for p in positives)
    assert not mine_negatives(negatives, model, config)
    assert train_cascade(positives, negatives, config)[0] == model
    with pytest.raises(ValueError, match="both training classes"):
        train_cascade(positives, positives, config)
    constant = GrayImage(8, 8, bytes([30]) * 64)
    with pytest.raises(ValueError, match="No stage trained"):
        train_cascade([constant], [GrayImage(8, 8, bytes([70]) * 64)], config)


def test_no_site_packages_entire_chain_and_training_evaluation_separation(tmp_path):
    root = Path(__file__).resolve().parents[2]
    environment = {**os.environ, "PYTHONPATH": str(root / "src")}
    command = [sys.executable, "-S", "-m", "cv_object_detection.detection.custom.haar"]
    output = tmp_path / "flow"
    result = subprocess.run(
        command + ["demo", "--output", str(output)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads((output / "FLOW_CHECK.json").read_text())["completed"][-1] == "evaluate"
    model = output / "training/model.json"
    manifest = output / "overlap.json"
    manifest.write_text(
        json.dumps(
            {
                "images": [
                    {"image": "positives/positive_00.pgm", "boxes": []},
                ]
            }
        )
    )
    result = subprocess.run(
        command
        + [
            "evaluate",
            "--model",
            str(model),
            "--manifest",
            str(manifest),
            "--output",
            str(tmp_path / "bad"),
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2 and "also a training source" in result.stderr
    assert not (tmp_path / "bad").exists()
