"""Discrete AdaBoost, per-stage hit-rate calibration, and hard-negative mining."""

from array import array
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import exp, floor, isfinite, log, nextafter
from time import perf_counter

from .detector import ScanConfig, pyramid_windows
from .evaluation import iou
from .features import HaarFeature, IntegralImage, generate_features
from .image import GrayImage
from .model import CascadeModel, Stage, WeakClassifier
from .parallel import ParallelStumpSearch


@dataclass(frozen=True)
class TrainConfig:
    window_size: int = 24
    feature_step: int = 4
    max_features: int = 256
    max_stages: int = 3
    max_weak_per_stage: int = 8
    stage_hit_rate: float = 1.0
    stage_false_positive_rate: float = 0.5
    max_negatives: int = 256
    mining_stride: int = 8
    mining_scale_factor: float = 1.5
    seed: int = 0
    workers: int = 1
    stage_weak_limits: tuple[int, ...] = ()
    require_stage_target: bool = False
    minimum_cumulative_hit_rate: float = 0.95
    target_cumulative_false_positive_rate: float = 0.02
    minimum_stage_rejection: float = 0.01
    mining_per_image: int = 64
    mining_max_iou: float = 0.3

    def __post_init__(self) -> None:
        integers = (
            self.window_size,
            self.feature_step,
            self.max_features,
            self.max_stages,
            self.max_weak_per_stage,
            self.max_negatives,
            self.mining_stride,
            self.workers,
            self.mining_per_image,
        )
        if (
            any(type(v) is not int or v < 1 for v in integers)
            or self.window_size < 2
            or self.feature_step > self.window_size // 2
            or type(self.seed) is not int
            or not isfinite(self.stage_hit_rate)
            or not 0 < self.stage_hit_rate <= 1
            or not isfinite(self.stage_false_positive_rate)
            or not 0 < self.stage_false_positive_rate < 1
            or not isfinite(self.mining_scale_factor)
            or self.mining_scale_factor <= 1
            or any(
                not isfinite(v) or not 0 <= v <= 1
                for v in (
                    self.minimum_cumulative_hit_rate,
                    self.target_cumulative_false_positive_rate,
                    self.minimum_stage_rejection,
                    self.mining_max_iou,
                )
            )
        ):
            raise ValueError("Invalid cascade training configuration")
        if self.stage_weak_limits and (
            len(self.stage_weak_limits) != self.max_stages
            or any(type(v) is not int or v < 1 for v in self.stage_weak_limits)
        ):
            raise ValueError("Need one positive weak-classifier budget per stage")


def best_stump(values, labels, weights, orders=None):
    """Exact weighted split search over all distinct feature values and polarities.

    Return feature index, threshold, polarity, error. Labels are +1/-1. The
    strict '< threshold' rule matches inference, including repeated values.
    """
    best = None
    total_positive = sum(w for y, w in zip(labels, weights, strict=True) if y == 1)
    total_negative = sum(w for y, w in zip(labels, weights, strict=True) if y == -1)
    for feature_index, column in enumerate(values):
        order = (
            orders[feature_index]
            if orders is not None
            else sorted(
                range(len(labels)),
                key=lambda i: column[i],
            )
        )
        positive_left = negative_left = 0.0
        for split in range(len(order) + 1):
            if split:
                i = order[split - 1]
                if labels[i] == 1:
                    positive_left += weights[i]
                else:
                    negative_left += weights[i]
            if 0 < split < len(order) and column[order[split - 1]] == column[order[split]]:
                continue
            if split == 0:
                threshold = column[order[0]]
            elif split == len(order):
                threshold = nextafter(column[order[-1]], float("inf"))
            else:
                # Using the right value, rather than a rounded midpoint, guarantees
                # exactly 'split' observations satisfy the strict comparison.
                threshold = column[order[split]]
            positive_on_left = negative_left + total_positive - positive_left
            negative_on_left = positive_left + total_negative - negative_left
            for polarity, error in ((1, positive_on_left), (-1, negative_on_left)):
                candidate = (max(0.0, error), feature_index, threshold, polarity)
                if best is None or candidate < best:
                    best = candidate
    if best is None:
        raise ValueError("Stump search needs nonempty features and samples")
    error, feature_index, threshold, polarity = best
    return feature_index, threshold, polarity, error


def _feature_matrix(samples: list[GrayImage], features: tuple[HaarFeature, ...]):
    integrals = [IntegralImage(sample) for sample in samples]
    norms = [i.normalization(0, 0, samples[0].width) for i in integrals]
    return [
        array(
            "d",
            (
                i.feature_value(feature, 0, 0, norm)
                for i, norm in zip(integrals, norms, strict=True)
            ),
        )
        for feature in features
    ]


def train_stage(positives, negatives, features, config, *, validation=None):
    groups = [("training positives", positives), ("training negatives", negatives)]
    if validation is not None:
        if len(validation) != 2:
            raise ValueError("Stage calibration requires positive and negative validation groups")
        groups.extend(
            zip(
                ("validation positives", "validation negatives"),
                validation,
                strict=True,
            )
        )
    for name, samples in groups:
        if not samples:
            raise ValueError(f"Stage requires nonempty {name}")
        if any(
            (sample.width, sample.height) != (config.window_size, config.window_size)
            for sample in samples
        ):
            raise ValueError(
                f"Stage {name} must match the configured square window size "
                f"{config.window_size}x{config.window_size}"
            )
    search = None
    try:
        if config.workers > 1:
            search = ParallelStumpSearch(
                positives + negatives,
                features,
                [1] * len(positives) + [-1] * len(negatives),
                config.workers,
            )
        return _train_stage(positives, negatives, features, config, search, validation)
    finally:
        if search is not None:
            search.close()


def _train_stage(positives, negatives, features, config, search, validation=None):
    labels = [1] * len(positives) + [-1] * len(negatives)
    values = _feature_matrix(positives + negatives, features) if search is None else []
    orders = [array("I", sorted(range(len(labels)), key=lambda i, c=c: c[i])) for c in values]
    weights = [0.5 / len(positives)] * len(positives) + [0.5 / len(negatives)] * len(negatives)
    scores = [0.0] * len(labels)
    learners = []
    stage = None
    report = {"rounds": [], "target_met": False}
    validation_scores = []
    if validation is not None:
        if not validation[0] or not validation[1]:
            raise ValueError(
                "Stage calibration requires positive and negative validation survivors"
            )
        validation_integrals = [IntegralImage(p) for group in validation for p in group]
        validation_norms = [i.normalization(0, 0, config.window_size) for i in validation_integrals]
        validation_scores = [0.0] * len(validation_integrals)
    for _ in range(config.max_weak_per_stage):
        if search is None:
            index, threshold, polarity, error = best_stump(values, labels, weights, orders)
            column = values[index]
        else:
            (index, threshold, polarity, error), column = search.search(weights)
        if error >= 0.5 - 1e-12:
            break
        bounded_error = max(error, 1e-12)
        alpha = 0.5 * log((1 - bounded_error) / bounded_error)
        weak = WeakClassifier(index, threshold, polarity, alpha)
        learners.append(weak)
        for i, label in enumerate(labels):
            prediction = weak.predict(column[i])
            scores[i] += alpha * prediction
            weights[i] *= exp(-alpha * label * prediction)
        total = sum(weights)
        weights = [w / total for w in weights]
        if validation is not None:
            for i, (integral, norm) in enumerate(
                zip(validation_integrals, validation_norms, strict=True)
            ):
                value = integral.feature_value(features[index], 0, 0, norm)
                validation_scores[i] += alpha * weak.predict(value)
        calibration_scores = (
            validation_scores[: len(validation[0])]
            if validation is not None
            else scores[: len(positives)]
        )
        positive_scores = sorted(calibration_scores)
        allowed_misses = floor((1 - config.stage_hit_rate) * len(positive_scores) + 1e-12)
        stage_threshold = positive_scores[allowed_misses]
        stage = Stage(tuple(learners), stage_threshold)
        hits = sum(s >= stage_threshold for s in scores[: len(positives)])
        false_positives = sum(s >= stage_threshold for s in scores[len(positives) :])
        fpr = false_positives / len(negatives)
        validation_metrics = {}
        decision_fpr = fpr
        if validation is not None:
            decision_fpr = sum(
                s >= stage_threshold for s in validation_scores[len(validation[0]) :]
            ) / len(validation[1])
            validation_metrics = {
                "validation_hit_rate": sum(s >= stage_threshold for s in calibration_scores)
                / len(calibration_scores),
                "validation_false_positive_rate": decision_fpr,
            }
        report["rounds"].append(
            {
                "weighted_error": error,
                "hit_rate": hits / len(positives),
                "false_positive_rate": fpr,
                **validation_metrics,
            }
        )
        if decision_fpr <= config.stage_false_positive_rate:
            report["target_met"] = True
            break
        if error <= 1e-12:
            break
    if search is not None:
        report["parallel"] = search.statistics
    return stage, report


def mine_negatives(backgrounds, model, config, *, statistics=None):
    """Keep distinct false-positive windows; never manufacture negative examples.

    The bounded, deterministic pool is a teaching implementation, not exhaustive
    large-scale mining. Subsequent rounds rescan original backgrounds.
    """
    scan = ScanConfig(scale_factor=config.mining_scale_factor, stride=config.mining_stride)
    samples = []
    seen = set()
    stats = {
        "images_scanned": 0,
        "windows_scanned": 0,
        "cascade_passes": 0,
        "pixel_duplicates": 0,
        "overlap_rejections": 0,
        "effective_samples": 0,
        "pool_limit_reached": False,
        "per_image_limit_hits": 0,
    }
    if statistics is not None:
        statistics.update(stats)
        stats = statistics
    for image in backgrounds:
        stats["images_scanned"] += 1
        boxes = []
        for level, integral, x, y, sx, sy in pyramid_windows(image, config.window_size, scan):
            stats["windows_scanned"] += 1
            if model is not None and not model.classify(integral, x, y)[0]:
                continue
            stats["cascade_passes"] += 1
            box = (x * sx, y * sy, (x + config.window_size) * sx, (y + config.window_size) * sy)
            if any(iou(box, previous) > config.mining_max_iou for previous in boxes):
                stats["overlap_rejections"] += 1
                continue
            sample = level.crop(x, y, config.window_size, config.window_size)
            if sample.pixels not in seen:
                seen.add(sample.pixels)
                samples.append(sample)
                boxes.append(box)
                stats["effective_samples"] += 1
                if len(samples) == config.max_negatives:
                    stats["pool_limit_reached"] = True
                    return samples
                if len(boxes) == config.mining_per_image:
                    stats["per_image_limit_hits"] += 1
                    break
            else:
                stats["pixel_duplicates"] += 1
    return samples


def train_cascade(
    positives: list[GrayImage],
    backgrounds: list[GrayImage],
    config: TrainConfig | None = None,
    *,
    on_stage=None,
    validation_positives=None,
    validation_negatives=None,
    mining_backgrounds=None,
) -> tuple[CascadeModel, dict]:
    config = config or TrainConfig()
    if not positives or not backgrounds:
        raise ValueError("Training requires both positive crops and negative backgrounds")
    positives = [p.resize(config.window_size, config.window_size) for p in positives]
    if len({p.pixels for p in positives}) != len(positives):
        raise ValueError("Duplicate normalized positive crops; deduplicate before training")
    held_out = validation_positives is not None or validation_negatives is not None
    validation_groups = None
    if held_out:
        if not validation_positives or not validation_negatives:
            raise ValueError("Provide nonempty validation positives and negatives together")
        validation_groups = [
            [p.resize(config.window_size, config.window_size) for p in group]
            for group in (validation_positives, validation_negatives)
        ]
        validation_pixels = [p.pixels for group in validation_groups for p in group]
        if len(set(validation_pixels)) != len(validation_pixels):
            raise ValueError("Duplicate validation windows or conflicting labels")
        fitted_pixels = {p.pixels for p in positives}
        fitted_pixels.update(
            p.resize(config.window_size, config.window_size).pixels for p in backgrounds
        )
        if fitted_pixels.intersection(validation_pixels):
            raise ValueError("Validation overlaps training pixels")
    features = generate_features(
        config.window_size, step=config.feature_step, limit=config.max_features, seed=config.seed
    )
    stages: list[Stage] = []
    report = {
        "config": asdict(config),
        "positive_count": len(positives),
        "background_count": len(backgrounds),
        "feature_count": len(features),
        "stages": [],
        "attempts": [],
        "mining": [],
        "stop_reason": "max_stages_reached",
        "calibration": "held-out positive survivors; validation negative stopping"
        if held_out
        else "stage thresholds fitted on training positives; not held-out",
        "positive_pixels_sha256": [sha256(p.pixels).hexdigest() for p in positives],
    }
    model = None
    for _ in range(config.max_stages):
        start = perf_counter()
        validation_survivors = None
        if held_out:
            validation_survivors = [
                [p for p in group if model is None or model.classify(IntegralImage(p), 0, 0)[0]]
                for group in validation_groups
            ]
            if not validation_survivors[0] or not validation_survivors[1]:
                report["stop_reason"] = "validation_pool_exhausted"
                break
        survivors = [
            p for p in positives if model is None or model.classify(IntegralImage(p), 0, 0)[0]
        ]
        mining_report = {"stage_index": len(stages) + 1, "uses_trained_cascade": model is not None}
        pool = list(mining_backgrounds or []) + list(backgrounds) if model else backgrounds
        negatives = mine_negatives(pool, model, config, statistics=mining_report)
        report["mining"].append(mining_report)
        if not survivors or not negatives:
            report["stop_reason"] = (
                "no_positive_survivors" if not survivors else "negative_pool_exhausted"
            )
            break
        positive_pixels = {p.pixels for p in positives}
        if any(n.pixels in positive_pixels for n in negatives):
            raise ValueError("Identical normalized window appears in both training classes")
        if held_out and any(n.pixels in set(validation_pixels) for n in negatives):
            raise ValueError("Mined negative overlaps validation pixels")
        stage_config = (
            replace(config, max_weak_per_stage=config.stage_weak_limits[len(stages)])
            if config.stage_weak_limits
            else config
        )
        stage, stage_report = train_stage(
            survivors, negatives, features, stage_config, validation=validation_survivors
        )
        if stage is None:
            report["stop_reason"] = "no_weak_classifier_better_than_chance"
            break
        if config.require_stage_target and not stage_report["target_met"]:
            raise ValueError(f"Stage {len(stages) + 1} exhausted its budget without meeting target")
        candidate = CascadeModel(config.window_size, features, tuple(stages) + (stage,))
        metrics = {
            "stage_index": len(stages) + 1,
            "weak_count": len(stage.weak_classifiers),
            "threshold": stage.threshold,
            "positive_survivors": len(survivors),
            "mined_negatives": len(negatives),
            **stage_report,
        }
        metrics["training_positive_hit_rate"] = stage_report["rounds"][-1]["hit_rate"]
        accepted = True
        if held_out:
            counts = [
                sum(candidate.classify(IntegralImage(p), 0, 0)[0] for p in group)
                for group in validation_groups
            ]
            metrics.update(
                validation_positive_hit_rate=counts[0] / len(validation_survivors[0]),
                validation_negative_false_positive_rate=counts[1] / len(validation_survivors[1]),
                cumulative_detection_rate=counts[0] / len(validation_groups[0]),
                cumulative_false_positive_rate=counts[1] / len(validation_groups[1]),
                validation_positive_count=len(validation_survivors[0]),
                validation_negative_count=len(validation_survivors[1]),
            )
            if metrics["cumulative_detection_rate"] < config.minimum_cumulative_hit_rate:
                accepted = False
                report["stop_reason"] = "validation_recall_floor"
            elif (
                metrics["validation_negative_false_positive_rate"]
                > 1 - config.minimum_stage_rejection
            ):
                accepted = False
                report["stop_reason"] = "insufficient_validation_rejection"
        metrics.update(accepted=accepted, training_seconds=perf_counter() - start)
        report["attempts"].append(metrics)
        if not accepted:
            break
        stages.append(stage)
        model = candidate
        report["stages"].append(metrics)
        if on_stage is not None:
            on_stage(model, report)
        if (
            held_out
            and metrics["cumulative_false_positive_rate"]
            <= config.target_cumulative_false_positive_rate
        ):
            report["stop_reason"] = "validation_false_positive_target_reached"
            break
    if model is None:
        raise ValueError(f"No stage trained: {report['stop_reason']}")
    report["trained_stages"] = len(stages)
    report["training_positive_survival_rate"] = sum(
        model.classify(IntegralImage(p), 0, 0)[0] for p in positives
    ) / len(positives)
    return model, report
