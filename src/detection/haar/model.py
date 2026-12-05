"""Versioned, validated JSON models; no third-party weights or executable pickles."""

import json
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

from .features import HaarFeature, IntegralImage, Rectangle


def finite(value) -> bool:
    return type(value) in (int, float) and isfinite(value)


@dataclass(frozen=True)
class WeakClassifier:
    feature_index: int
    threshold: float
    polarity: int
    alpha: float

    def __post_init__(self) -> None:
        if (
            type(self.feature_index) is not int
            or self.feature_index < 0
            or type(self.polarity) is not int
            or self.polarity not in (-1, 1)
            or not finite(self.threshold)
            or not finite(self.alpha)
            or self.alpha <= 0
        ):
            raise ValueError("Invalid weak classifier")

    def predict(self, value: float) -> int:
        return self.polarity if value < self.threshold else -self.polarity


@dataclass(frozen=True)
class Stage:
    weak_classifiers: tuple[WeakClassifier, ...]
    threshold: float

    def __post_init__(self) -> None:
        if (
            not self.weak_classifiers
            or not all(isinstance(w, WeakClassifier) for w in self.weak_classifiers)
            or not finite(self.threshold)
        ):
            raise ValueError("A stage needs weak classifiers and a finite threshold")


@dataclass(frozen=True)
class CascadeModel:
    window_size: int
    features: tuple[HaarFeature, ...]
    stages: tuple[Stage, ...]

    def __post_init__(self) -> None:
        if type(self.window_size) is not int or self.window_size < 2:
            raise ValueError("Window size must be an integer >= 2")
        if not self.features or not self.stages:
            raise ValueError("A cascade needs features and at least one trained stage")
        for feature in self.features:
            for r in feature.rectangles:
                if r.x + r.width > self.window_size or r.y + r.height > self.window_size:
                    raise ValueError("Feature extends outside model window")
        for stage in self.stages:
            if any(w.feature_index >= len(self.features) for w in stage.weak_classifiers):
                raise ValueError("Weak classifier references a missing feature")

    def classify(self, integral: IntegralImage, x: int, y: int) -> tuple[bool, float]:
        norm = integral.normalization(x, y, self.window_size)
        cache: dict[int, float] = {}
        margin = 0.0
        for stage in self.stages:
            score = 0.0
            for weak in stage.weak_classifiers:
                if weak.feature_index not in cache:
                    cache[weak.feature_index] = integral.feature_value(
                        self.features[weak.feature_index],
                        x,
                        y,
                        norm,
                    )
                score += weak.alpha * weak.predict(cache[weak.feature_index])
            margin = score - stage.threshold
            if margin < 0:
                return False, margin
        return True, margin  # Last-stage margin, NOT a probability or OpenCV level weight.


def save_model(path: Path, model: CascadeModel, training: dict | None = None) -> None:
    document = {
        "schema_version": 1,
        "algorithm": "python_upright_haar_discrete_adaboost_cascade",
        "model": asdict(model),
        "training": training if training is not None else {},
    }
    text = json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)


def load_model(path: Path) -> CascadeModel:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(document, dict)
            or set(document) != {"schema_version", "algorithm", "model", "training"}
            or not isinstance(document["training"], dict)
        ):
            raise ValueError("Expected a versioned model with training metadata")
        if (
            document["schema_version"] != 1
            or type(document["schema_version"]) is not int
            or document["algorithm"] != "python_upright_haar_discrete_adaboost_cascade"
        ):
            raise ValueError("Unsupported cascade model format")
        raw = document["model"]
        if set(raw) != {"window_size", "features", "stages"}:
            raise ValueError("Unexpected model fields")
        if not isinstance(raw["features"], list) or not isinstance(raw["stages"], list):
            raise ValueError("Features and stages must be arrays")
        for feature in raw["features"]:
            if set(feature) != {"rectangles"} or not isinstance(feature["rectangles"], list):
                raise ValueError("Invalid feature record")
        for stage in raw["stages"]:
            if set(stage) != {"weak_classifiers", "threshold"} or not isinstance(
                stage["weak_classifiers"], list
            ):
                raise ValueError("Invalid stage record")
        sources = document["training"].get("sources", [])
        if not isinstance(sources, list) or any(
            not isinstance(source, dict) or not isinstance(source.get("sha256"), str)
            for source in sources
        ):
            raise ValueError("Invalid training source hashes")
        features = tuple(
            HaarFeature(tuple(Rectangle(**r) for r in f["rectangles"])) for f in raw["features"]
        )
        stages = tuple(
            Stage(tuple(WeakClassifier(**w) for w in s["weak_classifiers"]), s["threshold"])
            for s in raw["stages"]
        )
        return CascadeModel(raw["window_size"], features, stages)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Malformed cascade model: {path}") from error
