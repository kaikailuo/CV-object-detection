"""B inference: standard library + existing project math, with no cv2 imports.

Only the pinned upright, stump-based Default XML is accepted. Numeric rules follow
OpenCV 4.12 HaarEvaluator::setWindow, OptFeature::calc and predictOrderedStump.
The project's scanner and grouping are used unchanged, rather than porting native
OpenCV search. C's CascadeModel and its normalization remain untouched.
"""

import hashlib
import math
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from src.detection.haar.features import (
    HaarFeature,
    IntegralImage,
    Rectangle,
)

XML_SHA256 = "0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0"
WEAK_PER_STAGE = (
    9,
    16,
    27,
    32,
    52,
    53,
    62,
    72,
    83,
    91,
    99,
    115,
    127,
    135,
    136,
    137,
    159,
    155,
    169,
    196,
    197,
    181,
    199,
    211,
    200,
)
SCORE_TYPE = "xml_last_stage_leaf_sum_minus_effective_threshold"


def f32(value: float) -> float:
    """Round one operation to IEEE binary32, without a NumPy dependency."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def effective_threshold(value: float) -> float:
    return f32(f32(value) - f32(1e-5))


@dataclass(frozen=True)
class LeafStump:
    feature_index: int
    threshold: float
    left: float
    right: float

    def leaf(self, value: float) -> float:
        # As in OpenCV: equality takes the right leaf.
        return self.left if value < self.threshold else self.right


@dataclass(frozen=True)
class XMLStage:
    xml_threshold: float
    threshold: float
    weak_classifiers: tuple[LeafStump, ...]


@dataclass(frozen=True)
class Normalization:
    total: int
    squares: int
    discriminant: int
    inverse: float
    accepted: bool


def normalization(integral: IntegralImage, x: int, y: int) -> Normalization:
    # Interior 22x22, not C's full 24x24 with a standard-deviation floor.
    total = integral.rectangle_sum(x + 1, y + 1, 22, 22)
    squares = integral.rectangle_sum(x + 1, y + 1, 22, 22, square=True)
    discriminant = 484 * squares - total * total
    inverse = f32(1 / math.sqrt(discriminant)) if discriminant > 0 else 1.0
    return Normalization(
        total,
        squares,
        discriminant,
        inverse,
        discriminant > 0 and 484 * inverse < 0.1,
    )


def feature_response(
    integral: IntegralImage,
    feature: HaarFeature,
    x: int,
    y: int,
    inverse: float,
) -> float:
    # Reuse the project's Haar computation. With this pinned XML, integer weights
    # and 24x24 uint8 sums are exactly representable in binary32, including every
    # partial weighted sum. Only multiplication by inverse requires rounding.
    raw = integral.feature_value(feature, x, y, 1.0)
    return f32(f32(raw) * inverse)


@dataclass(frozen=True)
class DefaultCascade:
    features: tuple[HaarFeature, ...]
    stages: tuple[XMLStage, ...]
    sha256: str
    window_size: int = 24

    def classify(self, integral: IntegralImage, x: int, y: int) -> tuple[bool, float]:
        return self._classify(integral, x, y, None)

    def trace(self, integral: IntegralImage, x: int = 0, y: int = 0) -> dict:
        trace = {"stages": []}
        accepted, margin = self._classify(integral, x, y, trace)
        trace.update(
            accepted=accepted, margin=margin if trace["normalization"]["accepted"] else None
        )
        return trace

    def _classify(self, integral, x, y, trace):
        if (
            type(x) is not int
            or type(y) is not int
            or min(x, y) < 0
            or x + 24 > integral.width
            or y + 24 > integral.height
        ):
            raise ValueError("24x24 window must be inside the image")
        norm = normalization(integral, x, y)
        if trace is not None:
            trace["normalization"] = vars(norm)
            trace["first_reject_stage"] = None
        if not norm.accepted:
            if trace is not None:
                trace["rejection"] = "low_variance"
            return False, 0.0  # No score is emitted for rejected windows.
        cache = {}
        margin = 0.0
        for index, stage in enumerate(self.stages, 1):
            score = 0.0  # OpenCV's stump predictor accumulates float leaves in double.
            weak_trace = [] if trace is not None else None
            for weak in stage.weak_classifiers:
                if weak.feature_index not in cache:
                    cache[weak.feature_index] = feature_response(
                        integral,
                        self.features[weak.feature_index],
                        x,
                        y,
                        norm.inverse,
                    )
                value = cache[weak.feature_index]
                leaf = weak.leaf(value)
                score += leaf
                if weak_trace is not None:
                    weak_trace.append(
                        {
                            "feature_index": weak.feature_index,
                            "value": value,
                            "left": value < weak.threshold,
                            "leaf": leaf,
                        }
                    )
            margin = score - stage.threshold
            if trace is not None:
                trace["stages"].append(
                    {
                        "index": index,
                        "sum": score,
                        "threshold": stage.threshold,
                        "margin": margin,
                        "weak": weak_trace,
                    }
                )
            if score < stage.threshold:
                if trace is not None:
                    trace.update(first_reject_stage=index, rejection="cascade")
                return False, margin
        if trace is not None:
            trace["rejection"] = None
        return True, margin

    def structure(self) -> dict:
        weak = [w for stage in self.stages for w in stage.weak_classifiers]
        return {
            "model_sha256": self.sha256,
            "window": [24, 24],
            "stage_count": len(self.stages),
            "feature_count": len(self.features),
            "weak_count": len(weak),
            "weak_per_stage": [len(stage.weak_classifiers) for stage in self.stages],
            "referenced_features": len({w.feature_index for w in weak}),
            "tilted": False,
            "score_type": SCORE_TYPE,
            "score_is_probability": False,
            "extra_score_gate": None,
            "stages": [
                {"xml_threshold": s.xml_threshold, "effective_threshold": s.threshold}
                for s in self.stages
            ],
        }


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Non-finite XML parameter")
    return value


def _parse_xml(payload: bytes, digest: str) -> DefaultCascade:
    """Structural checks remain explicit even after the public hash restriction."""
    root = ET.fromstring(payload)
    cascade = root.find("cascade")
    if cascade is None or cascade.findtext("stageType") != "BOOST":
        raise ValueError("Expected a BOOST cascade")
    if (
        cascade.findtext("featureType") != "HAAR"
        or cascade.findtext("width") != "24"
        or cascade.findtext("height") != "24"
        or cascade.findtext("featureParams/maxCatCount") != "0"
    ):
        raise ValueError("Only fixed 24x24 ordered HAAR is supported")
    features = []
    for record in cascade.findall("features/_"):
        if record.findtext("tilted", "0") != "0":
            raise ValueError("Tilted features are unsupported")
        rectangles = []
        for entry in record.findall("rects/_"):
            values = [_finite(s) for s in entry.text.split()]
            if len(values) != 5 or any(v != int(v) for v in values):
                raise ValueError("Expected five integer rectangle parameters")
            rectangle = Rectangle(*map(int, values))
            if (
                rectangle.x + rectangle.width > 24
                or rectangle.y + rectangle.height > 24
                or rectangle.weight not in (-1, 2, 3)
            ):
                raise ValueError("Rectangle outside pinned Default feature domain")
            rectangles.append(rectangle)
        if len(rectangles) not in (2, 3):
            raise ValueError("Expected two or three upright rectangles")
        # Guarantees exact partial sums when using the shared integer Haar path.
        if sum(abs(r.weight) * r.width * r.height * 255 for r in rectangles) >= 2**24:
            raise ValueError("Feature exceeds exact binary32 integer range")
        features.append(HaarFeature(tuple(rectangles)))
    stages = []
    for record in cascade.findall("stages/_"):
        weak = []
        for node in record.findall("weakClassifiers/_"):
            internal = node.findtext("internalNodes").split()
            leaves = node.findtext("leafValues").split()
            if len(internal) != 4 or internal[:2] != ["0", "-1"] or len(leaves) != 2:
                raise ValueError("Only ordered single-node weak classifiers are supported")
            feature_index = int(internal[2])
            if not 0 <= feature_index < len(features):
                raise ValueError("Missing feature reference")
            weak.append(
                LeafStump(
                    feature_index, f32(_finite(internal[3])), *(f32(_finite(v)) for v in leaves)
                )
            )
        if int(record.findtext("maxWeakCount")) != len(weak):
            raise ValueError("Inconsistent stage weak count")
        threshold = _finite(record.findtext("stageThreshold"))
        stages.append(XMLStage(threshold, effective_threshold(threshold), tuple(weak)))
    if (
        len(features) != 2913
        or tuple(len(s.weak_classifiers) for s in stages) != WEAK_PER_STAGE
        or int(cascade.findtext("stageNum")) != 25
    ):
        raise ValueError("Unexpected Default cascade structure")
    return DefaultCascade(tuple(features), tuple(stages), digest)


def load_default_xml(path: Path) -> DefaultCascade:
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != XML_SHA256:
        raise ValueError(f"Only pinned OpenCV Default XML is supported: {digest}")
    return _parse_xml(payload, digest)
