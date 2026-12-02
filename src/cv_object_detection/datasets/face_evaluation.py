"""Fixed operating-point box evaluation; never rank incomparable detector scores."""

from collections.abc import Sequence

from cv_object_detection.core.models import BoundingBox


def intersection_over_union(first: BoundingBox, second: BoundingBox) -> float:
    overlap = max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1)) * max(
        0.0, min(first.y2, second.y2) - max(first.y1, second.y1)
    )
    area = (first.x2 - first.x1) * (first.y2 - first.y1)
    area += (second.x2 - second.x1) * (second.y2 - second.y1)
    return overlap / (area - overlap)


def match_boxes(
    predictions: Sequence[BoundingBox], truth: Sequence[BoundingBox], threshold: float = 0.5
) -> dict:
    """Maximum-cardinality one-to-one IoU matching using augmenting paths.

    At a fixed operating point scores need not be comparable. Duplicate predictions
    count as false positives. Prefer higher IoU edges, but maximize TP cardinality.
    """
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    edges = [
        sorted(
            [
                (i, intersection_over_union(box, gt))
                for i, gt in enumerate(truth)
                if intersection_over_union(box, gt) >= threshold
            ],
            key=lambda pair: (-pair[1], pair[0]),
        )
        for box in predictions
    ]
    assigned: dict[int, int] = {}

    def visit(prediction: int, seen: set[int]) -> bool:
        for target, _ in edges[prediction]:
            if target in seen:
                continue
            seen.add(target)
            if target not in assigned or visit(assigned[target], seen):
                assigned[target] = prediction
                return True
        return False

    for index in range(len(predictions)):
        visit(index, set())
    matches = [
        {"prediction": p, "truth": t, "iou": intersection_over_union(predictions[p], truth[t])}
        for t, p in sorted(assigned.items())
    ]
    return {
        "tp": len(matches),
        "fp": len(predictions) - len(matches),
        "fn": len(truth) - len(matches),
        "matches": matches,
    }
