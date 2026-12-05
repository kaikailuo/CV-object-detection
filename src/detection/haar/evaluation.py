"""IoU and maximum-cardinality one-to-one box matching, using standard Python."""

from math import isfinite


def validate_box(box, width, height):
    if (
        not isinstance(box, (tuple, list))
        or len(box) != 4
        or any(type(v) not in (int, float) or not isfinite(v) for v in box)
        or not 0 <= box[0] < box[2] <= width
        or not 0 <= box[1] < box[3] <= height
    ):
        raise ValueError("Box must be finite, half-open xyxy inside the original image")


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0,
        min(a[3], b[3]) - max(a[1], b[1]),
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union else 0.0


def match_counts(predictions, targets, threshold=0.5):
    if not isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0,1]")
    edges = [
        [j for j, target in enumerate(targets) if iou(pred, target) >= threshold]
        for pred in predictions
    ]
    # Iterative augmenting paths avoid both greedy undercount and recursion limits.
    target_owner = {}
    prediction_target = {}
    for start in range(len(predictions)):
        queue = [start]
        visited_predictions = {start}
        previous = {}
        free_target = None
        for pred in queue:
            for target in edges[pred]:
                if target in previous:
                    continue
                previous[target] = pred
                if target not in target_owner:
                    free_target = target
                    break
                owner = target_owner[target]
                if owner not in visited_predictions:
                    visited_predictions.add(owner)
                    queue.append(owner)
            if free_target is not None:
                break
        while free_target is not None:
            pred = previous[free_target]
            old_target = prediction_target.get(pred)
            target_owner[free_target] = pred
            prediction_target[pred] = free_target
            free_target = old_target
    tp = len(target_owner)
    return {"tp": tp, "fp": len(predictions) - tp, "fn": len(targets) - tp}


def summarize(tp, fp, fn):
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }
