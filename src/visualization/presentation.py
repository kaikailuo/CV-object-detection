"""Compact optional renderer, shared by the experimental online/replay entry."""

import cv2


def draw_presentation(image, detections, fps=None, metric_label="process"):
    image = image.copy()
    scale = max(0.4, min(1.0, image.shape[1] / 1280))
    thickness = max(1, round(image.shape[1] / 640))
    for d in detections:
        b = d["bbox"]
        color = (0, 220, 255) if d["class_name"] == "face" else (255, 180, 0)
        x1, y1 = int(b["x1"]), int(b["y1"])
        x2, y2 = (
            min(image.shape[1] - 1, int(b["x2"]) - 1),
            min(image.shape[0] - 1, int(b["y2"]) - 1),
        )
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        label = d["class_name"] + (" ~" if d.get("predicted") else "")
        (tw, th), _ = cv2.getTextSize(label, 0, scale, 1)
        tx = min(x1, max(0, image.shape[1] - tw - 3))
        ty = y1 - 5 if y1 > th + 7 else min(image.shape[0] - 3, y1 + th + 5)
        cv2.rectangle(image, (tx, max(0, ty - th - 3)), (tx + tw + 2, ty + 2), (20, 20, 20), -1)
        cv2.putText(image, label, (tx + 1, ty), 0, scale, color, 1, cv2.LINE_AA)
    if fps is not None:
        cv2.putText(image, f"{metric_label} {fps:.1f} FPS", (5, 18), 0, 0.45, (255, 255, 255), 1)
    return image
