"""Opt-in Norfair causal wrapper; never changes frozen detector defaults.

Norfair must be provided in an isolated runtime; NumPy 2 is outside its metadata
constraint. Experiments do not certify dependency compatibility for production.
"""

import numpy as np
from norfair import Detection, Tracker
from norfair.filter import OptimizedKalmanFilterFactory

PROFILES = {
    "A1": {"face": (1, 1, 2.0, 0.2), "person": (2, 1, 4.0, 0.2)},
    "A2": {"face": (2, 2, 6.0, 0.1), "person": (3, 2, 8.0, 0.1)},
    "A3": {"face": (4, 4, 12.0, 0.03), "person": (5, 3, 16.0, 0.03)},
}


class TemporalStabilizer:
    def __init__(self, profile):
        self.profile = profile
        self.reset()

    def reset(self):
        self.trackers = {}
        for label, (delay, _hold, noise, process) in PROFILES[self.profile].items():
            self.trackers[label] = Tracker(
                distance_function="iou",
                distance_threshold=0.7,
                initialization_delay=delay,
                hit_counter_max=max(10, delay + 2),
                filter_factory=OptimizedKalmanFilterFactory(R=noise, Q=process),
            )

    def update(self, raw, index, width, height, *, cut=False):
        if cut:
            self.reset()
        output = []
        for label, tracker in self.trackers.items():
            detections = []
            for d in raw:
                if d["class_name"] == label:
                    b = d["bbox"]
                    detections.append(
                        Detection(
                            points=np.array([[b["x1"], b["y1"]], [b["x2"], b["y2"]]]),
                            data={"frame": index, "raw": d},
                            label=label,
                        )
                    )
            for track in tracker.update(detections=detections):
                last = track.last_detection.data
                gap = index - last["frame"]
                if gap > PROFILES[self.profile][label][1]:
                    continue
                p = track.estimate
                x1, x2 = np.clip(p[:, 0], 0, width)
                y1, y2 = np.clip(p[:, 1], 0, height)
                if x2 <= x1 or y2 <= y1:
                    continue
                output.append(
                    {
                        "class_name": label,
                        "bbox": dict(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)),
                        "track_id": track.id,
                        "predicted": gap > 0,
                        "frames_since_observation": gap,
                        "score": None if gap else last["raw"].get("score"),
                        "score_type": "temporal_prediction"
                        if gap
                        else last["raw"].get("score_type"),
                        "provenance": "norfair_kalman",
                        "last_observation": last["frame"],
                    }
                )
        return output
