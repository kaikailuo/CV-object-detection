"""Explicit reference-scale settings; learned XML weights are never imported."""

from .training import TrainConfig


def opencv_structure(*, workers: int = 8, pilot: bool = False) -> TrainConfig:
    """OpenCV-size cascade with this project's documented Discrete AdaBoost.

    OpenCV traincascade also supports DAB, but its default is Gentle AdaBoost.
    This does not recover the historical pretrained model's training recipe.
    The pilot feature subset is only a cost probe, not the full search space.
    """
    return TrainConfig(window_size=24, feature_step=1,
                       max_features=4096 if pilot else 162336,
                       max_stages=1 if pilot else 25, max_weak_per_stage=211,
                       stage_hit_rate=0.995, stage_false_positive_rate=0.5,
                       max_negatives=2000, mining_stride=4, mining_scale_factor=1.1,
                       seed=0, workers=workers, require_stage_target=True)
