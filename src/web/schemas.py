"""Browser request contracts, separate from the core Python result protocol."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.configuration import load_config


def face_default(key):
    return load_config("face")["opencv"][key]


class TaskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    source_kind: Literal["video", "camera"] = "video"
    upload_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    camera_index: int = Field(default=0, ge=0, le=9)
    mode: Literal["face", "pedestrian", "both"] = "both"
    pedestrian_preset: Literal["baseline", "enhanced"] = Field(
        default_factory=lambda: load_config("pedestrian")["default_preset"]
    )
    face_cascade: Literal["default", "alt"] = Field(default_factory=lambda: face_default("cascade"))
    face_scale_factor: float = Field(
        default_factory=lambda: face_default("scale_factor"), ge=1.01, le=2.0
    )
    face_min_neighbors: int = Field(
        default_factory=lambda: face_default("min_neighbors"), ge=0, le=30
    )
    face_min_size: int = Field(default_factory=lambda: face_default("min_size")[0], ge=12, le=512)
    face_equalize_hist: bool = Field(default_factory=lambda: face_default("equalize_hist"))
    blur_kernel: Literal[0, 3, 5, 7] = 0
    max_frames: int | None = Field(default=None, ge=1, le=1000000)
    save_video: bool = True
