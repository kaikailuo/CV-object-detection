"""Browser request contracts, separate from the core Python result protocol."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TaskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    source_kind: Literal["video", "camera"] = "video"
    upload_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    camera_index: int = Field(default=0, ge=0, le=9)
    mode: Literal["face", "pedestrian", "both"] = "both"
    pedestrian_preset: Literal[
        "baseline", "v1b", "hnm_single_stage", "two_stage_best", "realtime_fast"
    ] = "v1b"
    face_cascade: Literal["default", "alt"] = "default"
    face_scale_factor: float = Field(default=1.1, ge=1.01, le=2.0)
    face_min_neighbors: int = Field(default=3, ge=0, le=30)
    face_min_size: int = Field(default=24, ge=12, le=512)
    face_equalize_hist: bool = False
    blur_kernel: Literal[0, 3, 5, 7] = 0
    max_frames: int | None = Field(default=None, ge=1, le=1000000)
    save_video: bool = True
