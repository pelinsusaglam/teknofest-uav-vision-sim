"""Pydantic schemas defining the server-client API contract."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

LandingStatus = Literal["-1", "0", "1"]


class FrameResponse(BaseModel):
    """Metadata for a single aerial frame served to the client."""

    frame_id: int = Field(..., ge=1, description="1-based sequential frame identifier.")
    image_url: str = Field(..., description="Relative URL path to fetch the frame image.")
    image_name: str = Field(..., description="Filename of the served frame.")
    video_name: str = Field(..., description="Identifier of the simulated flight sequence.")
    session: str = Field(..., description="Simulation session identifier.")
    translation_x: Optional[float] = Field(
        None,
        description="Simulated reference X translation when GPS health is nominal.",
    )
    translation_y: Optional[float] = Field(
        None,
        description="Simulated reference Y translation when GPS health is nominal.",
    )
    health_status: Literal[0, 1] = Field(
        ...,
        description="Simulated GPS health flag (1 = healthy, 0 = GPS-denied).",
    )


class DetectedObject(BaseModel):
    """Single detected object with Teknofest landing zone safety classification."""

    class_id: int = Field(..., ge=0, description="Detected class ID from the object detector.")
    landing_status: LandingStatus = Field(
        ...,
        description="'-1' = non-landing object, '1' = safe landing zone, '0' = occupied landing zone.",
    )
    top_left_x: float
    top_left_y: float
    bottom_right_x: float
    bottom_right_y: float


class TranslationEstimate(BaseModel):
    """Estimated frame-to-frame camera translation vector."""

    translation_x: float
    translation_y: float


class PredictionPayload(BaseModel):
    """Detection and translation results submitted by the client for one frame."""

    frame_id: int = Field(..., ge=1)
    user: str = Field(..., min_length=1)
    image_name: str = Field(..., min_length=1)
    detected_objects: List[DetectedObject] = Field(default_factory=list)
    detected_translations: List[TranslationEstimate] = Field(default_factory=list)


class PredictionAck(BaseModel):
    """Acknowledgement returned by the server after storing a prediction."""

    status: Literal["accepted"] = "accepted"
    frame_id: int
    received_objects: int
    received_at: str


class HealthResponse(BaseModel):
    """Server health and simulation progress summary."""

    status: Literal["ok"] = "ok"
    available_frames: int
    current_index: int
    predictions_recorded: int
