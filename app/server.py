"""FastAPI simulation server emulating Teknofest AI in Transportation frame exchange."""

from __future__ import annotations

import logging
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, status
from fastapi.staticfiles import StaticFiles

from app.config import DEFAULT_IMAGES_DIR, Settings
from app.schemas import (
    FrameResponse,
    HealthResponse,
    PredictionAck,
    PredictionPayload,
)

logger = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def discover_images(images_dir: Path) -> List[Path]:
    """Return sorted image files inside the given directory."""
    if not images_dir.exists() or not images_dir.is_dir():
        return []
    return sorted(
        p
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def create_app(
    images_dir: Optional[Path] = None,
    video_name: str = "teknofest_uav_sim_v1",
    session_id: str = "session-1",
    loop_frames: bool = True,
    seed: Optional[int] = None,
) -> FastAPI:
    """Create and configure the FastAPI simulation server."""
    resolved_dir = (images_dir or DEFAULT_IMAGES_DIR).resolve()
    app = FastAPI(
        title="Teknofest UAV Vision Simulation Server",
        description=(
            "Simulates frame streaming, GPS health telemetry, and prediction "
            "submission for aerial object detection and landing zone evaluation."
        ),
        version="1.0.0",
    )

    app.state.images_dir = resolved_dir
    app.state.image_files = discover_images(resolved_dir)
    app.state.video_name = video_name
    app.state.session_id = session_id
    app.state.loop_frames = loop_frames
    app.state.rng = random.Random(seed)
    app.state.frame_index = 0
    app.state.predictions: List[PredictionPayload] = []

    if resolved_dir.exists():
        app.mount(
            "/static/images",
            StaticFiles(directory=str(resolved_dir)),
            name="static-images",
        )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health_check() -> HealthResponse:
        """Return server status and current simulation counters."""
        return HealthResponse(
            available_frames=len(app.state.image_files),
            current_index=app.state.frame_index,
            predictions_recorded=len(app.state.predictions),
        )

    @app.get("/api/v1/frames/next", response_model=FrameResponse, tags=["simulation"])
    def get_next_frame() -> FrameResponse:
        """Serve the next aerial frame metadata and simulated GPS telemetry."""
        image_files: List[Path] = app.state.image_files
        if not image_files:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No simulation images found in {app.state.images_dir}",
            )

        idx: int = app.state.frame_index
        if idx >= len(image_files):
            if not app.state.loop_frames:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="All simulation frames have been served.",
                )
            idx = 0
            app.state.frame_index = 0

        image_path = image_files[idx]
        app.state.frame_index = idx + 1

        health_status = app.state.rng.choice([0, 1])
        if health_status == 0:
            tx, ty = None, None
        else:
            tx = round(app.state.rng.uniform(0.01, 0.05), 4)
            ty = round(app.state.rng.uniform(0.01, 0.05), 4)

        return FrameResponse(
            frame_id=idx + 1,
            image_url=f"/static/images/{image_path.name}",
            image_name=image_path.name,
            video_name=app.state.video_name,
            session=app.state.session_id,
            translation_x=tx,
            translation_y=ty,
            health_status=health_status,
        )

    @app.post(
        "/api/v1/predictions",
        response_model=PredictionAck,
        status_code=status.HTTP_201_CREATED,
        tags=["simulation"],
    )
    def submit_prediction(payload: PredictionPayload) -> PredictionAck:
        """Validate and store a client's detection and translation prediction."""
        app.state.predictions.append(payload)
        logger.info(
            "Recorded frame_id=%d (%s): %d objects, %d translations",
            payload.frame_id,
            payload.image_name,
            len(payload.detected_objects),
            len(payload.detected_translations),
        )
        return PredictionAck(
            frame_id=payload.frame_id,
            received_objects=len(payload.detected_objects),
            received_at=datetime.now(timezone.utc).isoformat(),
        )

    @app.get(
        "/api/v1/predictions",
        response_model=List[PredictionPayload],
        tags=["simulation"],
    )
    def list_predictions() -> List[PredictionPayload]:
        """Return all predictions recorded during the current session."""
        return app.state.predictions

    @app.post("/api/v1/reset", response_model=HealthResponse, tags=["system"])
    def reset_simulation() -> HealthResponse:
        """Reset frame cursor and clear recorded predictions."""
        app.state.frame_index = 0
        app.state.predictions.clear()
        return health_check()

    return app


def run_server(settings: Optional[Settings] = None) -> None:
    """Start the Uvicorn server using configured settings."""
    import uvicorn

    cfg = settings or Settings.from_env()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    app = create_app(
        images_dir=cfg.images_dir,
        video_name=cfg.video_name,
        session_id=cfg.session_id,
        loop_frames=cfg.loop_frames,
    )
    uvicorn.run(app, host=cfg.host, port=cfg.port)
