"""Application configuration loaded from environment variables with safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGES_DIR = PROJECT_ROOT / "static" / "images"


@dataclass(frozen=True)
class Settings:
    """Configuration settings for the simulation server and vision client."""

    host: str = "127.0.0.1"
    port: int = 8000
    images_dir: Path = DEFAULT_IMAGES_DIR
    video_name: str = "teknofest_uav_sim_v1"
    session_id: str = "session-1"
    loop_frames: bool = True
    model_path: Optional[Path] = None
    request_timeout: float = 10.0
    poll_interval: float = 1.0
    user_id: str = "team-client-1"

    @property
    def base_url(self) -> str:
        """Return the HTTP base URL for the configured server."""
        return f"http://{self.host}:{self.port}"

    @classmethod
    def from_env(cls) -> "Settings":
        """Build a Settings instance from environment variables."""
        images_env = os.getenv("SIM_IMAGES_DIR")
        model_env = os.getenv("SIM_MODEL_PATH")
        return cls(
            host=os.getenv("SIM_HOST", "127.0.0.1"),
            port=int(os.getenv("SIM_PORT", "8000")),
            images_dir=Path(images_env) if images_env else DEFAULT_IMAGES_DIR,
            video_name=os.getenv("SIM_VIDEO_NAME", "teknofest_uav_sim_v1"),
            session_id=os.getenv("SIM_SESSION_ID", "session-1"),
            loop_frames=os.getenv("SIM_LOOP_FRAMES", "true").lower() == "true",
            model_path=Path(model_env) if model_env else None,
            request_timeout=float(os.getenv("SIM_REQUEST_TIMEOUT", "10.0")),
            poll_interval=float(os.getenv("SIM_POLL_INTERVAL", "1.0")),
            user_id=os.getenv("SIM_USER_ID", "team-client-1"),
        )
