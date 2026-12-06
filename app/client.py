"""Client runner that fetches frames, runs vision inference, and submits predictions."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import List, Optional
from urllib.parse import urljoin

import cv2
import numpy as np
import requests

from app.config import Settings
from app.schemas import FrameResponse, PredictionAck, PredictionPayload
from app.vision import (
    ObjectDetector,
    SimulatedObjectDetector,
    TranslationEstimator,
    YoloObjectDetector,
    evaluate_landing_status,
)

logger = logging.getLogger(__name__)


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode JPEG/PNG bytes into an OpenCV BGR image."""
    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Failed to decode image bytes.")
    return image


class SimulationClient:
    """Coordinates frame retrieval, vision processing, and prediction submission."""

    def __init__(
        self,
        base_url: str,
        detector: ObjectDetector,
        user_id: str = "team-client-1",
        timeout: float = 10.0,
        session: Optional[requests.Session] = None,
        translator: Optional[TranslationEstimator] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.detector = detector
        self.user_id = user_id
        self.timeout = timeout
        self.session = session or requests.Session()
        self.translator = translator or TranslationEstimator()

    def fetch_next_frame(self) -> FrameResponse:
        """Request the next frame metadata from the simulation server."""
        endpoint = urljoin(self.base_url, "api/v1/frames/next")
        response = self.session.get(endpoint, timeout=self.timeout)
        response.raise_for_status()
        return FrameResponse(**response.json())

    def fetch_image(self, image_url: str) -> np.ndarray:
        """Download and decode a frame image from the server."""
        full_url = urljoin(self.base_url, image_url.lstrip("/"))
        response = self.session.get(full_url, timeout=self.timeout)
        response.raise_for_status()
        return decode_image_bytes(response.content)

    def submit_prediction(self, payload: PredictionPayload) -> PredictionAck:
        """Send detection and translation results back to the server."""
        endpoint = urljoin(self.base_url, "api/v1/predictions")
        response = self.session.post(
            endpoint,
            json=payload.model_dump(),
            timeout=self.timeout,
        )
        response.raise_for_status()
        return PredictionAck(**response.json())

    def process_next_frame(self) -> PredictionAck:
        """Execute one full fetch -> detect -> evaluate -> submit cycle."""
        frame = self.fetch_next_frame()
        image = self.fetch_image(frame.image_url)

        detections = self.detector.predict(image)
        evaluated_objects = evaluate_landing_status(
            detections.class_ids,
            detections.boxes,
        )
        translation = self.translator.estimate(image)

        payload = PredictionPayload(
            frame_id=frame.frame_id,
            user=self.user_id,
            image_name=frame.image_name,
            detected_objects=evaluated_objects,
            detected_translations=[translation],
        )
        ack = self.submit_prediction(payload)
        logger.info(
            "Frame %d (%s) processed: %d objects, translation=(%.4f, %.4f), status=%s",
            frame.frame_id,
            frame.image_name,
            len(evaluated_objects),
            translation.translation_x,
            translation.translation_y,
            ack.status,
        )
        return ack

    def run(self, max_frames: Optional[int] = None, interval: float = 1.0) -> int:
        """Continuously process frames until max_frames is reached or interrupted."""
        processed = 0
        while max_frames is None or processed < max_frames:
            try:
                self.process_next_frame()
                processed += 1
            except requests.HTTPError as exc:
                if exc.response is not None and exc.response.status_code == 404:
                    logger.info("No more frames available on server; stopping client.")
                    break
                logger.error("HTTP error during frame processing: %s", exc)
            except requests.RequestException as exc:
                logger.error("Connection error talking to server: %s", exc)

            if max_frames is None or processed < max_frames:
                time.sleep(interval)

        return processed


def build_detector(model_path: Optional[Path], use_mock: bool) -> ObjectDetector:
    """Instantiate either the YOLO detector or the simulated demo detector."""
    if use_mock or model_path is None:
        if not use_mock:
            logger.warning(
                "No YOLO model path provided; falling back to SimulatedObjectDetector."
            )
        return SimulatedObjectDetector()
    return YoloObjectDetector(model_path)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the simulation client."""
    cfg = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Run the UAV vision client against the Teknofest simulation server."
    )
    parser.add_argument(
        "--server-url",
        default=cfg.base_url,
        help="Base URL of the simulation server (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=cfg.model_path,
        help="Path to YOLO .pt weights file. Omit or pass --mock for demo mode.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use SimulatedObjectDetector instead of loading YOLO weights.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional limit on frames to process before exiting.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=cfg.poll_interval,
        help="Delay in seconds between consecutive frames (default: %(default)s)",
    )
    parser.add_argument(
        "--user-id",
        default=cfg.user_id,
        help="Team or client identifier sent in prediction payloads.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entrypoint for the simulation client."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    detector = build_detector(model_path=args.model, use_mock=args.mock)
    client = SimulationClient(
        base_url=args.server_url,
        detector=detector,
        user_id=args.user_id,
    )
    try:
        client.run(max_frames=args.max_frames, interval=args.interval)
    except KeyboardInterrupt:
        logger.info("Client stopped by user.")
