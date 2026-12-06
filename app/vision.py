"""Computer vision pipeline: object detection, landing zone rules, and translation estimation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, Tuple, Union

import cv2
import numpy as np

from app.schemas import DetectedObject, LandingStatus, TranslationEstimate

NON_LANDING_CLASSES = frozenset({0, 1})
LANDING_ZONE_CLASSES = frozenset({2, 3})


@dataclass(frozen=True)
class DetectionResult:
    """Raw object detector output for a single frame."""

    class_ids: List[int]
    boxes: List[List[float]]


class ObjectDetector(Protocol):
    """Interface for frame-level object detectors."""

    def predict(self, image: np.ndarray) -> DetectionResult:
        """Run object detection on a BGR OpenCV image."""
        ...


def format_box_coordinates(box: Sequence[float]) -> Dict[str, float]:
    """Round [x1, y1, x2, y2] coordinates to two decimal places."""
    return {
        "top_left_x": round(float(box[0]), 2),
        "top_left_y": round(float(box[1]), 2),
        "bottom_right_x": round(float(box[2]), 2),
        "bottom_right_y": round(float(box[3]), 2),
    }


def box_contains(outer: Sequence[float], inner: Sequence[float]) -> bool:
    """Return True if the inner [x1, y1, x2, y2] box lies completely inside outer."""
    return (
        outer[0] <= inner[0] <= outer[2]
        and outer[1] <= inner[1] <= outer[3]
        and outer[0] <= inner[2] <= outer[2]
        and outer[1] <= inner[3] <= outer[3]
    )


def evaluate_landing_status(
    class_ids: Sequence[int],
    boxes: Sequence[Sequence[float]],
) -> List[DetectedObject]:
    """Classify each detected object's landing safety according to Teknofest rules.

    - Classes 0, 1 (vehicles/pedestrians): landing_status = "-1"
    - Classes 2, 3 (landing zones): "1" if clear, "0" if another box lies inside it
    """
    if len(class_ids) != len(boxes):
        raise ValueError(
            f"Length mismatch: got {len(class_ids)} class_ids and {len(boxes)} boxes."
        )

    evaluated: List[DetectedObject] = []
    for idx, raw_cls in enumerate(class_ids):
        cls_id = int(raw_cls)
        landing_status: LandingStatus = "-1"

        if cls_id in LANDING_ZONE_CLASSES:
            landing_status = "1"
            for other_idx in range(len(boxes)):
                if idx != other_idx and box_contains(boxes[idx], boxes[other_idx]):
                    landing_status = "0"
                    break

        coords = format_box_coordinates(boxes[idx])
        evaluated.append(
            DetectedObject(
                class_id=cls_id,
                landing_status=landing_status,
                **coords,
            )
        )

    return evaluated


class YoloObjectDetector:
    """Ultralytics YOLO detector that loads weights once at initialization."""

    def __init__(self, model_path: Union[str, Path]) -> None:
        from ultralytics import YOLO

        resolved = Path(model_path)
        if not resolved.exists():
            raise FileNotFoundError(f"YOLO model weights not found: {resolved}")
        self._model = YOLO(str(resolved))

    def predict(self, image: np.ndarray) -> DetectionResult:
        """Run YOLO inference on an OpenCV BGR image."""
        results = self._model.predict(source=image, verbose=False)
        boxes = results[0].boxes
        class_ids = [int(c) for c in boxes.cls.tolist()]
        xyxy = [[float(v) for v in row] for row in boxes.xyxy.tolist()]
        return DetectionResult(class_ids=class_ids, boxes=xyxy)


class SimulatedObjectDetector:
    """Deterministic demo detector for running the pipeline without private .pt weights."""

    def __init__(self) -> None:
        self._step = 0

    def predict(self, image: np.ndarray) -> DetectionResult:
        """Generate synthetic bounding boxes scaled to the input frame size."""
        height, width = image.shape[:2]
        self._step += 1

        # Clear landing pad (class 2 -> landing_status "1")
        clear_pad = [width * 0.10, height * 0.15, width * 0.35, height * 0.40]
        # Second landing pad (class 3), occupied on even steps
        occupied_pad = [width * 0.55, height * 0.20, width * 0.85, height * 0.55]
        # Vehicle (class 0 -> landing_status "-1")
        if self._step % 2 == 0:
            vehicle = [width * 0.62, height * 0.28, width * 0.74, height * 0.42]
        else:
            vehicle = [width * 0.40, height * 0.65, width * 0.52, height * 0.80]

        return DetectionResult(
            class_ids=[2, 3, 0],
            boxes=[clear_pad, occupied_pad, vehicle],
        )


class TranslationEstimator:
    """Estimates normalized frame-to-frame camera translation via ORB keypoint matching."""

    def __init__(self, max_features: int = 500, min_matches: int = 4) -> None:
        self._orb = cv2.ORB_create(nfeatures=max_features)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._min_matches = min_matches
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_kp: Tuple[cv2.KeyPoint, ...] = ()
        self._prev_desc: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Clear previous frame state."""
        self._prev_gray = None
        self._prev_kp = ()
        self._prev_desc = None

    def estimate(self, image: np.ndarray) -> TranslationEstimate:
        """Estimate normalized (dx, dy) displacement relative to the previous frame."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self._orb.detectAndCompute(gray, None)

        if (
            self._prev_gray is None
            or self._prev_desc is None
            or descriptors is None
            or self._prev_gray.shape != gray.shape
        ):
            self._prev_gray = gray
            self._prev_kp = tuple(keypoints)
            self._prev_desc = descriptors
            return TranslationEstimate(translation_x=0.0, translation_y=0.0)

        matches = self._matcher.match(self._prev_desc, descriptors)
        if len(matches) < self._min_matches:
            self._prev_gray = gray
            self._prev_kp = tuple(keypoints)
            self._prev_desc = descriptors
            return TranslationEstimate(translation_x=0.0, translation_y=0.0)

        dx_values = [
            keypoints[m.trainIdx].pt[0] - self._prev_kp[m.queryIdx].pt[0]
            for m in matches
        ]
        dy_values = [
            keypoints[m.trainIdx].pt[1] - self._prev_kp[m.queryIdx].pt[1]
            for m in matches
        ]

        height, width = gray.shape[:2]
        median_dx = float(np.median(dx_values)) / max(width, 1)
        median_dy = float(np.median(dy_values)) / max(height, 1)

        self._prev_gray = gray
        self._prev_kp = tuple(keypoints)
        self._prev_desc = descriptors

        return TranslationEstimate(
            translation_x=round(median_dx, 4),
            translation_y=round(median_dy, 4),
        )
