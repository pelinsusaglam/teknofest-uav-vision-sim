"""Unit tests for landing zone safety rules and visual translation estimation."""

import numpy as np
import pytest

from app.vision import (
    SimulatedObjectDetector,
    TranslationEstimator,
    box_contains,
    evaluate_landing_status,
)


def test_box_contains_true_when_inner_is_strictly_inside() -> None:
    outer = [10.0, 10.0, 100.0, 100.0]
    inner = [25.0, 30.0, 60.0, 80.0]
    assert box_contains(outer, inner) is True


def test_box_contains_false_when_partially_overlapping() -> None:
    outer = [10.0, 10.0, 100.0, 100.0]
    partial = [80.0, 30.0, 120.0, 80.0]
    assert box_contains(outer, partial) is False


def test_evaluate_landing_status_distinguishes_clear_and_occupied_pads() -> None:
    class_ids = [0, 2, 3, 1]
    boxes = [
        [300.0, 300.0, 340.0, 350.0],  # vehicle outside pads -> "-1"
        [10.0, 10.0, 120.0, 120.0],    # clear landing pad -> "1"
        [200.0, 200.0, 400.0, 400.0],  # pad containing vehicle & pedestrian -> "0"
        [220.0, 220.0, 250.0, 260.0],  # pedestrian inside pad 3 -> "-1"
    ]

    results = evaluate_landing_status(class_ids, boxes)

    assert len(results) == 4
    assert [obj.landing_status for obj in results] == ["-1", "1", "0", "-1"]
    assert results[1].top_left_x == 10.0
    assert results[2].bottom_right_y == 400.0


def test_evaluate_landing_status_raises_on_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="Length mismatch"):
        evaluate_landing_status([0, 2], [[0.0, 0.0, 10.0, 10.0]])


def test_translation_estimator_returns_zero_on_first_frame_and_detects_shift() -> None:
    rng = np.random.default_rng(42)
    base = np.zeros((240, 320, 3), dtype=np.uint8)
    # Create textured patches so ORB extracts repeatable keypoints
    for _ in range(40):
        x = int(rng.integers(30, 270))
        y = int(rng.integers(30, 190))
        color = tuple(int(c) for c in rng.integers(80, 255, size=3))
        base[y : y + 12, x : x + 12] = color

    shifted = np.roll(base, shift=(8, 16), axis=(0, 1))

    estimator = TranslationEstimator()
    first = estimator.estimate(base)
    second = estimator.estimate(shifted)

    assert (first.translation_x, first.translation_y) == (0.0, 0.0)
    assert second.translation_x == pytest.approx(16 / 320, abs=0.015)
    assert second.translation_y == pytest.approx(8 / 240, abs=0.015)


def test_simulated_detector_alternates_occupied_state() -> None:
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    detector = SimulatedObjectDetector()

    res1 = evaluate_landing_status(**detector.predict(image).__dict__)
    res2 = evaluate_landing_status(**detector.predict(image).__dict__)

    assert [o.landing_status for o in res1] == ["1", "1", "-1"]
    assert [o.landing_status for o in res2] == ["1", "0", "-1"]
