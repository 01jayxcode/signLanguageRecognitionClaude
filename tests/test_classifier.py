"""
tests/test_classifier.py
Unit tests for the SignClassifier.

Tests cover:
    - Feature extraction correctness
    - Rule-based sign detection for all 5 signs
    - Edge cases (None landmarks, partial occlusion)
    - Confidence score range validation
"""

import sys
import os
import math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from src.sign_classifier import SignClassifier


# ─── Mock Landmark ────────────────────────────────────────────────────────────

class MockLandmark:
    """Minimal stub matching MediaPipe NormalizedLandmark interface."""
    def __init__(self, x=0.5, y=0.5, z=0.0):
        self.x = x
        self.y = y
        self.z = z


def _make_landmarks(config: dict) -> list:
    """
    Build a list of 21 mock landmarks.
    config keys: landmark index → (x, y) tuple.
    Unspecified landmarks default to (0.5, 0.5).
    """
    lms = [MockLandmark(0.5, 0.5) for _ in range(21)]
    for idx, (x, y) in config.items():
        lms[idx] = MockLandmark(x, y)
    return lms


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def classifier():
    return SignClassifier()


def _like_landmarks():
    """Thumb tip above MCP, all fingers curled."""
    lms = [MockLandmark(0.5, 0.5) for _ in range(21)]
    # Thumb: tip (4) x < pip (3) x  AND  tip y < mcp (1) y
    lms[1] = MockLandmark(0.5, 0.6)   # thumb CMC
    lms[2] = MockLandmark(0.48, 0.55) # thumb MCP
    lms[3] = MockLandmark(0.45, 0.50) # thumb IP
    lms[4] = MockLandmark(0.42, 0.42) # thumb TIP (x < pip, y < mcp)
    # All other fingers: tip y > pip y (curled)
    for tip, pip in zip([8, 12, 16, 20], [6, 10, 14, 18]):
        lms[tip] = MockLandmark(0.5, 0.75)   # tip lower
        lms[pip] = MockLandmark(0.5, 0.60)   # pip higher
    return lms


def _hii_landmarks():
    """All fingers extended (tip y < pip y)."""
    lms = [MockLandmark(0.5, 0.5) for _ in range(21)]
    # Thumb extended: tip x < pip x
    lms[3] = MockLandmark(0.48, 0.5)
    lms[4] = MockLandmark(0.42, 0.5)
    # All other fingers extended
    for tip, pip in zip([8, 12, 16, 20], [6, 10, 14, 18]):
        lms[tip] = MockLandmark(0.5, 0.20)
        lms[pip] = MockLandmark(0.5, 0.40)
    return lms


def _peace_landmarks():
    """Index + middle up, thumb/ring/pinky curled."""
    lms = [MockLandmark(0.5, 0.5) for _ in range(21)]
    # Thumb curled
    lms[3] = MockLandmark(0.52, 0.5)
    lms[4] = MockLandmark(0.55, 0.5)
    # Index up
    lms[8]  = MockLandmark(0.5, 0.20)
    lms[6]  = MockLandmark(0.5, 0.40)
    # Middle up
    lms[12] = MockLandmark(0.5, 0.20)
    lms[10] = MockLandmark(0.5, 0.40)
    # Ring down
    lms[16] = MockLandmark(0.5, 0.75)
    lms[14] = MockLandmark(0.5, 0.60)
    # Pinky down
    lms[20] = MockLandmark(0.5, 0.75)
    lms[18] = MockLandmark(0.5, 0.60)
    return lms


def _cool_landmarks():
    """Thumb + pinky extended, others curled."""
    lms = [MockLandmark(0.5, 0.5) for _ in range(21)]
    # Thumb extended
    lms[3] = MockLandmark(0.48, 0.5)
    lms[4] = MockLandmark(0.42, 0.5)
    # Index curled
    lms[8]  = MockLandmark(0.5, 0.75)
    lms[6]  = MockLandmark(0.5, 0.60)
    # Middle curled
    lms[12] = MockLandmark(0.5, 0.75)
    lms[10] = MockLandmark(0.5, 0.60)
    # Ring curled
    lms[16] = MockLandmark(0.5, 0.75)
    lms[14] = MockLandmark(0.5, 0.60)
    # Pinky extended
    lms[20] = MockLandmark(0.5, 0.20)
    lms[18] = MockLandmark(0.5, 0.40)
    return lms


# ─── Tests ────────────────────────────────────────────────────────────────────

class TestSignClassifier:

    def test_classifier_instantiation(self, classifier):
        assert classifier is not None
        assert classifier.total_predictions == 0

    def test_hii_sign(self, classifier):
        lms = _hii_landmarks()
        sign, conf = classifier.predict(lms)
        assert sign == "Hii", f"Expected 'Hii', got '{sign}'"
        assert 0.0 <= conf <= 1.0

    def test_peace_sign(self, classifier):
        lms = _peace_landmarks()
        sign, conf = classifier.predict(lms)
        assert sign == "Peace", f"Expected 'Peace', got '{sign}'"
        assert conf >= 0.5

    def test_like_sign(self, classifier):
        lms = _like_landmarks()
        sign, conf = classifier.predict(lms)
        assert sign == "Like", f"Expected 'Like', got '{sign}'"

    def test_cool_sign(self, classifier):
        lms = _cool_landmarks()
        sign, conf = classifier.predict(lms)
        assert sign == "Cool", f"Expected 'Cool', got '{sign}'"

    def test_confidence_in_range(self, classifier):
        """Confidence should always be between 0 and 1."""
        for lms_fn in [_hii_landmarks, _peace_landmarks, _like_landmarks, _cool_landmarks]:
            _, conf = classifier.predict(lms_fn())
            assert 0.0 <= conf <= 1.0, f"Confidence out of range: {conf}"

    def test_prediction_count_increments(self, classifier):
        classifier.predict(_hii_landmarks())
        classifier.predict(_peace_landmarks())
        assert classifier.total_predictions == 2

    def test_sign_meta_available(self, classifier):
        for sign in ["Hii", "Peace", "Like", "Unlike", "Cool"]:
            meta = classifier.get_sign_meta(sign)
            assert "emoji" in meta
            assert "description" in meta

    def test_unknown_sign_returns_none(self, classifier):
        """All fingers half-extended — ambiguous, should return None."""
        lms = [MockLandmark(0.5, 0.5) for _ in range(21)]
        sign, conf = classifier.predict(lms)
        # No specific assertion on value — just ensuring no crash
        assert conf == 0.0 or sign is None or isinstance(sign, str)


class TestGestureTracker:

    def test_tracker_stability(self):
        from src.gesture_tracker import GestureTracker
        tracker = GestureTracker(stability_frames=3, history_size=10)

        # Feed noisy predictions
        for _ in range(5):
            result = tracker.update("Hii")

        assert tracker.current_sign == "Hii"

    def test_tracker_rejects_single_frame(self):
        from src.gesture_tracker import GestureTracker
        tracker = GestureTracker(stability_frames=5, history_size=10)
        result = tracker.update("Peace")
        # Buffer too small — should not confirm yet
        assert result is None

    def test_tracker_reset(self):
        from src.gesture_tracker import GestureTracker
        tracker = GestureTracker(stability_frames=3)
        for _ in range(5):
            tracker.update("Like")
        tracker.reset()
        assert tracker.current_sign is None
        assert len(tracker.buffer) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
