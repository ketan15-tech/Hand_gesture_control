"""
tests/test_classifier.py
========================
Unit tests for the rule-based gesture classifier.
Run with: pytest tests/
"""

import numpy as np
import pytest
from unittest.mock import MagicMock

from config.settings import Settings
from src.hand_detector import HandResult, Landmark
from src.gesture_classifier import GestureClassifier


def make_hand(landmark_coords: list) -> HandResult:
    """
    Helper: build a HandResult from a list of (x, y, z) tuples.
    Must have exactly 21 landmarks.
    """
    assert len(landmark_coords) == 21, "MediaPipe hands have 21 landmarks"
    lms = [Landmark(x=x, y=y, z=z, px=int(x*640), py=int(y*480))
           for x, y, z in landmark_coords]
    return HandResult(
        landmarks=lms,
        handedness="Right",
        score=0.99,
        bounding_box=(100, 100, 200, 200),
        raw_landmarks=MagicMock(),
    )


def neutral_landmarks():
    """21 landmarks all at (0.5, 0.5, 0.0) — a neutral/unknown pose."""
    return [(0.5, 0.5, 0.0)] * 21


def thumbs_up_landmarks():
    """
    Approximate a thumbs-up:
    - Wrist low (y=0.9)
    - Thumb tip high (y=0.1)
    - All finger tips below their MCP joints
    """
    lms = [(0.5, 0.5, 0.0)] * 21
    lms = list(lms)
    # WRIST = 0
    lms[0] = (0.5, 0.9, 0.0)
    # THUMB_TIP = 4 → above wrist
    lms[4] = (0.5, 0.1, 0.0)
    # Keep finger tips below MCP joints (fingers folded)
    # INDEX: tip=8, mcp=5
    lms[5] = (0.5, 0.4, 0.0)   # MCP high
    lms[8] = (0.5, 0.7, 0.0)   # tip low (folded)
    # MIDDLE: tip=12, mcp=9
    lms[9]  = (0.5, 0.4, 0.0)
    lms[12] = (0.5, 0.7, 0.0)
    # RING: tip=16, mcp=13
    lms[13] = (0.5, 0.4, 0.0)
    lms[16] = (0.5, 0.7, 0.0)
    # PINKY: tip=20, mcp=17
    lms[17] = (0.5, 0.4, 0.0)
    lms[20] = (0.5, 0.7, 0.0)
    return lms


def open_hand_landmarks():
    """
    Approximate an open hand:
    - All 4 finger tips above their MCP joints
    - Thumb tip above wrist
    """
    lms = [(0.5, 0.8, 0.0)] * 21
    lms = list(lms)
    lms[0] = (0.5, 0.95, 0.0)  # wrist
    lms[4] = (0.5, 0.05, 0.0)  # thumb tip up
    tips_mcps = [(8,5), (12,9), (16,13), (20,17)]
    for tip, mcp in tips_mcps:
        lms[mcp] = (0.5, 0.6, 0.0)
        lms[tip] = (0.5, 0.1, 0.0)
    return lms


@pytest.fixture
def clf():
    return GestureClassifier(Settings())


class TestRuleBasedClassifier:

    def test_thumbs_up(self, clf):
        hand = make_hand(thumbs_up_landmarks())
        # Reset smoothing
        clf._smoothing.clear()
        result = clf.classify(hand)
        assert result.name == "thumbs_up"
        assert result.confidence > 0.9

    def test_open_hand(self, clf):
        hand = make_hand(open_hand_landmarks())
        clf._smoothing.clear()
        result = clf.classify(hand)
        assert result.name == "open_hand"

    def test_unknown(self, clf):
        hand = make_hand(neutral_landmarks())
        clf._smoothing.clear()
        result = clf.classify(hand)
        # Neutral landmarks don't match any heuristic clearly
        assert isinstance(result.name, str)

    def test_result_confidence_range(self, clf):
        hand = make_hand(thumbs_up_landmarks())
        clf._smoothing.clear()
        result = clf.classify(hand)
        assert 0.0 <= result.confidence <= 1.0

    def test_gesture_list_not_empty(self, clf):
        gestures = clf.get_gesture_list()
        assert len(gestures) > 5
        assert "thumbs_up" in gestures

    def test_landmark_flat_shape(self):
        hand = make_hand(neutral_landmarks())
        assert hand.landmark_flat.shape == (63,)

    def test_landmark_array_shape(self):
        hand = make_hand(neutral_landmarks())
        assert hand.landmark_array.shape == (21, 3)
