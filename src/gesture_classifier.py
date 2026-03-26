"""
src/gesture_classifier.py
==========================
Two-stage gesture classifier:

  Stage 1 — Rule-based  : fast heuristics for common gestures
  Stage 2 — ML fallback : scikit-learn RandomForest trained on custom data

Both stages share the same GestureResult output format.
"""

from __future__ import annotations

import json
import pickle
from collections import deque
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from config.settings import Settings
from src.hand_detector import HandResult, THUMB_TIP, INDEX_TIP, MIDDLE_TIP
from src.hand_detector import RING_TIP, PINKY_TIP, WRIST
from src.hand_detector import INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP
from utils.logger import setup_logger

logger = setup_logger(__name__)


# ── Gesture catalogue ────────────────────────────────────────────────────────

GESTURE_DESCRIPTIONS: Dict[str, str] = {
    "thumbs_up":    "👍 Thumbs Up — approval / like",
    "thumbs_down":  "👎 Thumbs Down — disapproval / dislike",
    "open_hand":    "✋ Open Hand — stop / pause / wave",
    "fist":         "✊ Fist — grab / hold",
    "peace":        "✌️ Peace — two fingers / victory",
    "ok":           "👌 OK — confirm / good",
    "point_up":     "☝️ Point Up — attention / number one",
    "rock":         "🤘 Rock — rock-on sign",
    "call_me":      "🤙 Call Me — phone gesture",
    "three":        "🤟 Three — three fingers up",
    "four":         "🖖 Four — four fingers up",
    "unknown":      "❓ Unknown — unrecognised gesture",
}


# ── Data class ───────────────────────────────────────────────────────────────

class GestureResult:
    def __init__(self, name: str, confidence: float, source: str = "rules"):
        self.name = name
        self.confidence = confidence  # 0.0 – 1.0
        self.source = source          # "rules" | "model"

    def __repr__(self):
        return f"GestureResult({self.name!r}, {self.confidence:.2f}, {self.source!r})"


# ── Classifier ───────────────────────────────────────────────────────────────

class GestureClassifier:
    """
    Classifies hand gestures from a HandResult.

    Usage
    -----
    clf = GestureClassifier(settings)
    result = clf.classify(hand_result)
    print(result.name, result.confidence)
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self._labels: Dict[int, str] = {}
        self._smoothing: deque = deque(maxlen=settings.smoothing_window)

        self._load_model()

    # ── Public ───────────────────────────────────────────────────────────────

    def classify(self, hand: HandResult) -> GestureResult:
        """Classify a single hand. Returns smoothed GestureResult."""
        # Stage 1: rule-based
        result = self._rule_based(hand)

        # Stage 2: ML model (if loaded and rules are uncertain)
        if self._model is not None and result.name == "unknown":
            result = self._ml_classify(hand)

        # Temporal smoothing
        self._smoothing.append(result.name)
        smoothed_name = max(set(self._smoothing), key=self._smoothing.count)
        result.name = smoothed_name
        return result

    def get_gesture_list(self) -> Dict[str, str]:
        return GESTURE_DESCRIPTIONS

    # ── Rule-based engine ─────────────────────────────────────────────────────

    def _rule_based(self, hand: HandResult) -> GestureResult:
        lm = hand.landmarks
        fingers = self._fingers_extended(lm)
        thumb_up = self._thumb_up(lm)
        thumb_dn = self._thumb_down(lm)

        n_fingers = sum(fingers)   # index, middle, ring, pinky

        # ── Thumbs up / down ────────────────────────────────────────────────
        if thumb_up and n_fingers == 0:
            return GestureResult("thumbs_up", 0.95)
        if thumb_dn and n_fingers == 0:
            return GestureResult("thumbs_down", 0.95)

        # ── Open hand ───────────────────────────────────────────────────────
        if n_fingers == 4 and thumb_up:
            return GestureResult("open_hand", 0.95)

        # ── Fist ────────────────────────────────────────────────────────────
        if n_fingers == 0 and not thumb_up and not thumb_dn:
            return GestureResult("fist", 0.92)

        # ── Peace / Victory ─────────────────────────────────────────────────
        if fingers[0] and fingers[1] and not fingers[2] and not fingers[3]:
            return GestureResult("peace", 0.93)

        # ── Point up ────────────────────────────────────────────────────────
        if fingers[0] and not fingers[1] and not fingers[2] and not fingers[3]:
            return GestureResult("point_up", 0.92)

        # ── OK ──────────────────────────────────────────────────────────────
        if self._ok_sign(lm):
            return GestureResult("ok", 0.90)

        # ── Rock ────────────────────────────────────────────────────────────
        if fingers[0] and not fingers[1] and not fingers[2] and fingers[3]:
            return GestureResult("rock", 0.90)

        # ── Call me ─────────────────────────────────────────────────────────
        if thumb_up and not fingers[0] and not fingers[1] and not fingers[2] and fingers[3]:
            return GestureResult("call_me", 0.88)

        # ── Three ───────────────────────────────────────────────────────────
        if fingers[0] and fingers[1] and fingers[2] and not fingers[3]:
            return GestureResult("three", 0.90)

        # ── Four ────────────────────────────────────────────────────────────
        if n_fingers == 4 and not thumb_up:
            return GestureResult("four", 0.90)

        return GestureResult("unknown", 0.0)

    # ── Finger helpers ────────────────────────────────────────────────────────

    def _fingers_extended(self, lm) -> list:
        """
        Returns [index, middle, ring, pinky] bool flags.
        A finger is extended if its tip is above its MCP joint (y-axis, inverted).
        """
        tips = [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
        mcps = [INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]
        return [lm[tip].y < lm[mcp].y for tip, mcp in zip(tips, mcps)]

    def _thumb_up(self, lm) -> bool:
        return lm[THUMB_TIP].y < lm[WRIST].y - 0.05

    def _thumb_down(self, lm) -> bool:
        return lm[THUMB_TIP].y > lm[WRIST].y + 0.05

    def _ok_sign(self, lm) -> bool:
        """Thumb tip close to index tip."""
        dx = lm[THUMB_TIP].x - lm[INDEX_TIP].x
        dy = lm[THUMB_TIP].y - lm[INDEX_TIP].y
        dist = (dx**2 + dy**2) ** 0.5
        return dist < 0.07

    # ── ML model ─────────────────────────────────────────────────────────────

    def _load_model(self):
        model_path = self.settings.gesture_model_path
        labels_path = self.settings.gesture_labels_path
        if model_path.exists() and labels_path.exists():
            with open(model_path, "rb") as f:
                self._model = pickle.load(f)
            with open(labels_path) as f:
                self._labels = {int(k): v for k, v in json.load(f).items()}
            logger.info(f"✅ Loaded ML gesture model from {model_path}")
        else:
            logger.info("ℹ️  No ML model found — using rule-based classifier only")

    def _ml_classify(self, hand: HandResult) -> GestureResult:
        features = hand.landmark_flat.reshape(1, -1)
        proba = self._model.predict_proba(features)[0]
        idx = int(np.argmax(proba))
        conf = float(proba[idx])
        name = self._labels.get(idx, "unknown")
        return GestureResult(name, conf, source="model")
