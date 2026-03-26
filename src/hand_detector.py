"""
src/hand_detector.py
====================
Thin wrapper around MediaPipe Hands.

Returns structured HandResult objects so the rest of the app
never has to deal with raw MediaPipe types.
"""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from config.settings import Settings
from utils.logger import setup_logger

logger = setup_logger(__name__)

# MediaPipe landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20
INDEX_MCP = 5
MIDDLE_MCP = 9
RING_MCP = 13
PINKY_MCP = 17


@dataclass
class Landmark:
    x: float   # normalised [0,1]
    y: float
    z: float
    px: int    # pixel coords
    py: int


@dataclass
class HandResult:
    """All data for one detected hand."""
    landmarks: List[Landmark]
    handedness: str          # "Left" | "Right"
    score: float             # detection confidence
    bounding_box: Tuple[int, int, int, int]  # x, y, w, h  (pixels)
    raw_landmarks: object    # mediapipe NormalizedLandmarkList (for drawing)

    @property
    def landmark_array(self) -> np.ndarray:
        """Return (21, 3) float32 array of normalised x,y,z."""
        return np.array([[lm.x, lm.y, lm.z] for lm in self.landmarks],
                        dtype=np.float32)

    @property
    def landmark_flat(self) -> np.ndarray:
        """Return (63,) flat feature vector — used by the classifier."""
        return self.landmark_array.flatten()


class HandDetector:
    """
    Detects hands in a BGR frame using MediaPipe Hands.

    Example
    -------
    detector = HandDetector(settings)
    results  = detector.detect(frame)          # List[HandResult]
    frame    = detector.draw(frame, results)   # annotated frame
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles

        self.hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=settings.max_hands,
            model_complexity=settings.model_complexity,
            min_detection_confidence=settings.confidence,
            min_tracking_confidence=settings.confidence,
        )
        logger.info("HandDetector initialised (MediaPipe Hands)")

    # ── Public API ───────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> List[HandResult]:
        """
        Run hand detection on a BGR frame.
        Returns a (possibly empty) list of HandResult objects.
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        mp_results = self.hands.process(rgb)

        if not mp_results.multi_hand_landmarks:
            return []

        results: List[HandResult] = []

        for mp_lms, mp_hand_info in zip(
            mp_results.multi_hand_landmarks,
            mp_results.multi_handedness,
        ):
            landmarks = [
                Landmark(
                    x=lm.x, y=lm.y, z=lm.z,
                    px=int(lm.x * w), py=int(lm.y * h)
                )
                for lm in mp_lms.landmark
            ]

            # Bounding box
            xs = [lm.px for lm in landmarks]
            ys = [lm.py for lm in landmarks]
            pad = 20
            x1, y1 = max(0, min(xs) - pad), max(0, min(ys) - pad)
            x2, y2 = min(w, max(xs) + pad), min(h, max(ys) + pad)

            results.append(HandResult(
                landmarks=landmarks,
                handedness=mp_hand_info.classification[0].label,
                score=mp_hand_info.classification[0].score,
                bounding_box=(x1, y1, x2 - x1, y2 - y1),
                raw_landmarks=mp_lms,
            ))

        return results

    def draw(self, frame: np.ndarray, results: List[HandResult]) -> np.ndarray:
        """Draw landmarks and connections on the frame (in-place copy)."""
        out = frame.copy()
        s = self.settings

        for hand in results:
            if s.show_landmarks:
                self._mp_draw.draw_landmarks(
                    out,
                    hand.raw_landmarks,
                    self._mp_hands.HAND_CONNECTIONS,
                    self._mp_styles.get_default_hand_landmarks_style(),
                    self._mp_styles.get_default_hand_connections_style(),
                )

            # Bounding box
            x, y, bw, bh = hand.bounding_box
            cv2.rectangle(out, (x, y), (x + bw, y + bh),
                          s.bbox_color, 2, cv2.LINE_AA)

            # Handedness label
            label = f"{hand.handedness} ({hand.score:.0%})"
            cv2.putText(out, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        s.bbox_color, 2, cv2.LINE_AA)

        return out

    def close(self):
        self.hands.close()
