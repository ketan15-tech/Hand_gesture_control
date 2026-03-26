"""
src/renderer.py
===============
All OpenCV drawing / overlay logic lives here.
Includes gesture labels, media action flash, cheat-sheet panel,
FPS counter, and bottom HUD bar.
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import List, Optional

from config.settings import Settings
from src.hand_detector import HandResult
from src.gesture_classifier import GestureResult


class Renderer:
    """Draws all overlays onto frames."""

    EMOJI_MAP = {
        "thumbs_up":   "THUMBS UP",
        "thumbs_down": "THUMBS DOWN",
        "open_hand":   "OPEN HAND",
        "fist":        "FIST",
        "peace":       "PEACE",
        "ok":          "OK",
        "point_up":    "POINT UP",
        "rock":        "ROCK",
        "call_me":     "CALL ME",
        "three":       "THREE",
        "four":        "FOUR",
        "unknown":     "...",
    }

    GESTURE_COLORS = {
        "thumbs_up":   (0, 220, 80),
        "thumbs_down": (0, 60, 220),
        "open_hand":   (0, 200, 255),
        "fist":        (220, 60, 60),
        "peace":       (180, 0, 255),
        "ok":          (0, 255, 180),
        "point_up":    (255, 200, 0),
        "rock":        (255, 80, 0),
        "call_me":     (0, 160, 255),
        "three":       (120, 255, 0),
        "four":        (255, 120, 200),
        "unknown":     (120, 120, 120),
    }

    CHEAT_SHEET = [
        ("OPEN HAND / FIST", "Play / Pause"),
        ("THUMBS UP",        "Volume  +10%"),
        ("THUMBS DOWN",      "Volume  -10%"),
        ("PEACE",            "Next Track"),
        ("POINT UP",         "Prev Track"),
        ("OK",               "Mute Toggle"),
        ("ROCK",             "Stop"),
    ]

    def __init__(self, settings: Settings):
        self.settings = settings

    # ── Public API ────────────────────────────────────────────────────────────

    def draw_gestures(
        self,
        frame: np.ndarray,
        hands: List[HandResult],
        gestures: List[GestureResult],
    ) -> np.ndarray:
        for hand, gesture in zip(hands, gestures):
            x, y, w, h = hand.bounding_box
            color = self.GESTURE_COLORS.get(gesture.name, (200, 200, 200))
            label = self.EMOJI_MAP.get(gesture.name, gesture.name.upper())
            conf_pct = int(gesture.confidence * 100)

            text = f"{label}  {conf_pct}%"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
            tx, ty = x, max(y - 18, th + 8)
            cv2.rectangle(frame, (tx - 6, ty - th - 8), (tx + tw + 6, ty + 4), color, -1)
            cv2.putText(frame, text, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)

            bar_y = y + h + 8
            filled = int(w * gesture.confidence)
            cv2.rectangle(frame, (x, bar_y), (x + w, bar_y + 6), (50, 50, 50), -1)
            cv2.rectangle(frame, (x, bar_y), (x + filled, bar_y + 6), color, -1)

        return frame

    def draw_media_action(self, frame: np.ndarray, label: Optional[str]) -> np.ndarray:
        """Flash a large centred banner when a media action fires."""
        if not label:
            return frame
        fh, fw = frame.shape[:2]

        # Strip emoji prefix (cv2 cannot render Unicode emoji)
        parts = label.split(" ", 1)
        clean = parts[-1].strip()

        (tw, th), _ = cv2.getTextSize(clean, cv2.FONT_HERSHEY_DUPLEX, 1.4, 2)
        cx = (fw - tw) // 2
        cy = fh // 2

        pad_x, pad_y = 24, 16
        overlay = frame.copy()
        cv2.rectangle(overlay,
                      (cx - pad_x, cy - th - pad_y),
                      (cx + tw + pad_x, cy + pad_y),
                      (10, 10, 10), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        cv2.putText(frame, clean, (cx, cy),
                    cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 255, 160), 2, cv2.LINE_AA)
        return frame

    def draw_media_map(self, frame: np.ndarray) -> np.ndarray:
        """Cheat-sheet panel in the top-right corner."""
        if not self.settings.show_media_map:
            return frame

        fh, fw = frame.shape[:2]
        panel_w = 315
        row_h   = 22
        padding = 10
        n_rows  = len(self.CHEAT_SHEET) + 1
        panel_h = n_rows * row_h + padding * 2

        x0 = fw - panel_w - 10
        y0 = 10

        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (15, 15, 15), -1)
        frame = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0)
        cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), (80, 80, 80), 1)

        cv2.putText(frame, "GESTURE  ->  ACTION",
                    (x0 + padding, y0 + padding + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

        for i, (g_label, a_label) in enumerate(self.CHEAT_SHEET):
            ry = y0 + padding + (i + 1) * row_h + 14
            cv2.putText(frame, g_label,
                        (x0 + padding, ry),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 200, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, f"-> {a_label}",
                        (x0 + padding + 140, ry),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 255, 150), 1, cv2.LINE_AA)

        return frame

    def draw_fps(self, frame: np.ndarray, fps: float) -> np.ndarray:
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 100), 2, cv2.LINE_AA)
        return frame

    def draw_hud(self, frame: np.ndarray, media_enabled: bool = True) -> np.ndarray:
        fh, fw = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, fh - 38), (fw, fh), (15, 15, 15), -1)
        frame = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0)

        media_color = (100, 255, 100) if media_enabled else (80, 80, 255)
        media_state = "ON " if media_enabled else "OFF"
        hints = "  [Q] Quit   [S] Screenshot   [D] Debug   [M] Media: "
        (tw, _), _ = cv2.getTextSize(hints, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.putText(frame, hints, (10, fh - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(frame, media_state, (10 + tw, fh - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, media_color, 1, cv2.LINE_AA)
        return frame

    def draw_debug(
        self,
        frame: np.ndarray,
        hands: List[HandResult],
        gestures: List[GestureResult],
    ) -> np.ndarray:
        if not self.settings.show_debug:
            return frame
        for i, (hand, gesture) in enumerate(zip(hands, gestures)):
            y_off = 60 + i * 110
            lines = [
                f"Hand {i+1}: {hand.handedness}  score={hand.score:.2f}",
                f"Gesture: {gesture.name}  conf={gesture.confidence:.3f}  src={gesture.source}",
                f"BBox: {hand.bounding_box}",
            ]
            for j, line in enumerate(lines):
                cv2.putText(frame, line, (10, y_off + j * 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 100), 1, cv2.LINE_AA)
        return frame
