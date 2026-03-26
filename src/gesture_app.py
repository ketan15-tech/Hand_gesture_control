"""
src/gesture_app.py
==================
Main application class — wires together detector, classifier,
media controller, and renderer.

Pipeline:
  Webcam → HandDetector → GestureClassifier → MediaController → Renderer
"""

from __future__ import annotations

import time
import cv2
import numpy as np
from typing import Optional

from config.settings import Settings
from src.hand_detector import HandDetector
from src.gesture_classifier import GestureClassifier
from src.media_controller import MediaController
from src.renderer import Renderer
from utils.logger import setup_logger

logger = setup_logger(__name__)


class GestureApp:
    """
    Orchestrates the full pipeline:
      Webcam → HandDetector → GestureClassifier → MediaController → Renderer
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.detector = HandDetector(settings)
        self.classifier = GestureClassifier(settings)
        self.media = MediaController(cooldown_seconds=settings.action_cooldown)
        self.renderer = Renderer(settings)

        self._cap: Optional[cv2.VideoCapture] = None
        self._writer: Optional[cv2.VideoWriter] = None
        self._running = False

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def run(self):
        self._open_capture()
        self._running = True

        fps_timer = time.time()
        frame_count = 0
        fps_display = 0.0

        logger.info("▶️  Running... Press 'q' or ESC to quit.")
        logger.info("   Press 's' to save a screenshot.")
        logger.info("   Press 'm' to toggle media control on/off.")

        media_enabled = True

        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                logger.info("📹 End of video stream.")
                break

            frame = cv2.flip(frame, 1)   # mirror for natural feel

            # ── Detection ───────────────────────────────────────────────────
            hands = self.detector.detect(frame)

            # ── Classification ───────────────────────────────────────────────
            gestures = [self.classifier.classify(h) for h in hands]

            # ── Media Control ────────────────────────────────────────────────
            if media_enabled and gestures:
                # Use the most confident hand
                best = max(gestures, key=lambda g: g.confidence)
                self.media.handle(best.name)

            # ── Rendering ────────────────────────────────────────────────────
            frame = self.detector.draw(frame, hands)
            frame = self.renderer.draw_gestures(frame, hands, gestures)
            frame = self.renderer.draw_media_action(frame, self.media.last_action_label)
            frame = self.renderer.draw_media_map(frame)

            # FPS
            frame_count += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                fps_display = frame_count / elapsed
                frame_count = 0
                fps_timer = time.time()

            if self.settings.show_fps:
                frame = self.renderer.draw_fps(frame, fps_display)

            frame = self.renderer.draw_hud(frame, media_enabled)

            if self.settings.show_debug:
                frame = self.renderer.draw_debug(frame, hands, gestures)

            # ── Save ─────────────────────────────────────────────────────────
            if self._writer:
                self._writer.write(frame)

            # ── Display ──────────────────────────────────────────────────────
            if self.settings.show_display:
                cv2.imshow("✋ Hand Gesture Media Controller", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    self._running = False
                elif key == ord("s"):
                    self._save_screenshot(frame)
                elif key == ord("d"):
                    self.settings.show_debug = not self.settings.show_debug
                elif key == ord("m"):
                    media_enabled = not media_enabled
                    state = "ON" if media_enabled else "OFF"
                    logger.info(f"🎵 Media control: {state}")

    def cleanup(self):
        if self._cap:
            self._cap.release()
        if self._writer:
            self._writer.release()
        cv2.destroyAllWindows()
        self.detector.close()

    # ── Private ───────────────────────────────────────────────────────────────

    def _open_capture(self):
        self._cap = cv2.VideoCapture(self.settings.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.settings.source}")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.frame_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.frame_height)
        self._cap.set(cv2.CAP_PROP_FPS, self.settings.fps_target)

        if self.settings.save_video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(
                self.settings.save_video, fourcc,
                self.settings.fps_target,
                (self.settings.frame_width, self.settings.frame_height)
            )
            logger.info(f"📼 Saving video to: {self.settings.save_video}")

    def _save_screenshot(self, frame: np.ndarray):
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = self.settings.output_dir / f"screenshot_{ts}.jpg"
        cv2.imwrite(str(path), frame)
        logger.info(f"📸 Screenshot saved: {path}")
