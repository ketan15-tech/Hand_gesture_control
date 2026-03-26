"""
config/settings.py
==================
Central configuration for the Hand Gesture Recognition app.
All tuneable parameters live here — no magic numbers in the code.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ── Project root ────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    # ── Camera / video ──────────────────────────────────────────────────────
    source: str = "0"                  # "0" = webcam, or path to video file
    frame_width: int = 1280
    frame_height: int = 720
    fps_target: int = 30

    # ── MediaPipe hand detector ──────────────────────────────────────────────
    max_hands: int = 2
    confidence: float = 0.75           # detection + tracking confidence
    model_complexity: int = 1          # 0 = lite, 1 = full

    # ── Gesture classifier ───────────────────────────────────────────────────
    gesture_model_path: Path = ROOT_DIR / "models" / "gesture_classifier.pkl"
    gesture_labels_path: Path = ROOT_DIR / "models" / "gesture_labels.json"
    smoothing_window: int = 5          # frames to smooth prediction over

    # ── Media control ────────────────────────────────────────────────────────
    action_cooldown: float = 1.2       # seconds between repeated actions

    # ── App behaviour ────────────────────────────────────────────────────────
    mode: str = "detect"               # "detect" | "train" | "evaluate"
    show_display: bool = True
    show_landmarks: bool = True
    show_fps: bool = True
    show_debug: bool = False
    show_media_map: bool = True        # show gesture→action cheatsheet

    # ── Output ───────────────────────────────────────────────────────────────
    save_video: Optional[str] = None
    output_dir: Path = ROOT_DIR / "assets" / "output"

    # ── Colours (BGR) ────────────────────────────────────────────────────────
    landmark_color: tuple = (0, 255, 0)
    connection_color: tuple = (255, 255, 255)
    bbox_color: tuple = (0, 200, 255)
    text_color: tuple = (255, 255, 255)
    overlay_bg: tuple = (30, 30, 30)

    def __post_init__(self):
        # Convert string source to int if it's a digit (webcam index)
        if isinstance(self.source, str) and self.source.isdigit():
            self.source = int(self.source)
        self.output_dir.mkdir(parents=True, exist_ok=True)
