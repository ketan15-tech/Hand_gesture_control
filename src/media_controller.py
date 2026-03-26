"""
src/media_controller.py
=======================
Maps recognised gestures to real media control actions.

Platform support:
  - Windows  : pycaw (volume) + keyboard (media keys)
  - macOS    : osascript (AppleScript)
  - Linux    : pactl (PulseAudio volume) + xdotool (media keys)

Install extras:
  Windows → pip install pycaw comtypes keyboard
  Linux   → sudo apt install xdotool pulseaudio-utils
  macOS   → no extras needed (uses built-in osascript)
"""

from __future__ import annotations

import platform
import subprocess
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

from utils.logger import setup_logger

logger = setup_logger(__name__)

OS = platform.system()   # "Windows" | "Darwin" | "Linux"


# ── Gesture → Action mapping ─────────────────────────────────────────────────

GESTURE_ACTION_MAP: Dict[str, str] = {
    "open_hand":    "play_pause",      # ✋ Open hand  → Play / Pause
    "fist":         "play_pause",      # ✊ Fist       → Play / Pause (toggle)
    "thumbs_up":    "volume_up",       # 👍 Thumbs up  → Volume +10%
    "thumbs_down":  "volume_down",     # 👎 Thumbs dn  → Volume -10%
    "peace":        "next_track",      # ✌️  Peace      → Next track
    "point_up":     "prev_track",      # ☝️  Point up   → Previous track
    "ok":           "mute_toggle",     # 👌 OK         → Mute / Unmute
    "rock":         "stop",            # 🤘 Rock        → Stop
}

# Human-readable descriptions for HUD display
ACTION_LABELS: Dict[str, str] = {
    "play_pause":   "⏯  Play / Pause",
    "volume_up":    "🔊 Volume  +10%",
    "volume_down":  "🔉 Volume  -10%",
    "next_track":   "⏭  Next Track",
    "prev_track":   "⏮  Prev Track",
    "mute_toggle":  "🔇 Mute Toggle",
    "stop":         "⏹  Stop",
}


# ── Cooldown guard ────────────────────────────────────────────────────────────

@dataclass
class ActionCooldown:
    """Prevents the same action from firing faster than `interval` seconds."""
    interval: float = 1.2
    _last: Dict[str, float] = field(default_factory=dict)

    def ready(self, action: str) -> bool:
        now = time.time()
        last = self._last.get(action, 0.0)
        if now - last >= self.interval:
            self._last[action] = now
            return True
        return False


# ── Platform backends ─────────────────────────────────────────────────────────

class _WindowsBackend:
    def __init__(self):
        self._volume_interface = None
        self._keyboard = None
        self._muted = False
        self._current_volume = 0.5
        self._init_volume()
        self._init_keyboard()

    def _init_volume(self):
        try:
            from ctypes import cast, POINTER
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            self._volume_interface = cast(interface, POINTER(IAudioEndpointVolume))
            logger.info("Windows: pycaw volume control initialised")
        except ImportError:
            logger.warning("pycaw not found — install with: pip install pycaw comtypes")

    def _init_keyboard(self):
        try:
            import keyboard as kb
            self._keyboard = kb
            logger.info("Windows: keyboard module initialised")
        except ImportError:
            logger.warning("keyboard not found — install with: pip install keyboard")

    def play_pause(self):
        self._send_key("play/pause media")

    def next_track(self):
        self._send_key("next track")

    def prev_track(self):
        self._send_key("previous track")

    def stop(self):
        self._send_key("stop media")

    def volume_up(self):
        if self._volume_interface:
            vol = min(1.0, self._volume_interface.GetMasterVolumeLevelScalar() + 0.10)
            self._volume_interface.SetMasterVolumeLevelScalar(vol, None)
        else:
            self._send_key("volume up")

    def volume_down(self):
        if self._volume_interface:
            vol = max(0.0, self._volume_interface.GetMasterVolumeLevelScalar() - 0.10)
            self._volume_interface.SetMasterVolumeLevelScalar(vol, None)
        else:
            self._send_key("volume down")

    def mute_toggle(self):
        if self._volume_interface:
            self._muted = not self._muted
            self._volume_interface.SetMute(self._muted, None)
        else:
            self._send_key("volume mute")

    def _send_key(self, key: str):
        if self._keyboard:
            self._keyboard.send(key)
        else:
            logger.warning(f"keyboard module missing — cannot send: {key}")


class _MacBackend:
    """Uses AppleScript via osascript — zero extra dependencies."""

    def play_pause(self):
        self._applescript('tell application "System Events" to key code 49')

    def next_track(self):
        self._applescript('tell application "System Events" to key code 124 using {command down}')

    def prev_track(self):
        self._applescript('tell application "System Events" to key code 123 using {command down}')

    def stop(self):
        self._applescript('tell application "Music" to stop')

    def volume_up(self):
        self._applescript('set volume output volume (output volume of (get volume settings) + 10)')

    def volume_down(self):
        self._applescript('set volume output volume (output volume of (get volume settings) - 10)')

    def mute_toggle(self):
        self._applescript(
            'set v to output muted of (get volume settings)\n'
            'set volume output muted (not v)'
        )

    def _applescript(self, script: str):
        try:
            subprocess.run(["osascript", "-e", script],
                           check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            logger.warning(f"osascript error: {e.stderr.decode().strip()}")


class _LinuxBackend:
    """Uses pactl (PulseAudio/PipeWire) for volume, xdotool for media keys."""

    def play_pause(self):
        self._xdotool("XF86AudioPlay")

    def next_track(self):
        self._xdotool("XF86AudioNext")

    def prev_track(self):
        self._xdotool("XF86AudioPrev")

    def stop(self):
        self._xdotool("XF86AudioStop")

    def volume_up(self):
        self._pactl("set-sink-volume @DEFAULT_SINK@ +10%")

    def volume_down(self):
        self._pactl("set-sink-volume @DEFAULT_SINK@ -10%")

    def mute_toggle(self):
        self._pactl("set-sink-mute @DEFAULT_SINK@ toggle")

    def _xdotool(self, key: str):
        try:
            subprocess.run(["xdotool", "key", key],
                           check=True, capture_output=True)
        except FileNotFoundError:
            logger.warning("xdotool not found — install: sudo apt install xdotool")
        except subprocess.CalledProcessError as e:
            logger.warning(f"xdotool error: {e.stderr.decode().strip()}")

    def _pactl(self, cmd: str):
        try:
            subprocess.run(["pactl"] + cmd.split(),
                           check=True, capture_output=True)
        except FileNotFoundError:
            logger.warning("pactl not found — install: sudo apt install pulseaudio-utils")
        except subprocess.CalledProcessError as e:
            logger.warning(f"pactl error: {e.stderr.decode().strip()}")


# ── Public controller ─────────────────────────────────────────────────────────

class MediaController:
    """
    Accepts a gesture name and fires the corresponding media action.

    Usage
    -----
    ctrl = MediaController()
    fired = ctrl.handle("thumbs_up")   # Returns action name or None
    """

    def __init__(self, cooldown_seconds: float = 1.2):
        self._cooldown = ActionCooldown(interval=cooldown_seconds)
        self._backend = self._build_backend()
        self._last_action: Optional[str] = None
        self._last_action_time: float = 0.0
        logger.info(f"MediaController ready (OS: {OS})")

    def handle(self, gesture_name: str) -> Optional[str]:
        """
        Map gesture → action → execute (if cooldown allows).
        Returns the action name if fired, else None.
        """
        action = GESTURE_ACTION_MAP.get(gesture_name)
        if not action:
            return None
        if not self._cooldown.ready(action):
            return None

        handler: Optional[Callable] = getattr(self._backend, action, None)
        if handler:
            try:
                handler()
                self._last_action = action
                self._last_action_time = time.time()
                logger.info(f"🎵 Action fired: {action} (from gesture: {gesture_name})")
                return action
            except Exception as e:
                logger.error(f"Media action '{action}' failed: {e}")
        return None

    @property
    def last_action_label(self) -> Optional[str]:
        """Returns a display string for the last action (fades after 2s)."""
        if self._last_action and time.time() - self._last_action_time < 2.0:
            return ACTION_LABELS.get(self._last_action, self._last_action)
        return None

    @staticmethod
    def get_gesture_map() -> Dict[str, str]:
        return {g: ACTION_LABELS[a] for g, a in GESTURE_ACTION_MAP.items()}

    def _build_backend(self):
        if OS == "Windows":
            return _WindowsBackend()
        elif OS == "Darwin":
            return _MacBackend()
        else:
            return _LinuxBackend()
