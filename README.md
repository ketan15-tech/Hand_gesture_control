# ✋ Hand Gesture Media Controller

Control your music/video **hands-free** using real-time hand gesture recognition.
Built with **MediaPipe**, **OpenCV**, and a cross-platform media backend.

---

## 🎵 Gesture → Media Action Map

| Gesture        | Action              |
|----------------|---------------------|
| ✋ Open Hand   | ⏯  Play / Pause    |
| ✊ Fist        | ⏯  Play / Pause    |
| 👍 Thumbs Up   | 🔊 Volume  +10%     |
| 👎 Thumbs Down | 🔉 Volume  -10%     |
| ✌️  Peace       | ⏭  Next Track       |
| ☝️  Point Up    | ⏮  Prev Track       |
| 👌 OK          | 🔇 Mute Toggle      |
| 🤘 Rock        | ⏹  Stop             |

---

## 📁 Project Structure

```
hand_gesture_ai/
│
├── main.py                       ← Entry point
├── requirements.txt
├── README.md
│
├── config/
│   └── settings.py               ← All config (cooldown, resolution, etc.)
│
├── src/
│   ├── hand_detector.py          ← MediaPipe Hands → HandResult objects
│   ├── gesture_classifier.py     ← Rule-based + ML classifier
│   ├── media_controller.py       ← Maps gestures → OS media actions ★ NEW
│   ├── gesture_app.py            ← Main pipeline orchestrator
│   ├── renderer.py               ← OpenCV drawing (labels, flash, cheatsheet)
│   └── trainer.py                ← Collect samples & train custom gestures
│
├── models/                       ← Auto-generated after training
├── utils/
│   └── logger.py
├── tests/
│   └── test_classifier.py
└── assets/
    ├── training_data/
    ├── output/
    └── logs/
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

**Windows** (for volume control):
```bash
pip install pycaw comtypes keyboard
```

**Linux** (for media keys + volume):
```bash
sudo apt install xdotool pulseaudio-utils
```

**macOS**: nothing extra — uses built-in `osascript`.

### 2. Run

```bash
python main.py
```

---

## 🎮 Keyboard Shortcuts (while running)

| Key     | Action                        |
|---------|-------------------------------|
| `Q` / `ESC` | Quit                      |
| `M`     | Toggle media control ON / OFF |
| `S`     | Save screenshot               |
| `D`     | Toggle debug overlay          |

---

## ⚙️ Configuration (config/settings.py)

| Setting            | Default | Description                        |
|--------------------|---------|------------------------------------|
| `action_cooldown`  | 1.2s    | Min seconds between repeated actions |
| `confidence`       | 0.75    | MediaPipe detection threshold      |
| `max_hands`        | 2       | Max simultaneous hands detected    |
| `smoothing_window` | 5       | Frames to smooth prediction over   |
| `show_media_map`   | True    | Show gesture cheat-sheet overlay   |

---

## 🏗️ Architecture

```
Webcam
  │
  ▼
HandDetector          (MediaPipe → 21 landmarks/hand)
  │
  ▼
GestureClassifier
  ├─ Stage 1: Rule-based heuristics  (fast, zero-shot)
  └─ Stage 2: ML RandomForest        (if model trained)
  │
  ▼
MediaController       (cooldown-guarded OS media actions)
  ├─ Windows  → pycaw + keyboard
  ├─ macOS    → osascript (AppleScript)
  └─ Linux    → pactl + xdotool
  │
  ▼
Renderer              (gesture labels, action flash, cheat-sheet, HUD)
  │
  ▼
Display Window
```

---

## 🧠 Train Custom Gestures

```bash
# Collect samples (press SPACE to record)
python -m src.trainer --gesture my_gesture --samples 200

# Train the RandomForest model
python -m src.trainer --train
```

The trained model is auto-loaded on next run and used as a fallback for unrecognised gestures.

---

## 🧪 Run Tests

```bash
pytest tests/ -v
```
