"""
src/trainer.py
==============
Collect custom gesture samples and train a scikit-learn classifier.

Usage (from project root):
    python -m src.trainer --gesture thumbs_up --samples 200
    python -m src.trainer --train   # train model from collected data
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from config.settings import Settings, ROOT_DIR
from src.hand_detector import HandDetector
from utils.logger import setup_logger

logger = setup_logger(__name__)

DATA_DIR = ROOT_DIR / "assets" / "training_data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_CSV = DATA_DIR / "samples.csv"


def collect_samples(gesture_name: str, n_samples: int = 200):
    """Interactively collect landmark samples for a named gesture."""
    settings = Settings()
    detector = HandDetector(settings)
    cap = cv2.VideoCapture(0)

    collected = 0
    recording = False

    logger.info(f"Collecting {n_samples} samples for gesture: '{gesture_name}'")
    logger.info("Press SPACE to start/stop recording, Q to quit.")

    while collected < n_samples:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        hands = detector.detect(frame)

        status_color = (0, 200, 0) if recording else (0, 0, 220)
        status_text = f"{'● REC' if recording else '○ READY'}  [{collected}/{n_samples}]  Gesture: {gesture_name}"
        cv2.putText(frame, status_text, (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, status_color, 2)

        if recording and hands:
            hand = hands[0]
            row = [gesture_name] + hand.landmark_flat.tolist()
            with open(DATA_CSV, "a", newline="") as f:
                csv.writer(f).writerow(row)
            collected += 1

        frame = detector.draw(frame, hands)
        cv2.imshow("Gesture Trainer — Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            recording = not recording
        elif key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    logger.info(f"✅ Collected {collected} samples for '{gesture_name}'")


def train_model():
    """Train RandomForest on collected CSV data and save model + labels."""
    if not DATA_CSV.exists():
        logger.error(f"No training data found at {DATA_CSV}. Collect samples first.")
        return

    rows = []
    with open(DATA_CSV) as f:
        for row in csv.reader(f):
            if row:
                rows.append(row)

    if len(rows) < 10:
        logger.error("Not enough samples to train (need at least 10).")
        return

    labels_raw = [r[0] for r in rows]
    features = np.array([list(map(float, r[1:])) for r in rows], dtype=np.float32)

    le = LabelEncoder()
    labels = le.fit_transform(labels_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    logger.info(f"Training on {len(X_train)} samples, testing on {len(X_test)}...")
    clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=le.classes_)
    logger.info(f"\n{report}")

    # Save model
    settings = Settings()
    settings.gesture_model_path.parent.mkdir(parents=True, exist_ok=True)

    with open(settings.gesture_model_path, "wb") as f:
        pickle.dump(clf, f)

    label_map = {i: name for i, name in enumerate(le.classes_)}
    with open(settings.gesture_labels_path, "w") as f:
        json.dump(label_map, f, indent=2)

    logger.info(f"✅ Model saved to: {settings.gesture_model_path}")
    logger.info(f"✅ Labels saved to: {settings.gesture_labels_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gesture Trainer")
    parser.add_argument("--gesture", type=str, help="Gesture name to collect")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--train", action="store_true", help="Train model from CSV")
    args = parser.parse_args()

    if args.gesture:
        collect_samples(args.gesture, args.samples)
    if args.train:
        train_model()
