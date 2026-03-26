"""
Hand Gesture Recognition AI
============================
Main entry point for the application.

Usage:
    python main.py                    # Run with webcam
    python main.py --source video.mp4 # Run with video file
    python main.py --mode train       # Train custom gestures
    python main.py --list-gestures    # List all supported gestures
"""

import argparse
import sys
from src.gesture_app import GestureApp
from config.settings import Settings
from utils.logger import setup_logger

logger = setup_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Hand Gesture Recognition AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        "--source", type=str, default="0",
        help="Camera index (0, 1) or path to video file (default: 0)"
    )
    parser.add_argument(
        "--mode", type=str, choices=["detect", "train", "evaluate"],
        default="detect", help="Application mode (default: detect)"
    )
    parser.add_argument(
        "--confidence", type=float, default=0.75,
        help="Minimum detection confidence (0.0–1.0, default: 0.75)"
    )
    parser.add_argument(
        "--hands", type=int, default=2,
        help="Maximum number of hands to detect (default: 2)"
    )
    parser.add_argument(
        "--list-gestures", action="store_true",
        help="Print all supported gestures and exit"
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Run without GUI (headless mode)"
    )
    parser.add_argument(
        "--save-video", type=str, default=None,
        help="Save output video to this path"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Load settings
    settings = Settings(
        source=args.source,
        mode=args.mode,
        confidence=args.confidence,
        max_hands=args.hands,
        show_display=not args.no_display,
        save_video=args.save_video,
    )

    if args.list_gestures:
        from src.gesture_classifier import GestureClassifier
        clf = GestureClassifier(settings)
        print("\n📋 Supported Gestures:")
        print("-" * 30)
        for name, desc in clf.get_gesture_list().items():
            print(f"  ✋ {name:<20} → {desc}")
        print()
        sys.exit(0)

    logger.info("🚀 Starting Hand Gesture Recognition AI")
    logger.info(f"   Mode      : {settings.mode}")
    logger.info(f"   Source    : {settings.source}")
    logger.info(f"   Confidence: {settings.confidence}")
    logger.info(f"   Max hands : {settings.max_hands}")

    app = GestureApp(settings)

    try:
        app.run()
    except KeyboardInterrupt:
        logger.info("👋 Interrupted by user. Shutting down...")
    except Exception as e:
        logger.error(f"❌ Fatal error: {e}", exc_info=True)
        sys.exit(1)
    finally:
        app.cleanup()
        logger.info("✅ Cleanup complete.")


if __name__ == "__main__":
    main()
