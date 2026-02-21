"""
Sign Language Recognition System
Final Year Project — Computer Science & Engineering

Entry point for the application.
Run this file to start the system.

Usage:
    python main.py                  # Launch full GUI dashboard
    python main.py --mode camera    # Direct camera mode
    python main.py --mode demo      # Demo mode (no webcam needed)
    python main.py --mode train     # Collect training data
"""

import argparse
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.app import SignLanguageApp
from utils.logger import setup_logger
from config.settings import AppConfig


def parse_args():
    parser = argparse.ArgumentParser(
        description="hand Sign Language Recognition System — Final Year Project",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--mode",
        choices=["gui", "camera", "demo", "train"],
        default="gui",
        help=(
            "gui    : Launch full dashboard (default)\n"
            "camera : Direct camera recognition\n"
            "demo   : Demo mode without webcam\n"
            "train  : Data collection mode"
        )
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument("--confidence", type=float, default=0.75, help="Detection confidence threshold")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def print_banner():
    banner = """
╔══════════════════════════════════════════════════════════╗
║       Sign Language Recognition System  v1.0             ║
║       Final Year Project — BSC IT Computer Science       ║
╠══════════════════════════════════════════════════════════╣
║  Signs Supported : Hii · Peace · Like · Unlike · Cool    ║
║  Technology      : MediaPipe · OpenCV · Python 3.10      ║
║  Author          : Aryan Sambhir                ║
╚══════════════════════════════════════════════════════════╝
    """
    print(banner)


def main():
    print_banner()
    args = parse_args()

    # Setup logging
    logger = setup_logger("main", level=args.log_level)
    logger.info(f"Starting application in [{args.mode}] mode")

    # Load config
    config = AppConfig()
    config.camera_index = args.camera
    config.confidence_threshold = args.confidence

    # Launch app
    app = SignLanguageApp(config=config, mode=args.mode)
    app.run()


if __name__ == "__main__":
    main()
