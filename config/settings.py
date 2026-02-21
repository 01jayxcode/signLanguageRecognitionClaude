"""
config/settings.py
Centralized application configuration.

All tunable parameters live here — no magic numbers scattered
across the codebase.
"""

import json
import os
from dataclasses import dataclass, field, asdict
from utils.logger import setup_logger

CONFIG_FILE = "config/user_config.json"


@dataclass
class AppConfig:
    """
    Master configuration object.
    Loaded from JSON if it exists, otherwise uses defaults.
    """

    # Camera
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720

    # Detection
    max_hands: int = 1
    confidence_threshold: float = 0.75
    tracking_confidence: float = 0.60

    # Gesture Tracker
    stability_frames: int = 8
    history_size: int = 15

    # UI
    show_fps: bool = True
    show_landmarks: bool = True
    show_confidence: bool = True
    show_hint_strip: bool = True

    # Logging
    log_level: str = "INFO"
    save_stats_on_exit: bool = True

    def __post_init__(self):
        self.logger = setup_logger("AppConfig")
        self._load_from_file()

    def _load_from_file(self):
        """Override defaults with user-saved config if it exists."""
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r") as f:
                    data = json.load(f)
                for key, val in data.items():
                    if hasattr(self, key):
                        setattr(self, key, val)
                self.logger.debug(f"Config loaded from {CONFIG_FILE}")
            except Exception as e:
                self.logger.warning(f"Could not load config file: {e}")

    def save(self):
        """Persist current config to JSON."""
        os.makedirs("config", exist_ok=True)
        d = asdict(self)
        d.pop("logger", None)
        with open(CONFIG_FILE, "w") as f:
            json.dump(d, f, indent=4)
        self.logger.info(f"Config saved to {CONFIG_FILE}")

    def summary(self) -> str:
        return (
            f"Camera: {self.camera_index}  |  "
            f"Confidence: {self.confidence_threshold:.0%}  |  "
            f"Resolution: {self.frame_width}×{self.frame_height}  |  "
            f"Stability: {self.stability_frames} frames"
        )
