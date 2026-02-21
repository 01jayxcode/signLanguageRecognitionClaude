"""
src/app.py
Main application orchestrator — coordinates all modules.
"""

import cv2
import time
import sys
from src.hand_detector import HandDetector
from src.sign_classifier import SignClassifier
from src.gesture_tracker import GestureTracker
from src.data_collector import DataCollector
from ui.overlay import OverlayRenderer
from ui.dashboard import Dashboard
from utils.logger import setup_logger
from utils.fps_counter import FPSCounter
from utils.stats_recorder import StatsRecorder


class SignLanguageApp:
    """
    Top-level application class.
    Ties together detection, classification, tracking, and UI.
    """

    def __init__(self, config, mode="gui"):
        self.config = config
        self.mode = mode
        self.logger = setup_logger("App")

        # Core modules
        self.detector = HandDetector(
            max_hands=config.max_hands,
            detection_confidence=config.confidence_threshold,
            tracking_confidence=config.tracking_confidence
        )
        self.classifier = SignClassifier()
        self.tracker = GestureTracker(
            stability_frames=config.stability_frames,
            history_size=config.history_size
        )
        self.overlay = OverlayRenderer()
        self.fps_counter = FPSCounter()
        self.stats = StatsRecorder()

        self.logger.info("All modules initialized successfully.")

    def run(self):
        """Route to the appropriate mode."""
        if self.mode == "gui":
            self._run_gui()
        elif self.mode == "camera":
            self._run_camera()
        elif self.mode == "demo":
            self._run_demo()
        elif self.mode == "train":
            collector = DataCollector(config=self.config)
            collector.run()

    def _run_camera(self):
        """Core real-time recognition loop."""
        self.logger.info(f"Opening camera index {self.config.camera_index}")
        cap = cv2.VideoCapture(self.config.camera_index)

        if not cap.isOpened():
            self.logger.error("Cannot open webcam. Exiting.")
            sys.exit(1)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)

        self.logger.info("Recognition started. Press Q to quit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                self.logger.warning("Dropped frame.")
                continue

            frame = cv2.flip(frame, 1)
            fps = self.fps_counter.tick()

            # Detection
            landmarks, hand_type = self.detector.detect(frame)

            # Classification
            sign, confidence = None, 0.0
            if landmarks:
                sign, confidence = self.classifier.predict(landmarks)

            # Stability tracking
            stable_sign = self.tracker.update(sign)

            # Stats
            if stable_sign:
                self.stats.record(stable_sign)

            # Render UI
            frame = self.overlay.render(frame, landmarks, stable_sign, confidence, fps, hand_type)

            cv2.imshow("hand Sign Language Recognition System", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                self.stats.save()
                self.logger.info("Stats saved.")

        self.stats.save()
        cap.release()
        cv2.destroyAllWindows()
        self.logger.info("Session ended.")

    def _run_gui(self):
        """Launch full Tkinter dashboard, then start camera."""
        try:
            dash = Dashboard(config=self.config, app=self)
            dash.launch()
        except Exception as e:
            self.logger.warning(f"GUI failed ({e}), falling back to camera mode.")
            self._run_camera()

    def _run_demo(self):
        """Demo mode: display a test card without webcam."""
        self.logger.info("Running demo mode (no webcam required).")
        demo_frame = self.overlay.create_demo_frame(
            width=self.config.frame_width,
            height=self.config.frame_height
        )
        cv2.imshow("Sign Language Recognition — DEMO", demo_frame)
        self.logger.info("Demo frame shown. Press any key to exit.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
