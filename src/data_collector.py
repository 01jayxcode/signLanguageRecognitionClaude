"""
src/data_collector.py
Data collection utility for building a labelled training dataset.

Usage (from main.py --mode train):
    - Shows camera feed
    - Press 1-5 to label frames for each sign
    - Press S to save collected sample
    - Press Q to quit and export CSV

Output:
    data/samples/dataset_YYYYMMDD_HHMMSS.csv
    Each row: 63 landmark features (x,y,z × 21) + label
"""

import cv2
import csv
import os
import time
import mediapipe as mp
from datetime import datetime
from utils.logger import setup_logger


SIGN_KEYS = {
    ord('1'): "Hii",
    ord('2'): "Peace",
    ord('3'): "Like",
    ord('4'): "Unlike",
    ord('5'): "Cool",
}

SIGN_COLORS = {
    "Hii":    (0, 255, 200),
    "Peace":  (200, 80, 255),
    "Like":   (0, 220, 50),
    "Unlike": (60, 60, 220),
    "Cool":   (0, 160, 255),
}


class DataCollector:
    """
    Collects raw landmark data and saves labelled samples to CSV.
    Used for building / expanding the training dataset.
    """

    def __init__(self, config):
        self.config = config
        self.logger = setup_logger("DataCollector")
        self.samples = []
        self.current_label = None

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands_model = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.75,
            min_tracking_confidence=0.6
        )

        os.makedirs("data/samples", exist_ok=True)

    def run(self):
        """Main collection loop."""
        cap = cv2.VideoCapture(self.config.camera_index)
        if not cap.isOpened():
            self.logger.error("Cannot open camera.")
            return

        self.logger.info("Data collection mode started.")
        self.logger.info("Keys: 1=Hii  2=Peace  3=Like  4=Unlike  5=Cool  S=Save  Q=Quit")

        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands_model.process(rgb)

            landmarks_flat = None

            if results.multi_hand_landmarks:
                hl = results.multi_hand_landmarks[0]
                self.mp_draw.draw_landmarks(frame, hl, self.mp_hands.HAND_CONNECTIONS)
                landmarks_flat = []
                for lm in hl.landmark:
                    landmarks_flat.extend([lm.x, lm.y, lm.z])

            self._draw_collector_ui(frame, landmarks_flat)

            key = cv2.waitKey(1) & 0xFF

            if key in SIGN_KEYS:
                self.current_label = SIGN_KEYS[key]
                if landmarks_flat:
                    row = landmarks_flat + [self.current_label]
                    self.samples.append(row)
                    self.logger.info(
                        f"Saved sample #{len(self.samples)} for '{self.current_label}'"
                    )

            elif key == ord('s'):
                self._save_csv()

            elif key == ord('q'):
                break

        self._save_csv()
        cap.release()
        cv2.destroyAllWindows()

    def _draw_collector_ui(self, frame, landmarks_flat):
        h, w = frame.shape[:2]

        # Top bar
        cv2.rectangle(frame, (0, 0), (w, 55), (20, 20, 20), -1)
        cv2.putText(frame, "DATA COLLECTION MODE", (10, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2)

        # Sample count
        cv2.putText(frame, f"Samples: {len(self.samples)}", (w - 180, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (180, 255, 100), 2)

        # Key guide
        guide = "1:Hii  2:Peace  3:Like  4:Unlike  5:Cool  S:Save  Q:Quit"
        cv2.putText(frame, guide, (10, h - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

        # Current label
        if self.current_label:
            color = SIGN_COLORS.get(self.current_label, (255, 255, 255))
            cv2.putText(frame, f"Label: {self.current_label}", (10, h - 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Landmark availability
        status = "Hand: DETECTED" if landmarks_flat else "Hand: NOT DETECTED"
        color = (0, 220, 100) if landmarks_flat else (60, 60, 220)
        cv2.putText(frame, status, (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow("Data Collector — Sign Language Recognition", frame)

    def _save_csv(self):
        if not self.samples:
            self.logger.warning("No samples to save.")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"data/samples/dataset_{timestamp}.csv"

        headers = []
        for i in range(21):
            headers += [f"x{i}", f"y{i}", f"z{i}"]
        headers.append("label")

        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(self.samples)

        self.logger.info(f"Saved {len(self.samples)} samples → {filename}")
        self.samples = []  # Reset after save
