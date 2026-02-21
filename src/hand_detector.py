"""
src/hand_detector.py
Wraps MediaPipe Hands for landmark extraction.
Responsible ONLY for detection — not classification.
"""

import cv2
import mediapipe as mp
from utils.logger import setup_logger


class HandDetector:
    """
    Detects hand landmarks from a BGR frame using MediaPipe.

    Returns:
        landmarks : list of 21 NormalizedLandmark objects, or None
        hand_type : "Left" | "Right" | None
    """

    def __init__(self, max_hands=1, detection_confidence=0.75, tracking_confidence=0.6):
        self.logger = setup_logger("HandDetector")
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )

        self.last_landmarks = None
        self.last_hand_type = None
        self.detection_count = 0
        self.miss_count = 0

        self.logger.debug("HandDetector ready.")

    def detect(self, frame):
        """
        Process a BGR frame and return landmarks + hand type.

        Args:
            frame: BGR numpy array (from OpenCV)

        Returns:
            (landmarks, hand_type) or (None, None)
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)
        rgb.flags.writeable = True

        if results.multi_hand_landmarks:
            self.detection_count += 1
            hand_landmarks = results.multi_hand_landmarks[0]
            handedness = results.multi_handedness[0].classification[0].label

            self.last_landmarks = hand_landmarks.landmark
            self.last_hand_type = handedness

            # Draw skeleton onto original frame
            self.mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_styles.get_default_hand_landmarks_style(),
                self.mp_styles.get_default_hand_connections_style()
            )

            return hand_landmarks.landmark, handedness
        else:
            self.miss_count += 1
            return None, None

    def get_detection_rate(self):
        """Returns ratio of successful detections to total frames processed."""
        total = self.detection_count + self.miss_count
        if total == 0:
            return 0.0
        return round(self.detection_count / total * 100, 1)

    def release(self):
        self.hands.close()
        self.logger.debug("HandDetector released.")
