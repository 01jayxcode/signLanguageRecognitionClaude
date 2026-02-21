"""
src/sign_classifier.py
Rule-based sign classifier using finger-state analysis.

Supported signs:
    - Hii     : All 5 fingers open (open palm)
    - Peace   : Index + Middle fingers up
    - Like    : Thumbs up
    - Unlike  : Thumbs down
    - Cool    : Thumb + Pinky out (shaka)

Architecture:
    The classifier operates in two stages:
    1. Feature Extraction  — convert landmarks to a feature vector
    2. Rule Matching       — match feature vector against sign rules
"""

import math
from utils.logger import setup_logger


# ─── Sign Metadata ───────────────────────────────────────────────────────────

SIGN_META = {
    "Hii": {
        "emoji":   "🖐️",
        "color":   (255, 180, 0),       # Cyan-ish blue
        "bgr":     (0, 200, 255),
        "description": "Open palm — all five fingers extended upward"
    },
    "Peace": {
        "emoji":   "✌️",
        "color":   (180, 100, 220),
        "bgr":     (200, 80, 180),
        "description": "Index and middle fingers raised, others folded"
    },
    "Like": {
        "emoji":   "👍",
        "color":   (0, 200, 80),
        "bgr":     (50, 200, 0),
        "description": "Thumb pointing upward, all other fingers curled"
    },
    "Unlike": {
        "emoji":   "👎",
        "color":   (0, 80, 220),
        "bgr":     (60, 60, 220),
        "description": "Thumb pointing downward, all other fingers curled"
    },
    "Cool": {
        "emoji":   "🤙",
        "color":   (255, 160, 0),
        "bgr":     (0, 160, 255),
        "description": "Thumb and pinky extended (shaka / hang-loose)"
    },
}

SIGN_NAMES = list(SIGN_META.keys())


# ─── Classifier ──────────────────────────────────────────────────────────────

class SignClassifier:
    """
    Converts a set of 21 MediaPipe hand landmarks into a recognized sign name
    using a deterministic rule-based approach.
    """

    # Landmark IDs
    FINGERTIP_IDS = [4, 8, 12, 16, 20]
    FINGER_PIP_IDS = [3, 6, 10, 14, 18]
    FINGER_MCP_IDS = [1, 5, 9, 13, 17]
    WRIST_ID = 0

    def __init__(self):
        self.logger = setup_logger("SignClassifier")
        self.prediction_history = []
        self.total_predictions = 0
        self.sign_counts = {s: 0 for s in SIGN_NAMES}
        self.logger.debug("SignClassifier initialized with rule-based engine.")

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(self, landmarks):
        """
        Given MediaPipe landmarks, return (sign_name, confidence).

        Args:
            landmarks: list of 21 NormalizedLandmark

        Returns:
            (str, float) : sign name and pseudo-confidence, or (None, 0.0)
        """
        features = self._extract_features(landmarks)
        sign = self._match_rules(features, landmarks)

        if sign:
            self.total_predictions += 1
            self.sign_counts[sign] = self.sign_counts.get(sign, 0) + 1
            confidence = self._estimate_confidence(features, sign)
            self.logger.debug(f"Predicted: {sign} ({confidence:.2f})")
            return sign, confidence

        return None, 0.0

    def get_sign_meta(self, sign_name):
        return SIGN_META.get(sign_name, {})

    def get_stats(self):
        return {
            "total_predictions": self.total_predictions,
            "sign_counts": dict(self.sign_counts)
        }

    # ── Feature Extraction ────────────────────────────────────────────────────

    def _extract_features(self, landmarks):
        """
        Build a compact feature dict from the 21 landmarks.
        """
        tips = self.FINGERTIP_IDS
        pips = self.FINGER_PIP_IDS
        mcps = self.FINGER_MCP_IDS

        # Finger states: 1 = extended, 0 = curled
        fingers = [0] * 5

        # Thumb — use x-axis comparison (mirrored camera)
        fingers[0] = 1 if landmarks[tips[0]].x < landmarks[pips[0]].x else 0

        # Index → Pinky — use y-axis (tip above pip = extended)
        for i in range(1, 5):
            fingers[i] = 1 if landmarks[tips[i]].y < landmarks[pips[i]].y else 0

        # Wrist and thumb positions for orientation
        wrist_y    = landmarks[self.WRIST_ID].y
        thumb_tip_y = landmarks[tips[0]].y
        thumb_mcp_y = landmarks[mcps[0]].y

        # Angle helpers
        index_tip  = (landmarks[tips[1]].x, landmarks[tips[1]].y)
        middle_tip = (landmarks[tips[2]].x, landmarks[tips[2]].y)
        tip_spread = self._distance(index_tip, middle_tip)

        return {
            "fingers":       fingers,
            "thumb_down":    thumb_tip_y > wrist_y + 0.06,
            "thumb_up":      thumb_tip_y < thumb_mcp_y - 0.05,
            "tip_spread":    tip_spread,
            "wrist_y":       wrist_y,
        }

    # ── Rule Matching ─────────────────────────────────────────────────────────

    def _match_rules(self, f, landmarks):
        """
        Match extracted features against each sign rule.
        Returns the first matched sign name, or None.
        """
        fingers = f["fingers"]
        thumb, index, middle, ring, pinky = fingers

        # LIKE — thumb up, rest curled
        if f["thumb_up"] and index == 0 and middle == 0 and ring == 0 and pinky == 0:
            return "Like"

        # UNLIKE — thumb down, rest curled
        if f["thumb_down"] and index == 0 and middle == 0 and ring == 0 and pinky == 0:
            return "Unlike"

        # HIi — all fingers open
        if thumb == 1 and index == 1 and middle == 1 and ring == 1 and pinky == 1:
            return "Hii"

        # PEACE — index + middle up, others down
        if index == 1 and middle == 1 and ring == 0 and pinky == 0:
            return "Peace"

        # COOL — thumb + pinky out
        if thumb == 1 and index == 0 and middle == 0 and ring == 0 and pinky == 1:
            return "Cool"

        return None

    # ── Confidence Estimation ─────────────────────────────────────────────────

    def _estimate_confidence(self, features, sign):
        """
        Heuristic confidence score (0.0–1.0) based on how cleanly features match.
        Not a real probability — used for UI display only.
        """
        fingers = features["fingers"]

        if sign == "Like":
            # Confidence based on how flat the other fingers are
            curled_sum = sum(1 - fingers[i] for i in range(1, 5))
            return 0.70 + 0.07 * curled_sum

        if sign == "Unlike":
            curled_sum = sum(1 - fingers[i] for i in range(1, 5))
            return 0.68 + 0.07 * curled_sum

        if sign == "Hii":
            return 0.80 + 0.04 * sum(fingers)

        if sign == "Peace":
            return 0.82 if fingers[3] == 0 and fingers[4] == 0 else 0.65

        if sign == "Cool":
            middle_curled = 1 - fingers[2]
            ring_curled   = 1 - fingers[3]
            return 0.72 + 0.07 * (middle_curled + ring_curled)

        return 0.70

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _distance(p1, p2):
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
