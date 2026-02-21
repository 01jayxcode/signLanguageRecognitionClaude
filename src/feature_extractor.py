"""
src/feature_extractor.py
Extracts normalized, rotation-invariant features from raw landmarks.

Used by both the classifier and the data collector to ensure
that features are consistent regardless of hand size or position.

Features extracted (per hand):
    - Relative finger angles     (5 values)
    - Finger extension ratios    (5 values)
    - Wrist-normalized positions (42 values: x,y for 21 landmarks)
    - Palm orientation vector    (2 values)
"""

import math
import numpy as np
from utils.logger import setup_logger


class FeatureExtractor:
    """
    Converts raw MediaPipe landmarks into a stable feature vector.

    The key design goal is invariance:
        - Scale-invariant   : normalized by palm size
        - Position-invariant: wrist anchored to origin
        - Rotation-robust   : angles measured relative to palm axis
    """

    WRIST = 0
    THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
    INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
    MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
    RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
    PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

    FINGER_CHAINS = [
        [1, 2, 3, 4],    # Thumb
        [5, 6, 7, 8],    # Index
        [9, 10, 11, 12], # Middle
        [13, 14, 15, 16],# Ring
        [17, 18, 19, 20] # Pinky
    ]

    def __init__(self):
        self.logger = setup_logger("FeatureExtractor")

    def extract(self, landmarks) -> np.ndarray:
        """
        Full feature vector for ML pipeline.

        Returns:
            np.ndarray of shape (54,) — flattened feature vector
        """
        pts = [(lm.x, lm.y) for lm in landmarks]

        # Normalize: translate wrist to origin, scale by palm width
        wrist = pts[self.WRIST]
        palm_width = self._dist(pts[5], pts[17]) + 1e-6

        normalized = [
            ((x - wrist[0]) / palm_width, (y - wrist[1]) / palm_width)
            for x, y in pts
        ]

        flat = [val for pt in normalized for val in pt]  # 42 values

        # Finger extension ratios
        extension_ratios = self._finger_extension_ratios(normalized)   # 5 values

        # Inter-finger angles
        angles = self._finger_angles(normalized)   # 5 values

        # Palm orientation
        orientation = self._palm_orientation(normalized)   # 2 values

        feature_vector = flat + extension_ratios + angles + orientation
        return np.array(feature_vector, dtype=np.float32)

    def extract_simple(self, landmarks) -> dict:
        """
        Returns a human-readable feature dict (used by rule-based classifier).
        """
        pts = [(lm.x, lm.y, lm.z) for lm in landmarks]
        return {
            "points": pts,
            "extension_ratios": self._finger_extension_ratios(
                [(x, y) for x, y, z in pts]
            ),
        }

    # ── Internal Helpers ──────────────────────────────────────────────────────

    def _finger_extension_ratios(self, pts):
        """
        For each finger: ratio of tip-to-base distance vs max possible length.
        Close to 1.0 = extended, close to 0.0 = curled.
        """
        ratios = []
        for chain in self.FINGER_CHAINS:
            base = pts[chain[0]]
            tip  = pts[chain[-1]]
            # Max length = sum of segment lengths
            chain_len = sum(
                self._dist(pts[chain[i]], pts[chain[i+1]])
                for i in range(len(chain)-1)
            )
            direct_dist = self._dist(base, tip)
            ratio = direct_dist / (chain_len + 1e-6)
            ratios.append(round(ratio, 4))
        return ratios

    def _finger_angles(self, pts):
        """Bend angle at PIP joint for each finger (radians)."""
        pip_ids = [3, 6, 10, 14, 18]   # IP / PIP
        mcp_ids = [2, 5, 9, 13, 17]    # MCP
        tip_ids = [4, 8, 12, 16, 20]   # TIP

        angles = []
        for mcp, pip, tip in zip(mcp_ids, pip_ids, tip_ids):
            angle = self._angle_between(pts[mcp], pts[pip], pts[tip])
            angles.append(round(angle, 4))
        return angles

    def _palm_orientation(self, pts):
        """Direction vector from wrist to middle MCP."""
        wrist = pts[0]
        middle_mcp = pts[9]
        dx = middle_mcp[0] - wrist[0]
        dy = middle_mcp[1] - wrist[1]
        mag = math.sqrt(dx**2 + dy**2) + 1e-6
        return [round(dx/mag, 4), round(dy/mag, 4)]

    @staticmethod
    def _dist(p1, p2):
        return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

    @staticmethod
    def _angle_between(a, b, c):
        """Angle at point B formed by A-B-C."""
        ba = (a[0]-b[0], a[1]-b[1])
        bc = (c[0]-b[0], c[1]-b[1])
        dot = ba[0]*bc[0] + ba[1]*bc[1]
        mag_ba = math.sqrt(ba[0]**2 + ba[1]**2) + 1e-6
        mag_bc = math.sqrt(bc[0]**2 + bc[1]**2) + 1e-6
        cos_angle = max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))
        return math.acos(cos_angle)
