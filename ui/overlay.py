"""
ui/overlay.py
Renders all on-screen graphics onto the camera frame.

Responsibilities:
    - Sign label panel (bottom bar)
    - Confidence bar
    - FPS display
    - Hand type indicator (Left / Right)
    - Supported signs hint strip
    - Demo frame (no-webcam mode)
"""

import cv2
import numpy as np
from src.sign_classifier import SIGN_META
from utils.logger import setup_logger


class OverlayRenderer:
    """
    Stateless renderer — takes frame + data, returns annotated frame.
    All drawing is done with OpenCV primitives.
    """

    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX

    def __init__(self):
        self.logger = setup_logger("OverlayRenderer")

    def render(self, frame, landmarks, sign, confidence, fps, hand_type=None):
        """
        Master render call — applies all UI layers.

        Args:
            frame      : BGR numpy array
            landmarks  : MediaPipe landmarks or None
            sign       : confirmed sign string or None
            confidence : float 0.0–1.0
            fps        : float
            hand_type  : "Left" | "Right" | None

        Returns:
            Annotated BGR frame
        """
        frame = self._draw_top_bar(frame, fps, hand_type)
        frame = self._draw_sign_hint_strip(frame)
        frame = self._draw_bottom_panel(frame, sign, confidence)
        return frame

    # ── Top Bar ───────────────────────────────────────────────────────────────

    def _draw_top_bar(self, frame, fps, hand_type):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 58), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

        cv2.putText(frame, "Hand Sign Language Recognition System",
                    (14, 38), self.FONT, 0.85, (255, 255, 255), 2)

        # FPS badge
        fps_color = (0, 220, 80) if fps >= 24 else (0, 150, 255) if fps >= 15 else (0, 60, 220)
        cv2.putText(frame, f"{fps:.0f} FPS",
                    (w - 110, 38), self.FONT, 0.75, fps_color, 2)

        # Hand type badge
        if hand_type:
            ht_color = (255, 180, 0) if hand_type == "Right" else (0, 200, 255)
            cv2.putText(frame, hand_type,
                        (w - 200, 38), self.FONT, 0.65, ht_color, 1)

        return frame

    # ── Hint Strip ────────────────────────────────────────────────────────────

    def _draw_sign_hint_strip(self, frame):
        h, w = frame.shape[:2]
        strip_y = h - 110
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, strip_y), (w, strip_y + 28), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        signs_text = "  |  ".join(
            [f"{m['emoji']} {name}" for name, m in SIGN_META.items()]
        )
        cv2.putText(frame, signs_text + "   [ Q = quit ]",
                    (10, strip_y + 19),
                    self.FONT, 0.42, (160, 160, 160), 1)
        return frame

    # ── Bottom Panel ──────────────────────────────────────────────────────────

    def _draw_bottom_panel(self, frame, sign, confidence):
        h, w = frame.shape[:2]
        panel_y = h - 82

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, panel_y), (w, h), (18, 18, 18), -1)
        cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

        if sign and sign in SIGN_META:
            meta = SIGN_META[sign]
            bgr = meta["bgr"]

            # Color accent bar
            cv2.rectangle(frame, (0, panel_y), (7, h), bgr, -1)

            # Sign name
            label = f"{meta['emoji']}  {sign}"
            cv2.putText(frame, label,
                        (18, h - 32), self.FONT_BOLD, 1.3, bgr, 2)

            # Description (small)
            cv2.putText(frame, meta["description"],
                        (18, h - 10), self.FONT, 0.42, (160, 160, 160), 1)

            # Confidence bar
            bar_x, bar_y = w - 220, panel_y + 12
            bar_w, bar_h = 200, 14
            filled = int(bar_w * min(confidence, 1.0))

            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                          (60, 60, 60), -1)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h),
                          bgr, -1)
            cv2.putText(frame, f"{confidence*100:.0f}%",
                        (bar_x, bar_y + bar_h + 18), self.FONT, 0.5, (200, 200, 200), 1)
            cv2.putText(frame, "Confidence",
                        (bar_x + 55, bar_y + bar_h + 18), self.FONT, 0.5, (120, 120, 120), 1)

        else:
            cv2.putText(frame, "Waiting for sign...",
                        (18, h - 30), self.FONT, 0.85, (80, 80, 80), 2)

        return frame

    # ── Demo Frame ────────────────────────────────────────────────────────────

    def create_demo_frame(self, width=1280, height=720):
        """Generates a static demo info frame when no webcam is available."""
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (25, 25, 35)

        cv2.putText(frame, "Hand Sign Language Recognition System",
                    (width//2 - 380, 80), self.FONT_BOLD, 1.2, (0, 220, 255), 2)
        cv2.putText(frame, "DEMO MODE — No webcam detected",
                    (width//2 - 260, 130), self.FONT, 0.8, (100, 100, 200), 1)

        y = 220
        for name, meta in SIGN_META.items():
            bgr = meta["bgr"]
            cv2.rectangle(frame, (160, y - 30), (width - 160, y + 10), bgr, 2)
            cv2.putText(frame, f"{meta['emoji']}  {name}  —  {meta['description']}",
                        (180, y), self.FONT, 0.7, bgr, 1)
            y += 70

        cv2.putText(frame, "Press any key to close",
                    (width//2 - 160, height - 40), self.FONT, 0.8, (80, 80, 80), 1)

        return frame
