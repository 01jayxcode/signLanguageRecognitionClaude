"""
src/gesture_tracker.py
Temporal smoothing — prevents sign flickering on screen.

A sign is only "confirmed" if it appears consistently for
N consecutive frames. This eliminates false positives from
brief ambiguous hand positions during transitions.
"""

from collections import deque
from utils.logger import setup_logger


class GestureTracker:
    """
    Smooths raw per-frame predictions over a sliding window.

    Algorithm:
        - Maintain a rolling buffer of the last `history_size` predictions
        - A sign is confirmed only when it appears in >= `stability_frames`
          of the last N frames
        - Returns the confirmed sign, or the previous stable sign if no
          new sign reaches threshold
    """

    def __init__(self, stability_frames: int = 8, history_size: int = 15):
        self.stability_frames = stability_frames
        self.history_size = history_size
        self.logger = setup_logger("GestureTracker")

        self.buffer: deque = deque(maxlen=history_size)
        self.current_sign: str | None = None
        self.confirmation_count: int = 0
        self.transition_count: int = 0

    def update(self, raw_sign: str | None) -> str | None:
        """
        Feed a new raw prediction and return the stable confirmed sign.

        Args:
            raw_sign: sign name from classifier, or None

        Returns:
            Confirmed sign name, or None
        """
        self.buffer.append(raw_sign)

        if len(self.buffer) < self.stability_frames:
            return self.current_sign

        # Count occurrences in recent buffer
        recent = list(self.buffer)[-self.stability_frames:]
        counts = {}
        for s in recent:
            if s is not None:
                counts[s] = counts.get(s, 0) + 1

        if not counts:
            # No sign detected consistently
            if self.current_sign is not None:
                self.logger.debug("Sign lost.")
            self.current_sign = None
            return None

        best_sign = max(counts, key=counts.get)
        best_count = counts[best_sign]

        if best_count >= self.stability_frames:
            if best_sign != self.current_sign:
                self.transition_count += 1
                self.logger.info(
                    f"Sign confirmed: {best_sign} "
                    f"({best_count}/{self.stability_frames} frames)"
                )
            self.current_sign = best_sign
            self.confirmation_count += 1
        else:
            # Not stable enough yet — hold previous
            pass

        return self.current_sign

    def reset(self):
        """Clear buffer and reset state."""
        self.buffer.clear()
        self.current_sign = None
        self.logger.debug("Tracker reset.")

    def get_stats(self):
        return {
            "current_sign": self.current_sign,
            "confirmations": self.confirmation_count,
            "transitions": self.transition_count,
            "buffer_length": len(self.buffer),
        }
