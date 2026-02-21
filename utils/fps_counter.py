"""
utils/fps_counter.py
Rolling-average FPS counter to smooth out per-frame jitter.
"""

import time
from collections import deque


class FPSCounter:
    """
    Calculates frames per second using a rolling window average.

    More stable than a simple 1/delta calculation because it
    smooths over brief slowdowns caused by detection spikes.
    """

    def __init__(self, window_size: int = 30):
        """
        Args:
            window_size: number of recent frames to average over
        """
        self.window_size = window_size
        self._timestamps: deque = deque(maxlen=window_size)
        self._start = time.time()
        self.total_frames = 0

    def tick(self) -> float:
        """
        Call once per frame. Returns current smoothed FPS.
        """
        now = time.time()
        self._timestamps.append(now)
        self.total_frames += 1

        if len(self._timestamps) < 2:
            return 0.0

        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0

        return (len(self._timestamps) - 1) / elapsed

    def reset(self):
        self._timestamps.clear()
        self._start = time.time()
        self.total_frames = 0

    @property
    def uptime_seconds(self) -> float:
        return time.time() - self._start

    @property
    def average_fps(self) -> float:
        uptime = self.uptime_seconds
        if uptime <= 0:
            return 0.0
        return self.total_frames / uptime
