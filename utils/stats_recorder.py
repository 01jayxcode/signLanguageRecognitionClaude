"""
utils/stats_recorder.py
Records per-session recognition statistics and exports JSON reports.

Tracked metrics:
    - Per-sign detection counts
    - Session duration
    - Total frames processed
    - Detection rate
    - Most frequent sign
"""

import json
import os
import time
from datetime import datetime
from utils.logger import setup_logger

STATS_DIR = "logs"


class StatsRecorder:
    """
    Accumulates sign detection events during a session.
    Exports a JSON summary at session end or on demand.
    """

    def __init__(self):
        self.logger = setup_logger("StatsRecorder")
        self._start_time = time.time()
        self._sign_counts: dict[str, int] = {}
        self._total_detections = 0
        self._total_frames = 0

    def record(self, sign: str):
        """Record a confirmed sign detection."""
        if sign:
            self._sign_counts[sign] = self._sign_counts.get(sign, 0) + 1
            self._total_detections += 1

    def tick_frame(self):
        """Call each frame to track total frames processed."""
        self._total_frames += 1

    def get_summary(self) -> dict:
        """Return current session summary as a dict."""
        duration = round(time.time() - self._start_time, 1)
        most_used = max(self._sign_counts, key=self._sign_counts.get) \
            if self._sign_counts else None

        return {
            "session_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "duration_seconds": duration,
            "total_frames": self._total_frames,
            "total_detections": self._total_detections,
            "sign_counts": dict(self._sign_counts),
            "most_detected_sign": most_used,
            "detection_rate_percent": round(
                self._total_detections / max(self._total_frames, 1) * 100, 1
            ),
        }

    def save(self):
        """Save session stats to a JSON file."""
        os.makedirs(STATS_DIR, exist_ok=True)
        summary = self.get_summary()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(STATS_DIR, f"stats_{timestamp}.json")

        with open(filepath, "w") as f:
            json.dump(summary, f, indent=4)

        self.logger.info(f"Session stats saved → {filepath}")
        self.logger.info(
            f"Summary: {self._total_detections} detections | "
            f"Most used: {summary['most_detected_sign']} | "
            f"Duration: {summary['duration_seconds']}s"
        )
        return filepath

    def print_summary(self):
        s = self.get_summary()
        print("\n" + "="*45)
        print("  SESSION SUMMARY")
        print("="*45)
        print(f"  Duration     : {s['duration_seconds']}s")
        print(f"  Detections   : {s['total_detections']}")
        print(f"  Most used    : {s['most_detected_sign']}")
        print(f"  Sign counts  :")
        for sign, count in s["sign_counts"].items():
            print(f"     {sign:<10}: {count}")
        print("="*45 + "\n")
