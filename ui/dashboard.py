"""
ui/dashboard.py
Tkinter-based launcher dashboard.

Shows:
    - Project title and author info
    - Live system status
    - Quick-launch buttons for each mode
    - Session stats panel
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import sys
from utils.logger import setup_logger


class Dashboard:
    """
    Optional GUI launcher window.
    Launches the recognition loop in a background thread.
    """

    BG = "#0d1117"
    CARD = "#161b22"
    ACCENT = "#00c8ff"
    TEXT = "#e6edf3"
    MUTED = "#8b949e"
    GREEN = "#3fb950"
    RED = "#f85149"
    ORANGE = "#d29922"

    def __init__(self, config, app):
        self.config = config
        self.app = app
        self.logger = setup_logger("Dashboard")
        self.root = None

    def launch(self):
        self.root = tk.Tk()
        self.root.title("Hand Sign Language Recognition System")
        self.root.geometry("720x560")
        self.root.configure(bg=self.BG)
        self.root.resizable(False, False)

        self._build_ui()
        self.logger.info("Dashboard launched.")
        self.root.mainloop()

    def _build_ui(self):
        # ── Header ────────────────────────────────────────────────────────────
        header = tk.Frame(self.root, bg="#0a0e14", pady=18)
        header.pack(fill="x")

        tk.Label(header, text="Hand Sign Language Recognition System",
                 font=("Segoe UI", 18, "bold"),
                 fg=self.ACCENT, bg="#0a0e14").pack()

        tk.Label(header, text="Final Year Project  ·  BSC IT Computer Science  ·  v1.0",
                 font=("Segoe UI", 10),
                 fg=self.MUTED, bg="#0a0e14").pack(pady=(4, 0))

        # ── Signs Grid ────────────────────────────────────────────────────────
        signs_frame = tk.Frame(self.root, bg=self.BG, pady=10)
        signs_frame.pack(fill="x", padx=24)

        tk.Label(signs_frame, text="Supported Signs",
                 font=("Segoe UI", 11, "bold"),
                 fg=self.TEXT, bg=self.BG).pack(anchor="w", pady=(0, 6))

        grid = tk.Frame(signs_frame, bg=self.BG)
        grid.pack(fill="x")

        signs = [
            ("🖐️ Hii", "#00c8ff"),
            ("✌️ Peace", "#c084fc"),
            ("👍 Like", "#3fb950"),
            ("👎 Unlike", "#f85149"),
            ("🤙 Cool", "#f0a500"),
        ]

        for i, (label, color) in enumerate(signs):
            card = tk.Frame(grid, bg=self.CARD, padx=10, pady=8,
                            highlightbackground=color, highlightthickness=1)
            card.grid(row=0, column=i, padx=6, pady=4, sticky="ew")
            grid.columnconfigure(i, weight=1)
            tk.Label(card, text=label, font=("Segoe UI", 12),
                     fg=color, bg=self.CARD).pack()

        # ── Config Panel ──────────────────────────────────────────────────────
        cfg_frame = tk.Frame(self.root, bg=self.CARD, padx=20, pady=14)
        cfg_frame.pack(fill="x", padx=24, pady=(10, 4))

        tk.Label(cfg_frame, text="Configuration",
                 font=("Segoe UI", 10, "bold"),
                 fg=self.MUTED, bg=self.CARD).grid(row=0, column=0, columnspan=4,
                                                    sticky="w", pady=(0, 8))

        configs = [
            ("Camera Index", str(self.config.camera_index)),
            ("Confidence", f"{self.config.confidence_threshold:.0%}"),
            ("Resolution", f"{self.config.frame_width}×{self.config.frame_height}"),
            ("Max Hands", str(self.config.max_hands)),
        ]

        for i, (key, val) in enumerate(configs):
            tk.Label(cfg_frame, text=key, font=("Segoe UI", 9),
                     fg=self.MUTED, bg=self.CARD).grid(row=1, column=i*2, padx=(0, 4), sticky="w")
            tk.Label(cfg_frame, text=val, font=("Segoe UI", 9, "bold"),
                     fg=self.TEXT, bg=self.CARD).grid(row=1, column=i*2+1, padx=(0, 20), sticky="w")

        # ── Buttons ───────────────────────────────────────────────────────────
        btn_frame = tk.Frame(self.root, bg=self.BG, pady=14)
        btn_frame.pack(fill="x", padx=24)

        tk.Label(btn_frame, text="Launch Mode",
                 font=("Segoe UI", 11, "bold"),
                 fg=self.TEXT, bg=self.BG).pack(anchor="w", pady=(0, 8))

        btns = tk.Frame(btn_frame, bg=self.BG)
        btns.pack(fill="x")

        btn_configs = [
            ("▶  Start Recognition",   self.ACCENT,  self._start_recognition),
            ("📊  Training Mode",        self.ORANGE,  self._start_training),
            ("🎬  Demo Mode",            self.GREEN,   self._start_demo),
            ("✖  Exit",                self.RED,     self.root.destroy),
        ]

        for text, color, cmd in btn_configs:
            btn = tk.Button(btns, text=text, font=("Segoe UI", 10, "bold"),
                            bg=self.CARD, fg=color, relief="flat",
                            padx=16, pady=10, cursor="hand2",
                            activebackground="#21262d", activeforeground=color,
                            command=cmd)
            btn.pack(side="left", padx=6)

        # ── Footer ────────────────────────────────────────────────────────────
        footer = tk.Frame(self.root, bg=self.BG)
        footer.pack(side="bottom", fill="x", padx=24, pady=12)
        tk.Label(footer,
                 text="Powered by MediaPipe · OpenCV · Python 3.10  ·  Press Q in camera window to stop",
                 font=("Segoe UI", 8), fg=self.MUTED, bg=self.BG).pack()

    def _start_recognition(self):
        self.logger.info("User launched recognition mode.")
        self.root.destroy()
        self.app._run_camera()

    def _start_training(self):
        self.logger.info("User launched training/data-collection mode.")
        self.root.destroy()
        from src.data_collector import DataCollector
        collector = DataCollector(config=self.config)
        collector.run()

    def _start_demo(self):
        self.logger.info("User launched demo mode.")
        self.root.destroy()
        self.app._run_demo()
