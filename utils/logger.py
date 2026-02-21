"""
utils/logger.py
Centralized logging setup for the entire project.

All modules call setup_logger(__name__) to get a consistent
logger with timestamps, module names, and log levels.

Log files are saved in /logs/session_YYYYMMDD.log
"""

import logging
import os
from datetime import datetime

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

_loggers = {}


def setup_logger(name: str, level: str = "INFO") -> logging.Logger:
    """
    Returns a configured logger for the given module name.
    Uses a shared file handler so all modules log to the same session file.

    Args:
        name  : module name (e.g. "HandDetector")
        level : logging level string

    Returns:
        logging.Logger instance
    """
    if name in _loggers:
        return _loggers[name]

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    if not logger.handlers:
        # Console handler
        console = logging.StreamHandler()
        console.setLevel(logging.DEBUG)
        console.setFormatter(logging.Formatter(
            fmt="%(asctime)s  [%(levelname)-7s]  %(name)-18s  %(message)s",
            datefmt="%H:%M:%S"
        ))
        logger.addHandler(console)

        # File handler (session log)
        date_str = datetime.now().strftime("%Y%m%d")
        log_file = os.path.join(LOG_DIR, f"session_{date_str}.log")
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(
            fmt="%(asctime)s  [%(levelname)-7s]  %(name)-18s  %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        ))
        logger.addHandler(file_handler)

    logger.propagate = False
    _loggers[name] = logger
    return logger
