"""Structured logging setup for CopyShield AI."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from core.config import is_serverless, load_config, resolve_path

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_CONFIGURED = False


def get_logger(name: str = "copyshield") -> logging.Logger:
    """Return a configured application logger using rotating file + console output."""
    global _CONFIGURED
    logger = logging.getLogger(name)

    if not _CONFIGURED:
        root = logging.getLogger("copyshield")
        root.setLevel(logging.INFO)
        root.propagate = False

        formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        root.addHandler(console_handler)

        try:
            if is_serverless():
                log_path = Path("/tmp/copyshield.log")
            else:
                cfg = load_config()
                log_path = resolve_path(cfg.get("paths", {}).get("log_file", "data/copyshield.log"))
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                log_path, maxBytes=2_000_000, backupCount=2, encoding="utf-8"
            )
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)
        except Exception:
            # Continue with console logging if file handler cannot initialize.
            pass

        _CONFIGURED = True

    if name != "copyshield" and not name.startswith("copyshield."):
        return logging.getLogger(f"copyshield.{name}")
    return logger
