"""Structured logging utilities for development, runs, and JSONL event tracking."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def setup_logger(name: str, log_file: str | Path, level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a logger writing both to console and a specific file."""
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

        sh = logging.StreamHandler()
        sh.setLevel(level)
        sh.setFormatter(fmt)
        logger.addHandler(sh)

    return logger


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    """Append a JSON object as a single line to a JSONL log file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"timestamp_utc": utc_now_iso(), **record}
    with file_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, default=str) + "\n")


def log_error_event(
    message: str,
    context: dict[str, Any] | None = None,
    errors_log: str | Path = "logs/errors.log",
) -> None:
    """Record an error entry into logs/errors.log."""
    err_path = Path(errors_log)
    err_path.parent.mkdir(parents=True, exist_ok=True)
    ctx_str = json.dumps(context or {}, default=str)
    with err_path.open("a", encoding="utf-8") as f:
        f.write(f"[{utc_now_iso()}] {message} | context={ctx_str}\n")
