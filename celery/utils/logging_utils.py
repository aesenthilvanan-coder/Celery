"""Configure loguru or stdlib logging."""

from __future__ import annotations

import logging
from typing import Any


def setup_logging(level: str = "INFO") -> None:
    try:
        from loguru import logger as loguru_logger

        loguru_logger.remove()
        loguru_logger.add(lambda msg: print(msg, end=""), level=level)
    except Exception:
        logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO))


def get_logger(name: str) -> Any:
    try:
        from loguru import logger

        return logger.bind(name=name)
    except Exception:
        return logging.getLogger(name)
