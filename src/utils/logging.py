"""Minimal logging configuration for the pipeline."""

from __future__ import annotations

import logging
import sys


def get_logger(name: str = "malaria_detection", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger.

    Idempotent: calling this multiple times for the same name does not add
    duplicate handlers.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(stream=sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger
