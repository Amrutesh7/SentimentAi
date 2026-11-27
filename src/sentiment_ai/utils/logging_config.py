"""Central logging configuration for the SentimentAI application."""

from __future__ import annotations

import logging
import os


def configure_logging(level: str | None = None) -> None:
    """Configure consistent console logging for the application.

    The level defaults to ``SENTIMENTAI_LOG_LEVEL`` and then ``INFO``.
    """
    selected_level = (level or os.getenv("SENTIMENTAI_LOG_LEVEL", "INFO")).upper()
    numeric_level = getattr(logging, selected_level, None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid logging level: {selected_level}")

    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
