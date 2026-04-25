"""
logging_utils.py — Configures structured logging for the application.
"""
import logging
import os
from rag_support_assistant.config import config


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger for *name*."""
    os.makedirs(os.path.dirname(config.LOG_FILE), exist_ok=True)

    logger = logging.getLogger(name)
    if logger.handlers:          # avoid adding duplicate handlers
        return logger

    logger.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    try:
        fh = logging.FileHandler(config.LOG_FILE)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except OSError:
        pass  # Non-fatal if log dir is not writable

    return logger
