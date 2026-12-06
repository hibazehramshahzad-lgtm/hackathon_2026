"""Logging setup. Logs go to logs/app.log and to the console.
Privacy rule: we never log names, emails or phone numbers. Only IDs, amounts and scores."""
import logging

from config import LOG_PATH

_configured = False


def get_logger(name: str) -> logging.Logger:
    global _configured
    if not _configured:
        LOG_PATH.parent.mkdir(exist_ok=True)
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        root = logging.getLogger("sahulat")
        root.setLevel(logging.INFO)
        for h in (logging.FileHandler(LOG_PATH, encoding="utf-8"), logging.StreamHandler()):
            h.setFormatter(fmt)
            root.addHandler(h)
        _configured = True
    return logging.getLogger(f"sahulat.{name}")
