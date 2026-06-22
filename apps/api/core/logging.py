"""Structured logging + request_id / session_id context propagation.

Format: ``<ts> <LEVEL> <logger> rid=<req> sid=<sess> | <message>``

`contextvars` carry `request_id` and `session_id` across ``await`` so route handlers,
background tasks and inner library code all log the same correlation key without
threading it explicitly through every function signature.

Used by both ``apps/unified/main.py`` and ``brain/app.py``. When the worker calls the
brain over HTTP it forwards its current `request_id` in the ``X-Request-ID`` header so
the same id appears on both sides — that's what makes "grep one rid, see the whole turn"
possible.
"""
from __future__ import annotations

import logging
import os
import sys
from contextvars import ContextVar

# ----------------------------------------------------------------- context vars

# Default "-" makes log lines a fixed-width visual (so they line up in tail output)
# and stays distinct from real ids (which are hex).
_request_id_var: ContextVar[str] = ContextVar("opentalking_request_id", default="-")
_session_id_var: ContextVar[str] = ContextVar("opentalking_session_id", default="-")


def set_request_id(value: str | None) -> None:
    _request_id_var.set((value or "-").strip() or "-")


def get_request_id() -> str:
    return _request_id_var.get()


def set_session_id(value: str | None) -> None:
    _session_id_var.set((value or "-").strip() or "-")


def get_session_id() -> str:
    return _session_id_var.get()


# ----------------------------------------------------------------- filter / format


class _ContextFilter(logging.Filter):
    """Inject ``request_id`` / ``session_id`` from contextvars onto every ``LogRecord``."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id_var.get()
        record.session_id = _session_id_var.get()
        return True


_FORMAT = (
    "%(asctime)s %(levelname)-7s %(name)s "
    "rid=%(request_id)s sid=%(session_id)s | %(message)s"
)
_DATEFMT = "%Y-%m-%d %H:%M:%S"


# ----------------------------------------------------------------- setup


def setup_logging(level: str | int | None = None) -> None:
    """Replace the root logger's handlers with a single stderr handler in our format.

    Idempotent — safe to call multiple times (later calls re-install).

    Level precedence: explicit ``level`` arg > ``OPENTALKING_LOG_LEVEL`` env > ``INFO``.

    Also collapses uvicorn's three loggers (``uvicorn``, ``uvicorn.error``,
    ``uvicorn.access``) into the root logger so HTTP access logs get the same
    rid/sid annotations as application logs.
    """
    if level is None:
        level = os.environ.get("OPENTALKING_LOG_LEVEL", "INFO")
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)

    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
    handler.addFilter(_ContextFilter())
    root.addHandler(handler)

    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers = []
        lg.propagate = True


# Standard header name shared between worker and brain.
REQUEST_ID_HEADER = "X-Request-ID"
