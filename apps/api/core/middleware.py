"""ASGI middleware: assign a request id per HTTP request and seed correlation contextvars.

Pure-ASGI (not Starlette's ``BaseHTTPMiddleware``) on purpose: ``BaseHTTPMiddleware``
runs ``dispatch()`` in a separate task, so ``contextvars`` set inside it are *not*
visible to the downstream route handler. Pure-ASGI middleware runs in the same task
as the handler, so the contextvars we set here propagate everywhere — route bodies,
background tasks scheduled from the route, and library code those routes touch.

What the middleware does on every HTTP request:

1. Reads ``X-Request-ID`` from the incoming headers; if absent, generates a short hex id.
2. Sets ``request_id`` contextvar (so all logs from this request carry it).
3. If the URL path matches ``/sessions/{sess_xxxxxxxxxxxx}/...`` it also seeds
   ``session_id`` from that path component as a convenience — routes can override
   via :func:`apps.api.core.logging.set_session_id` after parsing the body if needed.
4. Echoes the ``X-Request-ID`` back on the response so the client (and the test
   harness) can correlate.
"""
from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from apps.api.core.logging import (
    REQUEST_ID_HEADER,
    set_request_id,
    set_session_id,
)


_SESSION_ID_PREFIX = "sess_"


def _new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def _extract_inbound_request_id(headers: list[tuple[bytes, bytes]]) -> str | None:
    needle = REQUEST_ID_HEADER.lower().encode("ascii")
    for k, v in headers:
        if k.lower() == needle:
            try:
                return v.decode("ascii", "ignore").strip() or None
            except Exception:  # noqa: BLE001
                return None
    return None


def _path_session_id(path: str) -> str | None:
    parts = path.split("/")
    for i, p in enumerate(parts):
        if p == "sessions" and i + 1 < len(parts):
            cand = parts[i + 1]
            if cand.startswith(_SESSION_ID_PREFIX):
                return cand
    return None


ASGIApp = Callable[[dict[str, Any], Callable[[], Awaitable[Any]], Callable[[dict[str, Any]], Awaitable[None]]], Awaitable[None]]


class RequestIdMiddleware:
    """Pure ASGI middleware — see module docstring."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[Any]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers: list[tuple[bytes, bytes]] = scope.get("headers", []) or []
        rid = _extract_inbound_request_id(headers) or _new_request_id()
        set_request_id(rid)
        # Reset sid for this request, then seed from path if available.
        set_session_id(_path_session_id(scope.get("path", "")) or "-")

        rid_bytes = rid.encode("ascii", "ignore")
        header_name = REQUEST_ID_HEADER.encode("ascii").lower()

        async def wrapped_send(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                msg_headers = list(message.get("headers", []) or [])
                # Strip any existing X-Request-ID (case-insensitive) before appending ours.
                msg_headers = [(k, v) for (k, v) in msg_headers if k.lower() != header_name]
                msg_headers.append((header_name, rid_bytes))
                message["headers"] = msg_headers
            await send(message)

        await self.app(scope, receive, wrapped_send)
