"""
Single-process entry: FastAPI serves REST + SSE; worker task queue runs in-process.

Similar UX to LiveTalking's ``python app.py`` (one HTTP port, no external Redis).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

# legacy registry import removed
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from apps.api.core.config import get_settings
from apps.api.core.logging import setup_logging
from apps.api.core.middleware import RequestIdMiddleware
from apps.api.routes import avatars, events, health, models, sessions, tts_preview, voices
from opentalking.voice.store import init_voice_store
from opentalking.core.in_memory_redis import InMemoryRedis
from opentalking.runtime.task_consumer import consume_task_queue

# Runner type is duck-typed (FlashTalkRunner in mock mode); kept generic.
from typing import Any as _AnyRunner

log = logging.getLogger(__name__)


def _unified_uvicorn_workers() -> int:
    """Unified 的会话、任务队列、SessionRunner 均在单进程内存；多 worker 会导致随机 404 等故障。"""
    raw = os.environ.get("OPENTALKING_UNIFIED_UVICORN_WORKERS", "1").strip()
    try:
        n = int(raw)
    except ValueError:
        log.warning("Invalid OPENTALKING_UNIFIED_UVICORN_WORKERS=%r, using 1", raw)
        return 1
    if n != 1:
        log.error(
            "OPENTALKING_UNIFIED_UVICORN_WORKERS=%s is unsupported: session + worker share one process. "
            "Forcing 1. If you used `uvicorn ... --workers N`, remove it or use split API+worker with Redis.",
            n,
        )
        return 1
    return 1


def _env_bool(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


async def _prewarm_local_stt_on_startup() -> None:
    if not _env_bool("OPENTALKING_STT_PREWARM_ON_STARTUP", default=True):
        log.info("STT startup prewarm disabled by OPENTALKING_STT_PREWARM_ON_STARTUP=0")
        return

    def _do_prewarm() -> tuple[bool, dict[str, str]]:
        from opentalking.providers.stt import factory as stt_factory

        status = stt_factory.stt_status()
        return stt_factory.prewarm_stt_adapter(), status

    loop = asyncio.get_running_loop()
    try:
        prewarmed, status = await loop.run_in_executor(None, _do_prewarm)
    except Exception:  # noqa: BLE001
        log.warning("STT startup prewarm failed; service will continue", exc_info=True)
        return
    if prewarmed:
        log.info(
            "STT startup prewarm ready: provider=%s model=%s device=%s model_dir=%s",
            status.get("provider"),
            status.get("model"),
            status.get("device"),
            status.get("model_dir"),
        )
    else:
        log.info("STT startup prewarm skipped: provider=%s", status.get("provider"))


@asynccontextmanager
async def unified_lifespan(app: FastAPI):
    init_voice_store()
    settings = get_settings()
    app.state.settings = settings
    log.info(
        "Unified: single HTTP worker required (in-memory session + task queue + runners). "
        "Do not use gunicorn/uvicorn --workers>1; do not load-balance multiple unified instances without sticky routing."
    )
    mem = InMemoryRedis()
    app.state.redis = mem
    runners: dict[str, _AnyRunner] = {}
    app.state.session_runners = runners
    avatars_root = Path(
        os.environ.get("OPENTALKING_AVATARS_DIR", "./examples/avatars")
    ).resolve()
    device = os.environ.get("OPENTALKING_TORCH_DEVICE", "cpu")
    consumer = asyncio.create_task(
        consume_task_queue(mem, avatars_root, device, runners)
    )
    log.info(
        "OpenTalking unified mode: in-memory broker, avatars=%s device=%s",
        avatars_root,
        device,
    )
    await _prewarm_local_stt_on_startup()

    yield
    consumer.cancel()
    try:
        await consumer
    except asyncio.CancelledError:
        pass
    for s in list(runners.values()):
        await s.close()
    runners.clear()
    await mem.aclose()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="OpenTalking Unified",
        description="API + worker in one process (no Redis)",
        lifespan=unified_lifespan,
    )
    # CORS first (outermost), RequestId next so X-Request-ID is set before any route
    # body runs and CORS preflight responses carry it too.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestIdMiddleware)
    app.include_router(health.router)
    app.include_router(models.router)
    app.include_router(avatars.router)
    app.include_router(sessions.router)
    app.include_router(events.router)
    app.include_router(tts_preview.router)
    app.include_router(voices.router)
    return app


def main() -> None:
    # Structured logging (request_id + session_id correlation) replaces the prior
    # `logging.basicConfig(level=INFO)`. See `apps/api/core/logging.py`.
    setup_logging()
    parser = argparse.ArgumentParser(description="OpenTalking single-process server")
    parser.add_argument("--host", default=os.environ.get("OPENTALKING_UNIFIED_HOST", "0.0.0.0"))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("OPENTALKING_UNIFIED_PORT", "8000")),
    )
    args = parser.parse_args()
    workers = _unified_uvicorn_workers()
    # log_config=None: don't let uvicorn re-install its own log handlers; ours from
    # setup_logging() (called above) must stay in place so every line has rid/sid.
    uvicorn.run(
        "apps.unified.main:create_app",
        host=args.host,
        port=args.port,
        factory=True,
        workers=workers,
        log_config=None,
    )


if __name__ == "__main__":
    main()
