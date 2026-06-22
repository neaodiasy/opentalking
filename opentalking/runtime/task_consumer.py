"""Worker task consumer.

After the digital-human pipeline removal:
- Only the mock synthesis provider is served, so the per-model branching is gone.
- The FlashTalk single-slot lock is no longer needed (mock is non-blocking).
- The handler dispatch follows the Open-LLM-VTuber pattern: a flat
  ``{cmd: handler}`` table built once at module load, looked up per task.

Public API for the rest of the worker:
    consume_task_queue(redis, avatars_root, device, runners)
    slot_queue_size() -> int        # kept for /queue/status (always 0 now)
    slot_is_occupied() -> bool      # kept for /queue/status (always False now)
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from opentalking.core.config import get_settings
from opentalking.core.queue_status import set_flashtalk_queue_status
from opentalking.core.redis_keys import TASK_QUEUE
from opentalking.core.session_store import set_session_state
from opentalking.runtime.bus import publish_event
from opentalking.pipeline.speak.synthesis_runner import FlashTalkRunner
from opentalking.providers.synthesis.audio2video_client import OmniRTAudio2VideoClient
from opentalking.providers.synthesis.mock_client import MockFlashTalkClient

log = logging.getLogger(__name__)

# Duck-typed runner interface; only FlashTalkRunner ships now.
AnyRunner = Any


# ---------------------------------------------------------------------------
# Public slot-status shims (kept for /queue/status; mock mode is always free)
# ---------------------------------------------------------------------------

def slot_queue_size() -> int:
    """Number of sessions waiting on the FlashTalk slot. Mock mode never queues."""
    return 0


def slot_is_occupied() -> bool:
    """Whether the FlashTalk slot is held. Mock mode is non-blocking."""
    return False


async def _sync_slot_status(r: Any) -> None:
    """Mirror the slot status into Redis so /queue/status reflects reality.

    Always 0 / False now that the FlashTalk single-slot lock was removed.
    """
    try:
        await set_flashtalk_queue_status(r, slot_occupied=False, queue_size=0)
    except Exception:
        log.warning("failed to sync FlashTalk slot status to Redis", exc_info=True)


def _log_task_exception(task: asyncio.Task, sid: str) -> None:
    """Surface init errors that would otherwise stay silent."""
    try:
        exc = task.exception()
    except asyncio.CancelledError:
        log.info("init task cancelled: session=%s", sid)
        return
    except Exception:
        log.exception("init task state check failed: session=%s", sid)
        return
    if exc is not None:
        log.exception("init task failed: session=%s", sid, exc_info=exc)


# ---------------------------------------------------------------------------
# Runner factory (mock-only)
# ---------------------------------------------------------------------------

def _create_runner(
    task: dict[str, Any],
    r: Any,
    avatars_root: Path,
    device: str,
) -> AnyRunner:
    """Build a FlashTalkRunner driving the in-process MockFlashTalkClient."""
    del device  # mock client doesn't care about device
    sid = str(task["session_id"])
    avatar_id = str(task["avatar_id"])
    settings = get_settings()

    return FlashTalkRunner(
        session_id=sid,
        avatar_id=avatar_id,
        avatars_root=avatars_root,
        redis=r,
        flashtalk_ws_url=None,
        audio2video_client=OmniRTAudio2VideoClient(MockFlashTalkClient()),
        custom_ref_image_path=str(task.get("custom_ref_image_path", "") or ""),
        # `system_prompt` is still wired into ConversationHistory for display
        # purposes but the worker no longer talks to any LLM — replies arrive
        # already-rendered via /speak with raw=true from brain/meeting/reply.
        system_prompt=str(task.get("llm_system_prompt", "") or settings.llm_system_prompt)
        or "你是一个友好的数字人助手，请用简洁的语言回答问题。不要使用表情符号或emoji。",
        model_type="mock",
        wav2lip_postprocess_mode=str(task.get("wav2lip_postprocess_mode", "") or ""),
        fasterliveportrait_config=task.get("fasterliveportrait_config")
        if isinstance(task.get("fasterliveportrait_config"), dict)
        else None,
        tts_rate=str(task.get("tts_rate", "") or "") or None,
    )


async def _do_init(
    task: dict[str, Any],
    r: Any,
    avatars_root: Path,
    device: str,
    runners: dict[str, AnyRunner],
    sid: str,
) -> None:
    """Create runner and run its `prepare()`. Emits worker-ready event."""
    runner = _create_runner(task, r, avatars_root, device)
    runners[sid] = runner
    try:
        await runner.prepare()
        await set_session_state(r, sid, "worker_ready")
        await publish_event(r, sid, "session.queued", {
            "session_id": sid,
            "position": 0,
            "message": "worker_ready",
        })
    except Exception:
        runners.pop(sid, None)
        await set_session_state(r, sid, "error")
        raise


# ---------------------------------------------------------------------------
# Command handlers (one per supported `cmd`)
# ---------------------------------------------------------------------------

HandlerCtx = tuple[dict[str, Any], Any, Path, str, dict[str, AnyRunner], str]
Handler = Callable[..., Awaitable[None]]


async def _handle_init(
    task: dict[str, Any],
    r: Any,
    avatars_root: Path,
    device: str,
    runners: dict[str, AnyRunner],
    sid: str,
) -> None:
    if sid in runners:
        return
    await _do_init(task, r, avatars_root, device, runners, sid)


async def _handle_speak(
    task: dict[str, Any],
    r: Any,
    avatars_root: Path,
    device: str,
    runners: dict[str, AnyRunner],
    sid: str,
) -> None:
    del r, avatars_root, device  # speak doesn't touch these
    runner = runners.get(sid)
    if not runner:
        log.warning("unknown session %s for cmd speak", sid)
        return
    text = str(task.get("text", ""))
    tts_voice = (task.get("tts_voice") or task.get("voice") or "").strip() or None
    tts_provider = (task.get("tts_provider") or "").strip().lower() or None
    tts_model = (task.get("tts_model") or "").strip() or None
    tts_rate = (task.get("tts_rate") or "").strip() or None
    tts_pitch = (task.get("tts_pitch") or "").strip() or None
    raw = bool(task.get("raw"))

    enqueue_unix = task.get("enqueue_unix")
    if isinstance(enqueue_unix, (int, float)):
        log.info(
            "speak task dequeue from API enqueue: %.0f ms session=%s",
            (time.time() - float(enqueue_unix)) * 1000.0,
            sid,
        )
    enqueue_value = float(enqueue_unix) if isinstance(enqueue_unix, (int, float)) else None

    # Optional chat-task hook on the runner (unused for raw=true; kept for compat).
    create_chat_task = getattr(runner, "create_chat_task", None)
    if callable(create_chat_task) and not raw:
        create_chat_task(
            text,
            tts_voice=tts_voice,
            tts_provider=tts_provider,
            tts_model=tts_model,
            enqueue_unix=enqueue_value,
        )
        return

    runner.create_speak_task(
        text,
        tts_voice=tts_voice,
        tts_provider=tts_provider,
        tts_model=tts_model,
        tts_rate=tts_rate,
        tts_pitch=tts_pitch,
        enqueue_unix=enqueue_value,
        raw=raw,
    )


async def _handle_interrupt(
    task: dict[str, Any],
    r: Any,
    avatars_root: Path,
    device: str,
    runners: dict[str, AnyRunner],
    sid: str,
) -> None:
    del task, r, avatars_root, device
    runner = runners.get(sid)
    if runner:
        await runner.interrupt()


async def _handle_close(
    task: dict[str, Any],
    r: Any,
    avatars_root: Path,
    device: str,
    runners: dict[str, AnyRunner],
    sid: str,
) -> None:
    del task, r, avatars_root, device
    runner = runners.pop(sid, None)
    if runner:
        await runner.close()


# Open-LLM-VTuber-style flat dispatch table. Add a new command here when you
# add a new `cmd` to a task payload — no if/elif chain to edit.
_CMD_HANDLERS: dict[str, Handler] = {
    "init": _handle_init,
    "speak": _handle_speak,
    "interrupt": _handle_interrupt,
    "close": _handle_close,
}


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

async def handle_worker_task(
    task: dict[str, Any],
    r: Any,
    avatars_root: Path,
    device: str,
    runners: dict[str, AnyRunner],
) -> None:
    cmd = task.get("cmd")
    sid = task.get("session_id")
    if not sid or not cmd:
        return

    # Restore request_id (if the producer attached it) and tag session_id so every
    # line this handler — and any task it spawns — logs with the same rid+sid as
    # the original HTTP request and any downstream brain call.
    try:
        from apps.api.core.logging import set_request_id as _set_rid
        from apps.api.core.logging import set_session_id as _set_sid

        _set_sid(str(sid))
        rid = task.get("request_id")
        if rid:
            _set_rid(str(rid))
    except Exception:
        pass

    handler = _CMD_HANDLERS.get(str(cmd))
    if handler is None:
        log.warning("unknown cmd %r for session %s", cmd, sid)
        return

    try:
        await handler(task, r, avatars_root, device, runners, str(sid))
    except Exception:
        log.exception("task handler failed: cmd=%s session=%s", cmd, sid)


async def consume_task_queue(
    r: Any,
    avatars_root: Path,
    device: str,
    runners: dict[str, AnyRunner],
) -> None:
    while True:
        try:
            res = await r.brpop(TASK_QUEUE, timeout=5)
            if not res:
                continue
            _, raw = res
            task = json.loads(raw)
            await handle_worker_task(task, r, avatars_root, device, runners)
        except asyncio.CancelledError:
            break
        except Exception:
            log.exception("task consumer error")
