from __future__ import annotations

import asyncio
import inspect
import logging
import os
import tempfile
import time
from collections.abc import Awaitable
from pathlib import Path
from typing import Any

import redis.asyncio as redis
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from opentalking.avatar.loader import load_avatar_bundle
from apps.api.schemas.session import (
    CreateSessionRequest,
    CreateSessionResponse,
    SpeakRequest,
    WebRTCOfferRequest,
)
from apps.api.services import session_service
from apps.api.services.worker_service import forward_webrtc_offer
from apps.api.core.config import get_settings
from opentalking.core.queue_status import get_flashtalk_queue_status
from opentalking.providers.stt.dashscope.adapter import ensure_wav_16k_mono
from opentalking.providers.stt.factory import normalize_stt_provider, stt_provider_config, transcribe_wav_path_sync
from opentalking.providers.tts.edge_zh_voices import normalize_optional_edge_voice
from opentalking.providers.tts.providers import BAILIAN_TTS_PROVIDERS, LOCAL_TTS_PROVIDERS, normalize_tts_provider
from opentalking.providers.tts.factory import tts_provider_config
from opentalking.providers.tts.qwen_tts_voices import normalize_optional_qwen_voice, sanitize_qwen_model


def _normalize_tts_rate(raw: str | None) -> str | None:
    """Validate an Edge TTS rate like '+20%' / '-25%'. Returns None if empty/invalid.

    Format-checked (sign + 1-3 digits + '%') to avoid passing arbitrary strings
    into the TTS engine. '+0%' is normalized to None (normal speed).
    """
    import re

    s = (raw or "").strip()
    if not s:
        return None
    if not re.fullmatch(r"[+-]\d{1,3}%", s):
        return None
    if s in ("+0%", "-0%"):
        return None
    return s


def _effective_tts_provider(requested: str | None) -> str:
    r = (requested or "").strip().lower()
    if r:
        return r
    try:
        settings = get_settings()
        return getattr(settings, "normalized_tts_default_provider", None) or settings.tts_provider.strip().lower()
    except Exception:
        return "edge"


_BAILIAN_TTS = BAILIAN_TTS_PROVIDERS
_LOCAL_TTS = LOCAL_TTS_PROVIDERS


def _is_flashtalk_compatible_model(model: str | None) -> bool:
    return (model or "").strip().lower() in {"flashtalk", "flashhead", "fasterliveportrait"}


def _settings_value(settings: object, name: str) -> str:
    return str(getattr(settings, name, "") or "").strip()


def _env_or_settings(settings: object, env_name: str, settings_name: str) -> str:
    return os.environ.get(env_name, "").strip() or _settings_value(settings, settings_name)


def _effective_stt_provider(requested: str | None, settings: object) -> str:
    try:
        return (
            normalize_stt_provider(requested, default=None)
            or _settings_value(settings, "normalized_stt_default_provider")
            or _settings_value(settings, "normalized_stt_provider")
            or "dashscope"
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def _require_audio_provider_config(
    *,
    stt_provider: str,
    tts_provider: str | None,
    settings: object,
) -> None:
    if stt_provider == "dashscope" and not stt_provider_config("dashscope").get("key_set"):
        raise HTTPException(
            status_code=400,
            detail="API STT 缺少 OPENTALKING_STT_DASHSCOPE_API_KEY，请在后端 .env 配置后重启服务。",
        )
    if stt_provider == "openrouter" and not stt_provider_config("openrouter").get("key_set"):
        raise HTTPException(
            status_code=400,
            detail="API STT 缺少 OPENTALKING_STT_OPENROUTER_API_KEY，请在后端 .env 配置后重启服务。",
        )
    effective_tts = (
        tts_provider
        or _settings_value(settings, "normalized_tts_default_provider")
        or _settings_value(settings, "normalized_tts_provider")
        or "edge"
    )
    if effective_tts in _BAILIAN_TTS and not tts_provider_config(effective_tts).get("key_set"):
        raise HTTPException(
            status_code=400,
            detail="API TTS 缺少 OPENTALKING_TTS_DASHSCOPE_API_KEY，请在后端 .env 配置后重启服务。",
        )


async def _await_result(value: Awaitable[Any] | Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _normalize_voice_for_speak(
    *,
    voice: str | None,
    tts_provider: str | None,
    tts_model: str | None,
) -> tuple[str | None, str, str | None]:
    """返回 (voice, 生效的 tts_provider, tts_model)。tts_model 仅百炼分支有值。"""
    eff = _effective_tts_provider(tts_provider)
    try:
        if eff in _BAILIAN_TTS or eff in _LOCAL_TTS:
            vn = normalize_optional_qwen_voice(voice)
            tm = sanitize_qwen_model(tts_model)
            return vn, eff, tm
        if eff == "elevenlabs":
            vn = str(voice).strip() if voice else None
            tm = str(tts_model).strip() if tts_model and str(tts_model).strip() else None
            return vn, eff, tm
        vn = normalize_optional_edge_voice(voice)
        # tts_model has no meaning for Edge TTS — silently drop it instead of
        # 400ing, so users can flip provider without manually clearing the field.
        return vn, eff, None
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


log = logging.getLogger(__name__)

_MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MB cap on /speak_audio mic upload size

router = APIRouter(prefix="/sessions", tags=["sessions"])


def _session_customizations(request: Request) -> dict[str, dict[str, str]]:
    custom = getattr(request.app.state, "session_customizations", None)
    if custom is None:
        custom = {}
        request.app.state.session_customizations = custom
    return custom


def _resolve_avatar_dir(settings: object, avatar_id: str) -> tuple[Path, Path]:
    avatars_root = Path(getattr(settings, "avatars_dir")).resolve()
    avatar_dir = (avatars_root / avatar_id).resolve()
    try:
        avatar_dir.relative_to(avatars_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="invalid avatar_id") from exc
    return avatars_root, avatar_dir


async def _wait_for_session_worker_ready(
    r: redis.Redis,
    session_id: str,
    *,
    max_wait_sec: float,
    poll_interval: float = 0.1,
) -> bool:
    deadline = time.monotonic() + max(0.0, max_wait_sec)
    while time.monotonic() < deadline:
        rec = await session_service.get_session(r, session_id)
        state = (rec or {}).get("state")
        if state in {"worker_ready", "ready", "speaking"}:
            return True
        if state == "error":
            raise HTTPException(status_code=503, detail="Session worker failed to initialize.")
        await asyncio.sleep(poll_interval)
    return False



@router.post("", response_model=CreateSessionResponse)
async def create_session(body: CreateSessionRequest, request: Request) -> CreateSessionResponse:
    r: redis.Redis = request.app.state.redis
    settings = request.app.state.settings
    _, avatar_dir = _resolve_avatar_dir(settings, body.avatar_id)
    if not avatar_dir.is_dir():
        raise HTTPException(status_code=404, detail="avatar not found")
    try:
        load_avatar_bundle(avatar_dir, strict=False)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"invalid avatar: {exc}") from exc
    # Avatar / model decoupling: every avatar bundle has a reference image, and
    # every supported model (mock / flashtalk / flashhead / musetalk / wav2lip)
    # can consume that reference image as its starting frame. The avatar's
    # manifest.model_type is now treated as a *suggestion* for the UI, not a
    # hard gate. If a chosen model genuinely needs assets that the avatar lacks
    # (e.g. wav2lip prepared frames), the failure surfaces downstream with a
    # clearer error than a generic 400 here.

    # Deployment guard: only allow models the upstream backend actually serves.
    from opentalking.providers.synthesis.availability import connected_model_ids

    available_models = await connected_model_ids(settings)
    if body.model not in available_models:
        raise HTTPException(
            status_code=400,
            detail=(
                f"model '{body.model}' is not yet supported on this deployment. "
                f"Currently available: {', '.join(available_models)}."
            ),
        )
    try:
        tts_provider = normalize_tts_provider(body.tts_provider, default=None)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    stt_provider = _effective_stt_provider(body.stt_provider, settings)
    _require_audio_provider_config(
        stt_provider=stt_provider,
        tts_provider=tts_provider,
        settings=settings,
    )
    # FLP / wav2lip config + preload were removed along with the digital-human pipeline.
    fasterliveportrait_config: dict[str, object] = {}
    tts_voice = (body.tts_voice or "").strip() or None
    tts_rate = _normalize_tts_rate(body.tts_rate)

    custom = _session_customizations(request).get(body.avatar_id, {})
    llm_system_prompt = (body.llm_system_prompt or "").strip() or custom.get("llm_system_prompt")
    custom_ref_image_path = custom.get("custom_ref_image_path")
    if custom_ref_image_path and not Path(custom_ref_image_path).exists():
        custom_ref_image_path = None

    sid = await session_service.create_session(
        r,
        avatar_id=body.avatar_id,
        model=body.model,
        tts_provider=tts_provider,
        stt_provider=stt_provider,
        tts_voice=tts_voice,
        tts_rate=tts_rate,
        llm_system_prompt=llm_system_prompt,
        custom_ref_image_path=custom_ref_image_path,
        wav2lip_postprocess_mode=body.wav2lip_postprocess_mode,
        fasterliveportrait_config=fasterliveportrait_config or None,
    )
    # Tag this request's logs (and the background init task spawned below — contextvars
    # propagate through `asyncio.create_task`) with the freshly minted session id.
    from apps.api.core.logging import set_session_id as _set_sid
    _set_sid(sid)
    # Single-process mode: WebRTC offer runs immediately after; wait until init task
    # has created the SessionRunner (avoids 404 "session not loaded").
    is_flashtalk = _is_flashtalk_compatible_model(body.model)
    runners = getattr(request.app.state, "session_runners", None)
    if runners is not None:
        settings = request.app.state.settings

        if is_flashtalk:
            from opentalking.runtime.task_consumer import slot_is_occupied
            if slot_is_occupied():
                # Slot busy: return immediately, client waits via SSE session.queued
                return CreateSessionResponse(session_id=sid, status="queued")
            else:
                # Slot free: wait for runner to be ready (fast path, ~1-2s)
                max_wait_sec = 30
                poll_interval = 0.1
                elapsed = 0.0
                while elapsed < max_wait_sec:
                    runner = runners.get(sid)
                    ready_event = getattr(runner, "ready_event", None) if runner is not None else None
                    if runner is not None and (ready_event is None or ready_event.is_set()):
                        break
                    await asyncio.sleep(poll_interval)
                    elapsed += poll_interval
                else:
                    raise HTTPException(status_code=503, detail="FlashTalk init timed out.")
                return CreateSessionResponse(session_id=sid, status="created")

        backend_name = ""
        try:
            from opentalking.providers.synthesis.backends import resolve_model_backend

            backend_name = resolve_model_backend(body.model, settings).backend
        except Exception:
            log.warning("Failed to resolve model backend for session wait policy: model=%s", body.model, exc_info=True)

        if body.model == "quicktalk" or (body.model == "musetalk" and backend_name == "local"):
            return CreateSessionResponse(session_id=sid, status="initializing")

        # Non-FlashTalk: wait synchronously until runner is ready (fast, local model).
        max_wait_sec = 90
        poll_interval = 0.025
        elapsed = 0.0
        while elapsed < max_wait_sec:
            runner = runners.get(sid)
            ready_event = getattr(runner, "ready_event", None) if runner is not None else None
            if runner is not None and (ready_event is None or ready_event.is_set()):
                break
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval
        else:
            raise HTTPException(
                status_code=503,
                detail="Session worker did not become ready in time.",
            )
    elif is_flashtalk:
        qs = await get_flashtalk_queue_status(r)
        if qs["slot_occupied"] or qs["queue_size"] > 0:
            return CreateSessionResponse(session_id=sid, status="queued")
        if await _wait_for_session_worker_ready(r, sid, max_wait_sec=3.0):
            return CreateSessionResponse(session_id=sid, status="created")
        return CreateSessionResponse(session_id=sid, status="queued")
    return CreateSessionResponse(session_id=sid, status="created")


@router.get("/{session_id}")
async def get_session(session_id: str, request: Request) -> dict[str, str]:
    r: redis.Redis = request.app.state.redis
    s = await session_service.get_session(r, session_id)
    if not s:
        raise HTTPException(status_code=404, detail="session not found")
    return s


@router.post("/{session_id}/start")
async def start_session(session_id: str, request: Request) -> dict[str, str]:
    """Optional hook: worker loads on create; this marks ready when client connects."""
    r: redis.Redis = request.app.state.redis
    s = await session_service.get_session(r, session_id)
    if not s:
        raise HTTPException(status_code=404, detail="session not found")
    await session_service.update_session_state(r, session_id, "ready")
    return {"session_id": session_id, "status": "ready"}


@router.post("/{session_id}/speak")
async def speak(session_id: str, body: SpeakRequest, request: Request) -> dict[str, str]:
    r: redis.Redis = request.app.state.redis
    s = await session_service.get_session(r, session_id)
    if not s:
        raise HTTPException(status_code=404, detail="session not found")
    voice, eff_prov, tm = _normalize_voice_for_speak(
        voice=body.voice,
        tts_provider=body.tts_provider,
        tts_model=body.tts_model,
    )
    await session_service.speak(
        r,
        session_id,
        body.text,
        voice=voice,
        tts_provider=eff_prov,
        tts_model=tm,
        tts_rate=body.tts_rate,
        tts_pitch=body.tts_pitch,
        raw=body.raw,
    )
    return {"session_id": session_id, "status": "queued"}


def _normalize_requested_stt_provider(value: str | None) -> str | None:
    try:
        return normalize_stt_provider(value, default=None)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


async def _transcribe_upload_path(upload_path: Path, *, stt_provider: str | None = None) -> str:
    """Uploaded audio file -> 16k WAV -> configured STT provider."""
    t_total0 = time.perf_counter()
    upload_sz = upload_path.stat().st_size
    requested_stt_provider = _normalize_requested_stt_provider(stt_provider)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)
    try:
        t_ff0 = time.perf_counter()
        await ensure_wav_16k_mono(upload_path, wav_path)
        ffmpeg_ms = (time.perf_counter() - t_ff0) * 1000.0
        text, stt_ms = await asyncio.to_thread(
            transcribe_wav_path_sync,
            wav_path,
            provider=requested_stt_provider,
        )
        total_ms = (time.perf_counter() - t_total0) * 1000.0
        log.info(
            "STT upload timing: provider=%s upload_bytes=%d ffmpeg_ms=%.0f stt_ms=%.0f total_ms=%.0f text_chars=%d",
            requested_stt_provider or "configured",
            upload_sz,
            ffmpeg_ms,
            stt_ms,
            total_ms,
            len(text.strip()),
        )
        return text
    finally:
        try:
            wav_path.unlink(missing_ok=True)
        except OSError:
            pass


@router.post("/{session_id}/transcribe")
async def transcribe(
    session_id: str,
    request: Request,
    file: UploadFile = File(...),
    stt_provider: str | None = Form(default=None),
) -> dict[str, str]:
    """上传短音频 → STT provider → 返回识别文本（不触发数字人播报）。"""
    r: redis.Redis = request.app.state.redis
    s = await session_service.get_session(r, session_id)
    if not s:
        raise HTTPException(status_code=404, detail="session not found")

    body = await file.read()
    if len(body) > _MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="audio too large (max 15MB)")
    if not body:
        raise HTTPException(status_code=400, detail="empty audio")

    suffix = Path(file.filename or "speech.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(body)
        upload_path = Path(tmp.name)

    try:
        text = await _transcribe_upload_path(upload_path, stt_provider=stt_provider)
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        log.exception("transcribe failed")
        raise HTTPException(status_code=502, detail=f"stt error: {e}") from e
    finally:
        try:
            upload_path.unlink(missing_ok=True)
        except OSError:
            pass

    return {"session_id": session_id, "text": text.strip()}


@router.post("/{session_id}/speak_audio")
async def speak_audio(
    session_id: str,
    request: Request,
    file: UploadFile = File(...),
    voice: str | None = Form(default=None),
    tts_provider: str | None = Form(default=None),
    tts_model: str | None = Form(default=None),
    tts_rate: str | None = Form(default=None),
    tts_pitch: str | None = Form(default=None),
    stt_provider: str | None = Form(default=None),
) -> dict[str, str]:
    """上传语音 → STT provider → 将识别文本送入与会话相同的 speak 流水线（LLM→TTS→FlashTalk）。"""
    r: redis.Redis = request.app.state.redis
    s = await session_service.get_session(r, session_id)
    if not s:
        raise HTTPException(status_code=404, detail="session not found")

    body = await file.read()
    if len(body) > _MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="audio too large (max 15MB)")
    if not body:
        raise HTTPException(status_code=400, detail="empty audio")

    suffix = Path(file.filename or "speech.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(body)
        upload_path = Path(tmp.name)

    try:
        text = await _transcribe_upload_path(upload_path, stt_provider=stt_provider)
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        log.exception("speak_audio stt failed")
        raise HTTPException(status_code=502, detail=f"stt error: {e}") from e
    finally:
        try:
            upload_path.unlink(missing_ok=True)
        except OSError:
            pass

    stripped = text.strip()
    if not stripped:
        raise HTTPException(status_code=400, detail="未能识别有效语音，请重试。")

    v, eff_prov, tm = _normalize_voice_for_speak(
        voice=voice,
        tts_provider=tts_provider,
        tts_model=tts_model,
    )
    await session_service.speak(
        r,
        session_id,
        stripped,
        voice=v,
        tts_provider=eff_prov,
        tts_model=tm,
        tts_rate=_normalize_tts_rate(tts_rate),
        tts_pitch=(tts_pitch or "").strip() or None,
    )
    return {"session_id": session_id, "status": "queued", "text": stripped}


@router.post("/{session_id}/interrupt")
async def interrupt(session_id: str, request: Request) -> dict[str, str]:
    r: redis.Redis = request.app.state.redis
    s = await session_service.get_session(r, session_id)
    if not s:
        raise HTTPException(status_code=404, detail="session not found")
    await session_service.interrupt(r, session_id)
    return {"session_id": session_id, "status": "interrupted"}


@router.delete("/{session_id}")
async def delete_session(session_id: str, request: Request) -> dict[str, str]:
    r: redis.Redis = request.app.state.redis
    s = await session_service.get_session(r, session_id)
    if not s:
        raise HTTPException(status_code=404, detail="session not found")
    await session_service.close_session(r, session_id)
    return {"session_id": session_id, "status": "closed"}


@router.post("/{session_id}/webrtc/offer")
async def webrtc_offer(
    session_id: str,
    body: WebRTCOfferRequest,
    request: Request,
) -> dict[str, str]:
    r: redis.Redis = request.app.state.redis
    s = await session_service.get_session(r, session_id)
    if not s:
        raise HTTPException(status_code=404, detail="session not found")
    runners = getattr(request.app.state, "session_runners", None)
    if runners is not None:
        runner = runners.get(session_id)
        if not runner:
            raise HTTPException(
                status_code=404,
                detail="session not loaded (worker not ready yet?)",
            )
        return await runner.handle_webrtc_offer(body.sdp, body.type)
    settings = request.app.state.settings
    try:
        ans = await forward_webrtc_offer(
            settings.worker_url,
            session_id,
            body.sdp,
            body.type,
        )
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"worker error: {e}") from e
    return ans
