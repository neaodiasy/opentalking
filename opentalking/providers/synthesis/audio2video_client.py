from __future__ import annotations

import inspect
import logging
from typing import Any, Protocol, runtime_checkable

import numpy as np

from opentalking.core.types.frames import AudioChunk, VideoFrameData

logger = logging.getLogger(__name__)


def make_audio_chunk(audio_pcm: np.ndarray, *, sample_rate: int = 16000) -> AudioChunk:
    """Build an AudioChunk from int16 PCM and derive duration from sample count."""
    pcm = np.asarray(audio_pcm, dtype=np.int16).reshape(-1)
    duration_ms = 0.0
    if sample_rate > 0:
        duration_ms = 1000.0 * float(pcm.size) / float(sample_rate)
    return AudioChunk(data=pcm, sample_rate=int(sample_rate), duration_ms=duration_ms)


@runtime_checkable
class Audio2VideoClient(Protocol):
    """Common realtime audio-to-video client contract.

    After the digital-human pipeline was removed only the mock synthesis provider
    plus this protocol survive. The previous `LocalAudio2VideoClient` (wrapped
    in-process wav2lip/quicktalk/musetalk model adapters) was deleted along with
    those adapters; only the `OmniRTAudio2VideoClient` adapter — used to wrap
    `MockFlashTalkClient` so the existing FlashTalkRunner orchestration runs
    unchanged — remains.
    """

    frame_num: int
    motion_frames_num: int
    slice_len: int
    fps: int
    height: int
    width: int
    sample_rate: int
    audio_chunk_samples: int

    async def connect(self) -> None: ...
    async def init_session(self, **kwargs: Any) -> dict[str, Any]: ...
    async def prewarm(self) -> dict[str, Any]: ...
    async def generate(self, audio_pcm: np.ndarray) -> list[VideoFrameData]: ...
    async def close(self, send_close_msg: bool = True) -> None: ...


class OmniRTAudio2VideoClient:
    """Audio2VideoClient adapter wrapping any FlashTalk-protocol WS client.

    Despite the historical name, this no longer talks to OmniRT — the only
    `ws_client` ever passed in now is `MockFlashTalkClient`. Renaming is a
    follow-up cleanup task.
    """

    def __init__(self, ws_client: Any) -> None:
        self._ws_client = ws_client
        self._sync_attrs()

    def _sync_attrs(self) -> None:
        self.frame_num = int(getattr(self._ws_client, "frame_num", 0) or 0)
        self.motion_frames_num = int(getattr(self._ws_client, "motion_frames_num", 0) or 0)
        self.slice_len = int(getattr(self._ws_client, "slice_len", 0) or 0)
        self.fps = int(getattr(self._ws_client, "fps", 25) or 25)
        self.height = int(getattr(self._ws_client, "height", 0) or 0)
        self.width = int(getattr(self._ws_client, "width", 0) or 0)
        self.sample_rate = int(getattr(self._ws_client, "sample_rate", 16000) or 16000)
        self.audio_chunk_samples = int(getattr(self._ws_client, "audio_chunk_samples", 0) or 0)

    async def init_session(self, **kwargs: Any) -> dict[str, Any]:
        kwargs.pop("avatar_path", None)
        init_session = getattr(self._ws_client, "init_session")
        response = await init_session(**kwargs)
        self._sync_attrs()
        return dict(response or {})

    async def connect(self) -> None:
        connect = getattr(self._ws_client, "connect", None)
        if not callable(connect):
            return
        response = connect()
        if inspect.isawaitable(response):
            await response
        self._sync_attrs()

    async def prewarm(self) -> dict[str, Any]:
        prewarm = getattr(self._ws_client, "prewarm", None)
        if not callable(prewarm):
            return {"type": "prewarm_skipped", "reason": "unsupported"}
        response = prewarm()
        if inspect.isawaitable(response):
            response = await response
        self._sync_attrs()
        return dict(response or {})

    async def generate(self, audio_pcm: np.ndarray) -> list[VideoFrameData]:
        frames = await self._ws_client.generate(audio_pcm)
        return list(frames or [])

    async def close(self, send_close_msg: bool = True) -> None:
        close = getattr(self._ws_client, "close", None)
        if not callable(close):
            return
        response = close(send_close_msg=send_close_msg)
        if inspect.isawaitable(response):
            await response
        self._sync_attrs()
