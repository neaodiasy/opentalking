"""OpenRouter speech-to-text adapter.

OpenRouter exposes audio-input models (e.g. Qwen3-ASR-Flash) through the
OpenAI-compatible ``/chat/completions`` endpoint: the audio is sent as a
base64-encoded ``input_audio`` content part and the transcript comes back as
the assistant message text. This adapter buffers an utterance to a 16 kHz mono
WAV, posts it, and returns the recognized text.
"""

from __future__ import annotations

import base64
import logging
import queue
import re
import time
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger(__name__)

# Keep the instruction minimal: anything the model could "parrot" back (e.g. the
# words "speech-recognition engine") shows up as a hallucinated transcript on silence.
# Japanese-only product: always output Japanese, translating other languages, so the
# transcript stays Japanese (keeps the UI consistent and lets JP keyword routing work).
_SYSTEM_PROMPT = (
    "音声を文字にしてください。出力は必ず日本語のみ。"
    "話者が他の言語を話していても、自然な日本語に翻訳して出力する。"
    "文字起こし以外は何も出力しない(説明・注釈・引用符・前置きは禁止)。"
    "発話があれば、多少不明瞭でも・フィラー(えっと/あの/その)交じりでも・短くても、"
    "聞き取れた範囲をそのまま書き起こす。少し聞き取りにくいだけで空にしない。"
    "空文字を返すのは『完全な無音・雑音・息だけで、人の発話が一切含まれない』場合に限る。"
    "無音に対して『はい』『こんにちは』などの語を推測で作り出してはいけないが、"
    "実際に話している音声を聞き取れないからといって捨ててもいけない。"
)
_TRANSCRIBE_PROMPT = (
    "この音声を日本語のテキストにしてください。日本語のテキストのみ出力。"
    "話している声が入っていれば、フィラー交じり・不明瞭でも聞き取れた範囲を書き起こす。"
    "完全な無音・雑音だけの時に限り、何も書かず空のままにする。"
)

# Heuristic to catch chat-style refusals some audio models emit instead of a
# transcript (e.g. "I'm sorry, but I can't transcribe audio..."). Such text must
# never be forwarded to the LLM as if it were the user's utterance.
_REFUSAL_RE = re.compile(
    r"(can'?t|cannot|can’t|unable to|not able to|申し訳|できません)"
    r".{0,40}"
    r"(transcrib|audio|hear|listen|音声|聞き|文字起こし)",
    re.IGNORECASE | re.DOTALL,
)

# Canned phrases models hallucinate from silence/echo — parroted ASR system prompt,
# boilerplate English, or stock Japanese filler (Whisper-style "weather"/"thanks for
# watching" hallucinations). Never a real BPO-consultation utterance.
_HALLUCINATION_RE = re.compile(
    r"(speech[- ]?recognition|automatic speech|not a chat assistant|language model|"
    r"as an ai|i'?m an ai|thank you for watching|please subscribe|no intelligible|"
    r"天気が(?:良|い|よ)|いい天気|ご視聴ありがとう|チャンネル登録|"
    r"おやすみなさい|バイバイ|また明日|"
    # The model sometimes parrots its own ASR instructions, or emits stock filler:
    r"明瞭な発話|空文字|文字起こし|音声を文字|翻訳して出力|前置きは禁止|"
    r"日本語のみ|日本語を話すことができ|字幕)",
    re.IGNORECASE,
)
# Require kana (hiragana/katakana), not just kanji: real Japanese utterances almost
# always contain kana, while Chinese / English hallucinations do not.
_JP_CHAR_RE = re.compile(r"[぀-ヿ]")


def _looks_like_refusal(text: str) -> bool:
    return bool(_REFUSAL_RE.search(text))


# Some models (e.g. gemini) insert spaces between Japanese tokens. Japanese has no
# spaces, so collapse whitespace that sits between two Japanese characters.
_JP_SPACE_RE = re.compile(r"(?<=[぀-ヿ一-鿿、。「」『』])\s+(?=[぀-ヿ一-鿿、。「」『』])")


def _strip_jp_spaces(text: str) -> str:
    return _JP_SPACE_RE.sub("", text or "")


def _is_garbage_transcript(text: str) -> bool:
    """Drop refusals, parroted system text, and non-Japanese hallucinations so they
    are never forwarded to the LLM as the user's utterance (Japanese-only product)."""
    t = (text or "").strip()
    if not t:
        return True
    if _looks_like_refusal(t) or _HALLUCINATION_RE.search(t):
        return True
    # No Japanese characters at all → silence/echo transcribed as English.
    if not _JP_CHAR_RE.search(t):
        return True
    return False


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [part.get("text", "") for part in content if isinstance(part, dict)]
        return "".join(parts).strip()
    return ""


class OpenRouterSTTAdapter:
    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        hotword_hint: str = "",
    ) -> None:
        self.model = model.strip()
        self.api_key = api_key.strip()
        self.base_url = (base_url or "https://openrouter.ai/api/v1").strip().rstrip("/")
        # 固有名詞バイアス（aria/インフォデリバー/COMITX 等）。空なら無効。
        self.hotword_hint = (hotword_hint or "").strip()

    def transcribe_wav(self, wav_path: str | Path) -> tuple[str, float]:
        if not self.api_key:
            raise RuntimeError(
                "OpenRouter STT requires OPENTALKING_STT_OPENROUTER_API_KEY in the backend .env."
            )
        audio_b64 = base64.b64encode(Path(wav_path).read_bytes()).decode("ascii")
        # ホットワードヒントはシステム側に足す（音声の直前テキストに混ざって書き起こされるのを避ける）。
        system_content = _SYSTEM_PROMPT
        if self.hotword_hint:
            system_content = f"{_SYSTEM_PROMPT}{self.hotword_hint}"
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system_content},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _TRANSCRIBE_PROMPT},
                        {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
                    ],
                },
            ],
        }
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        url = f"{self.base_url}/chat/completions"
        timeout = httpx.Timeout(connect=30.0, read=120.0, write=60.0, pool=30.0)

        t0 = time.perf_counter()
        with httpx.Client(timeout=timeout) as client:
            response = client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        choices = data.get("choices") or []
        raw = _message_text(choices[0].get("message", {})) if choices else ""
        text = _strip_jp_spaces(raw)
        if _is_garbage_transcript(text):
            # Refusal / parroted prompt / non-Japanese hallucination — drop it so it is
            # never forwarded to the LLM as the user's utterance.
            if raw.strip():
                # Distinguish "model returned empty" from "filter killed a non-empty result"
                # — the difference matters when debugging dropped utterances.
                log.info("OpenRouter STT filtered non-empty output: %r", raw.strip()[:120])
            text = ""
        elif not text.strip():
            log.info("OpenRouter STT returned empty (model produced no text)")
        return text, elapsed_ms

    def transcribe_pcm_queue(
        self,
        chunk_queue: "queue.Queue[bytes | None]",
        *,
        sample_rate: int = 16000,
    ) -> tuple[str, float]:
        import tempfile

        from opentalking.providers.stt.factory import _write_pcm_queue_to_wav

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = Path(tmp.name)
        try:
            _write_pcm_queue_to_wav(chunk_queue, wav_path, sample_rate=sample_rate)
            return self.transcribe_wav(wav_path)
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass
