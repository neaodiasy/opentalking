"""Settings.

Single source of truth for runtime configuration. Loaded in order:

    init → env > .env > legacy-env > legacy-.env > yaml file > file_secret

After the digital-human pipeline was deleted the field list collapsed from ~125
fields to ~55: every ``flashtalk_*`` / ``flashhead_*`` / ``musetalk_*`` /
``wav2lip_*`` / ``omnirt_*`` field whose backend was removed is gone, leaving
the surviving categories below.

A finer per-domain split (`config/{system,llm,stt,tts,...}.py`) — modelled on
the upstream Open-LLM-VTuber `config_manager/` shape — is the planned next step
once the fields stabilise.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# YAML config file → settings field name flattening
# ---------------------------------------------------------------------------

_SECTION_MAP: dict[str, dict[str, str]] = {
    "api": {"host": "api_host", "port": "api_port", "cors_origins": "cors_origins"},
    "infrastructure": {
        "redis_url": "redis_url",
        "avatars_dir": "avatars_dir",
        "models_dir": "models_dir",
        "worker_url": "worker_url",
    },
    "llm": {
        "provider": "llm_provider",
        "base_url": "llm_base_url",
        "api_key": "llm_api_key",
        "model": "llm_model",
        "system_prompt": "llm_system_prompt",
    },
    "tts": {
        "default_provider": "tts_default_provider",
        "enabled_providers": "tts_enabled_providers",
        "provider": "tts_provider",
        "model": "tts_model",
        "api_key": "tts_api_key",
        "voice": "tts_voice",
        "sample_rate": "tts_sample_rate",
        "streaming_decode": "tts_streaming_decode",
        "elevenlabs_api_key": "tts_elevenlabs_api_key",
        "elevenlabs_base_url": "tts_elevenlabs_base_url",
        "elevenlabs_model_id": "tts_elevenlabs_model_id",
        "elevenlabs_voice_id": "tts_elevenlabs_voice_id",
        "elevenlabs_output_format": "tts_elevenlabs_output_format",
        "dashscope_model": "tts_dashscope_model",
        "dashscope_api_key": "tts_dashscope_api_key",
        "dashscope_voice": "tts_dashscope_voice",
        "dashscope_service_url": "tts_dashscope_service_url",
        "cosyvoice_model": "tts_cosyvoice_model",
        "cosyvoice_service_url": "tts_cosyvoice_service_url",
        "sambert_model": "tts_sambert_model",
        "edge_voice": "tts_edge_voice",
        "edge_rate": "tts_edge_rate",
        "local_cosyvoice_model": "tts_local_cosyvoice_model",
        "local_cosyvoice_model_dir": "tts_local_cosyvoice_model_dir",
        "local_cosyvoice_runtime_dir": "tts_local_cosyvoice_runtime_dir",
        "local_cosyvoice_service_url": "tts_local_cosyvoice_service_url",
        "local_cosyvoice_service_urls": "tts_local_cosyvoice_service_urls",
        "local_cosyvoice_device": "tts_local_cosyvoice_device",
    },
    "stt": {
        "default_provider": "stt_default_provider",
        "enabled_providers": "stt_enabled_providers",
        "provider": "stt_provider",
        "model": "stt_model",
        "api_key": "stt_api_key",
        "device": "stt_device",
        "sensevoice_model": "stt_sensevoice_model",
        "sensevoice_model_dir": "stt_sensevoice_model_dir",
        "sensevoice_device": "stt_sensevoice_device",
        "dashscope_model": "stt_dashscope_model",
        "dashscope_api_key": "stt_dashscope_api_key",
        "openrouter_model": "stt_openrouter_model",
        "openrouter_api_key": "stt_openrouter_api_key",
        "openrouter_base_url": "stt_openrouter_base_url",
    },
    "model": {"torch_device": "torch_device", "default_model": "default_model"},
}


def _flatten_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    if not raw:
        return {}
    flattened: dict[str, Any] = {}
    for key, value in raw.items():
        if key == "models":
            flattened[key] = value
            continue
        if key in _SECTION_MAP and isinstance(value, dict):
            for inner_key, inner_value in value.items():
                mapped = _SECTION_MAP[key].get(inner_key)
                if mapped:
                    flattened[mapped] = inner_value
            continue
        flattened[key] = value
    return flattened


def _load_yaml_source() -> dict[str, Any]:
    config_file = (
        os.environ.get("OPENTALKING_CONFIG_FILE")
        or os.environ.get("CONFIG_FILE")
        or "./configs/default.yaml"
    )
    path = Path(config_file).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.is_file():
        return {}
    return _flatten_config(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


# ---------------------------------------------------------------------------
# Legacy unprefixed env vars still recognised
# ---------------------------------------------------------------------------

def _legacy_env_mapping() -> dict[str, str]:
    """Bare env-var names some deployments use without the ``OPENTALKING_`` prefix.

    After the digital-human pipeline removal nearly all legacy aliases were dropped;
    the few left below cover settings the operator most often pokes by short name.
    """
    return {
        "FFMPEG_BIN": "ffmpeg_bin",
        "SQLITE_PATH": "sqlite_path",
    }


def _load_legacy_dotenv_source() -> dict[str, Any]:
    values = dotenv_values(".env")
    mapping = _legacy_env_mapping()
    return {
        target: value
        for name, target in mapping.items()
        if (value := values.get(name)) not in (None, "")
    }


def _load_legacy_env_source() -> dict[str, Any]:
    mapping = _legacy_env_mapping()
    return {target: os.environ[name] for name, target in mapping.items() if name in os.environ}


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="OPENTALKING_",
        env_file=".env",
        extra="ignore",
    )

    # --- general
    log_level: str = "INFO"
    config_file: str = Field(default="./configs/default.yaml")
    models: dict[str, Any] = Field(default_factory=dict)

    # --- API server
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str | list[str] = "*"

    # --- infra / paths
    redis_url: str = "redis://localhost:6379/0"
    avatars_dir: str = "./examples/avatars"
    models_dir: str = "./models"
    worker_url: str = "http://127.0.0.1:9001"
    sqlite_path: str = Field(default="./data/opentalking.sqlite3")
    public_base_url: str = ""
    ffmpeg_bin: str = "ffmpeg"

    # --- LLM (worker → brain)
    llm_provider: str = "openai_compatible"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "qwen-turbo"
    llm_system_prompt: str = "You are a friendly digital human assistant."

    # --- TTS
    tts_default_provider: str = Field(default="")
    tts_enabled_providers: str = Field(default="")
    tts_provider: str = Field(default="edge")
    tts_model: str = ""
    tts_api_key: str = ""
    tts_voice: str = "zh-CN-XiaoxiaoNeural"
    tts_sample_rate: int = 16000
    tts_streaming_decode: bool = True
    tts_dashscope_model: str = "qwen3-tts-flash-realtime"
    tts_dashscope_api_key: str = ""
    tts_dashscope_voice: str = "Cherry"
    tts_dashscope_service_url: str = "wss://dashscope.aliyuncs.com/api-ws/v1/realtime"
    tts_cosyvoice_model: str = "cosyvoice-v3-flash"
    tts_cosyvoice_service_url: str = ""
    tts_sambert_model: str = "sambert-zhichu-v1"
    tts_edge_voice: str = "zh-CN-XiaoxiaoNeural"
    tts_edge_rate: str = ""
    tts_local_cosyvoice_model: str = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"
    tts_local_cosyvoice_model_dir: str = ""
    tts_local_cosyvoice_runtime_dir: str = ""
    tts_local_cosyvoice_service_url: str = ""
    tts_local_cosyvoice_service_urls: str = ""
    tts_local_cosyvoice_device: str = "auto"
    tts_elevenlabs_api_key: str = ""
    tts_elevenlabs_base_url: str = "https://api.elevenlabs.io"
    tts_elevenlabs_model_id: str = "eleven_flash_v2_5"
    tts_elevenlabs_voice_id: str = ""
    tts_elevenlabs_output_format: str = "mp3_22050_32"

    # --- STT
    stt_default_provider: str = ""
    stt_enabled_providers: str = ""
    stt_provider: str = "dashscope"
    stt_model: str = "paraformer-realtime-v2"
    stt_api_key: str = ""
    stt_device: str = "auto"
    stt_sensevoice_model: str = "iic/SenseVoiceSmall"
    stt_sensevoice_model_dir: str = ""
    stt_sensevoice_device: str = "auto"
    stt_dashscope_model: str = "paraformer-realtime-v2"
    stt_dashscope_api_key: str = ""
    stt_openrouter_model: str = "openai/gpt-audio-mini"
    stt_openrouter_api_key: str = ""
    stt_openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # --- runtime / device
    torch_device: str = "cpu"
    default_fps: int = 25
    default_model: str = ""

    # --- FlashTalk slot scheduler (single in-process render slot — kept even
    # after the FlashTalk backend itself was removed because the mock pipeline
    # still uses the same lock/queue to serialise sessions).
    flashtalk_max_queue_size: int = 3
    flashtalk_slot_timeout_sec: int = 3600
    flashtalk_max_session_sec: int = 600

    # --- TTS opener pre-buffer tuning (consumed by the speak pipeline; not
    # FlashTalk-specific despite the legacy field-name prefix).
    flashtalk_tts_opener_enable: bool = False
    flashtalk_tts_opener_preload: bool = False
    flashtalk_tts_opener_min_fill_ratio: float = 0.78
    flashtalk_tts_opener_pad_to_chunk: bool = True
    flashtalk_tts_opener_max_history: int = 2
    flashtalk_tts_boundary_fade_ms: float = 18.0
    flashtalk_tts_coalesce_min_chars: int = 6
    flashtalk_tts_coalesce_max_chars: int = 80
    flashtalk_tts_tail_fade_ms: float = 80.0
    flashtalk_tts_trailing_silence_ms: float = 320.0
    flashtalk_prebuffer_chunks: int = 1
    flashtalk_jpeg_quality: int = 55

    benchmark_timing: bool = False

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _load_legacy_env_source,
            _load_legacy_dotenv_source,
            _load_yaml_source,
            file_secret_settings,
        )

    # --- derived / helpers
    @property
    def cors_origin_list(self) -> list[str]:
        if isinstance(self.cors_origins, list):
            origins = [str(origin).strip() for origin in self.cors_origins if str(origin).strip()]
            return origins or ["*"]
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def normalized_tts_provider(self) -> str:
        from opentalking.providers.tts.providers import normalize_tts_provider

        try:
            provider = normalize_tts_provider(self.tts_provider, default="edge")
        except ValueError:
            return "auto"
        return provider or "edge"

    @property
    def normalized_tts_default_provider(self) -> str:
        from opentalking.providers.tts.providers import normalize_tts_provider

        raw = self.tts_default_provider or self.tts_provider
        try:
            provider = normalize_tts_provider(raw, default="edge")
        except ValueError:
            return "auto"
        return provider or "edge"

    @property
    def normalized_stt_provider(self) -> str:
        from opentalking.providers.stt.factory import normalize_stt_provider

        try:
            provider = normalize_stt_provider(self.stt_provider, default="dashscope")
        except ValueError:
            return "dashscope"
        return provider or "dashscope"

    @property
    def normalized_stt_default_provider(self) -> str:
        from opentalking.providers.stt.factory import normalize_stt_provider

        raw = self.stt_default_provider or self.stt_provider
        try:
            provider = normalize_stt_provider(raw, default="dashscope")
        except ValueError:
            return "dashscope"
        return provider or "dashscope"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
