from __future__ import annotations

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency fallback
    def load_dotenv() -> None:
        return None


@dataclass
class Settings:
    llm_provider: str
    openai_model: str
    ollama_model: str
    db_path: str
    whisper_model: str
    whisper_device: str
    whisper_compute_type: str
    whisper_beam_size: int
    whisper_vad_filter: bool
    whisper_condition_on_previous_text: bool
    audio_sample_rate_hz: int
    audio_channels: int
    audio_pre_roll_ms: int
    audio_post_roll_ms: int
    audio_normalize: bool
    edge_tts_voice: str
    max_history_turns: int


def _get_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name, str(default)).strip().lower()
    return raw in {"1", "true", "yes", "y", "on"}


def load_settings() -> Settings:
    load_dotenv()
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "ollama").strip().lower(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip(),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct").strip(),
        db_path=os.getenv("DB_PATH", "products.db").strip(),
        whisper_model=os.getenv("WHISPER_MODEL", "large-v3").strip(),
        whisper_device=os.getenv("WHISPER_DEVICE", "cpu").strip(),
        whisper_compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip(),
        whisper_beam_size=int(os.getenv("WHISPER_BEAM_SIZE", "5")),
        whisper_vad_filter=_get_bool_env("WHISPER_VAD_FILTER", True),
        whisper_condition_on_previous_text=_get_bool_env("WHISPER_CONDITION_ON_PREVIOUS_TEXT", False),
        audio_sample_rate_hz=int(os.getenv("AUDIO_SAMPLE_RATE_HZ", "16000")),
        audio_channels=int(os.getenv("AUDIO_CHANNELS", "1")),
        audio_pre_roll_ms=int(os.getenv("AUDIO_PRE_ROLL_MS", "200")),
        audio_post_roll_ms=int(os.getenv("AUDIO_POST_ROLL_MS", "600")),
        audio_normalize=_get_bool_env("AUDIO_NORMALIZE", True),
        edge_tts_voice=os.getenv("EDGE_TTS_VOICE", "bn-BD-NabanitaNeural").strip(),
        max_history_turns=int(os.getenv("MAX_HISTORY_TURNS", "6")),
    )
