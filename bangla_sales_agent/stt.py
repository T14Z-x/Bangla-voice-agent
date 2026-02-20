from __future__ import annotations

import os
from pathlib import Path

from bangla_sales_agent.config import Settings


class WhisperSTT:
    def __init__(
        self,
        model_name: str = "large-v3",
        device: str = "cpu",
        compute_type: str = "int8",
        beam_size: int = 5,
        vad_filter: bool = True,
        condition_on_previous_text: bool = False,
    ) -> None:
        from faster_whisper import WhisperModel

        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self.condition_on_previous_text = condition_on_previous_text
        cache_dir = os.getenv("WHISPER_DOWNLOAD_DIR", ".cache/whisper").strip()
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        self.model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            download_root=cache_dir,
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> "WhisperSTT":
        return cls(
            model_name=settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            beam_size=settings.whisper_beam_size,
            vad_filter=settings.whisper_vad_filter,
            condition_on_previous_text=settings.whisper_condition_on_previous_text,
        )

    def transcribe(self, audio_path: str) -> str:
        segments, _info = self.model.transcribe(
            audio_path,
            language="bn",
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
            condition_on_previous_text=self.condition_on_previous_text,
        )
        text_parts = [segment.text.strip() for segment in segments if segment.text.strip()]
        return " ".join(text_parts).strip()
