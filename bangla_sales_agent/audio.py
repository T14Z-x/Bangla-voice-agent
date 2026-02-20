from __future__ import annotations

from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf


def record_wav(
    output_path: str,
    duration_sec: int = 5,
    sample_rate: int = 16000,
    channels: int = 1,
    pre_roll_ms: int = 200,
    post_roll_ms: int = 600,
    normalize_audio: bool = True,
) -> str:
    total_duration = duration_sec + (pre_roll_ms / 1000.0) + (post_roll_ms / 1000.0)
    frames = int(total_duration * sample_rate)
    recording = sd.rec(frames, samplerate=sample_rate, channels=channels, dtype="float32")
    sd.wait()

    if normalize_audio:
        peak = float(np.max(np.abs(recording))) if recording.size else 0.0
        if peak > 0:
            recording = 0.95 * (recording / peak)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, recording, sample_rate)
    return output_path
