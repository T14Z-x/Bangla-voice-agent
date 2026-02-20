from __future__ import annotations

import asyncio
import os
import subprocess
import tempfile


class BanglaTTS:
    def __init__(self, voice: str = "bn-BD-NabanitaNeural") -> None:
        self.voice = voice

    async def _synthesize(self, text: str, out_path: str) -> None:
        import edge_tts

        communicator = edge_tts.Communicate(text=text, voice=self.voice)
        await communicator.save(out_path)

    def synthesize_to_file(self, text: str, out_path: str) -> None:
        asyncio.run(self._synthesize(text, out_path))

    def synthesize_bytes(self, text: str) -> bytes:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            output_path = tmp.name
        try:
            self.synthesize_to_file(text, output_path)
            with open(output_path, "rb") as file:
                return file.read()
        finally:
            if os.path.exists(output_path):
                os.remove(output_path)

    def speak(self, text: str) -> None:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            output_path = tmp.name
        try:
            self.synthesize_to_file(text, output_path)
            subprocess.run(["afplay", output_path], check=False)
        finally:
            if os.path.exists(output_path):
                os.remove(output_path)
