from __future__ import annotations

import argparse
import os
import tempfile

from bangla_sales_agent.agent import SalesAgent
from bangla_sales_agent.config import load_settings
from bangla_sales_agent.db import init_database, seed_demo_products


def run_text_mode(agent: SalesAgent) -> None:
    print("Text demo চালু হয়েছে। বের হতে `exit` লিখুন।")
    while True:
        user_text = input("Customer: ").strip()
        if user_text.lower() in {"exit", "quit", "q"}:
            break
        answer = agent.respond(user_text)
        print(f"Agent: {answer}")


def run_voice_mode(agent: SalesAgent, duration: int, no_tts: bool) -> None:
    from bangla_sales_agent.audio import record_wav
    from bangla_sales_agent.stt import WhisperSTT
    from bangla_sales_agent.tts import BanglaTTS

    stt = WhisperSTT.from_settings(agent.settings)
    tts = None if no_tts else BanglaTTS(voice=agent.settings.edge_tts_voice)

    print("Voice demo চালু হয়েছে। রেকর্ড শুরু করতে Enter চাপুন, বের হতে `q` দিন।")
    while True:
        command = input(">> ").strip().lower()
        if command in {"q", "quit", "exit"}:
            break

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            audio_path = tmp.name

        try:
            print(f"রেকর্ড হচ্ছে... {duration} সেকেন্ড")
            record_wav(
                audio_path,
                duration_sec=duration,
                sample_rate=agent.settings.audio_sample_rate_hz,
                channels=agent.settings.audio_channels,
                pre_roll_ms=agent.settings.audio_pre_roll_ms,
                post_roll_ms=agent.settings.audio_post_roll_ms,
                normalize_audio=agent.settings.audio_normalize,
            )
            transcript = stt.transcribe(audio_path)
            if not transcript:
                print("Customer: [কিছু বোঝা যায়নি]")
                continue
            print(f"Customer: {transcript}")
            answer = agent.respond(transcript)
            print(f"Agent: {answer}")
            if tts is not None:
                tts.speak(answer)
        finally:
            if os.path.exists(audio_path):
                os.remove(audio_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bangla AI Sales Call Agent (Prototype)")
    parser.add_argument("--mode", choices=["text", "voice"], default="text")
    parser.add_argument("--duration", type=int, default=5, help="voice record length in seconds")
    parser.add_argument("--no-tts", action="store_true", help="disable voice playback")
    args = parser.parse_args()

    settings = load_settings()
    init_database(settings.db_path)
    seed_demo_products(settings.db_path)

    agent = SalesAgent(settings)
    if agent.llm is None:
        print("Warning: LLM unavailable, running in deterministic fallback mode.")
    if args.mode == "voice":
        run_voice_mode(agent, duration=args.duration, no_tts=args.no_tts)
        return
    run_text_mode(agent)


if __name__ == "__main__":
    main()
