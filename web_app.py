from __future__ import annotations

import subprocess
import tempfile
import time
from typing import Any

import streamlit as st

from bangla_sales_agent.agent import SalesAgent
from bangla_sales_agent.audio import record_wav
from bangla_sales_agent.config import Settings, load_settings
from bangla_sales_agent.db import init_database, list_products, seed_demo_products
from bangla_sales_agent.stt import WhisperSTT
from bangla_sales_agent.tts import BanglaTTS

WELCOME_TEXT = "আসসালামু আলাইকুম। আমি আপনার AI সেলস সহকারী। কোন পণ্যের দাম বা স্টক জানতে চান?"


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
            :root {
                --app-bg-1: #eef6ff;
                --app-bg-2: #f8fbff;
                --panel-bg: #ffffff;
                --panel-border: #dbe6f3;
                --text-color: #0f172a;
                --muted-color: #334155;
                --accent: #0a7f6f;
            }

            @media (prefers-color-scheme: dark) {
                :root {
                    --app-bg-1: #0b1220;
                    --app-bg-2: #111b30;
                    --panel-bg: #17243a;
                    --panel-border: #2b3b56;
                    --text-color: #e5edf8;
                    --muted-color: #c5d0e2;
                    --accent: #3cc2a4;
                }
            }

            [data-testid="stAppViewContainer"] {
                background: radial-gradient(1200px 420px at 0% 0%, var(--app-bg-1) 0%, var(--app-bg-2) 45%, var(--app-bg-2) 100%);
            }

            html, body, [class*="css"], p, h1, h2, h3, h4, h5, h6, label, span, div {
                font-family: "Noto Sans Bengali", "Hind Siliguri", "Anek Bangla", sans-serif;
                color: var(--text-color);
            }

            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #111827 0%, #1f2937 100%);
            }

            [data-testid="stSidebar"] * {
                color: #e5e7eb !important;
            }

            [data-testid="stSidebar"] [data-testid="stDataFrame"] * {
                color: #111827 !important;
            }

            [data-testid="stSidebar"] [data-testid="stDataFrame"] {
                background: #f8fafc !important;
                border: 1px solid #d1d5db !important;
                border-radius: 10px !important;
            }

            [data-testid="stChatMessage"] {
                background: color-mix(in srgb, var(--panel-bg) 90%, #8cb4ff 10%);
                border: 1px solid var(--panel-border);
                border-radius: 12px;
                padding: 8px 12px;
                margin-bottom: 8px;
            }

            [data-testid="stChatMessage"] p,
            [data-testid="stChatMessage"] span,
            [data-testid="stChatMessage"] div {
                color: var(--text-color) !important;
            }

            [data-testid="stChatInput"] {
                border-top: 1px solid var(--panel-border);
                background: color-mix(in srgb, var(--panel-bg) 88%, #7aa2e3 12%);
            }

            [data-testid="stChatInput"] input,
            [data-testid="stChatInput"] textarea,
            [data-testid="stTextInput"] input,
            [data-testid="stTextArea"] textarea {
                color: var(--text-color) !important;
                background: transparent !important;
            }

            [data-testid="stChatInput"] input::placeholder,
            [data-testid="stChatInput"] textarea::placeholder {
                color: color-mix(in srgb, var(--text-color) 65%, #9ca3af 35%) !important;
            }

            [data-testid="stAudioInput"] {
                background: color-mix(in srgb, var(--panel-bg) 92%, #7aa2e3 8%);
                border: 1px solid var(--panel-border);
                border-radius: 12px;
                padding: 8px;
            }

            .agent-card {
                background: var(--panel-bg);
                border: 1px solid var(--panel-border);
                border-radius: 14px;
                padding: 14px 16px;
                margin: 8px 0 16px 0;
                color: var(--muted-color);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _new_agent(settings: Settings) -> SalesAgent:
    init_database(settings.db_path)
    seed_demo_products(settings.db_path)
    return SalesAgent(settings)


def _reset_conversation() -> None:
    st.session_state.messages = [{"role": "assistant", "content": WELCOME_TEXT}]


def _rebuild_agent() -> None:
    st.session_state.agent = _new_agent(st.session_state.settings)
    _reset_conversation()
    st.session_state.last_debug = None


def _available_ollama_models() -> list[str]:
    try:
        proc = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return []

    if proc.returncode != 0:
        return []

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return []

    if lines[0].lower().startswith("name"):
        lines = lines[1:]

    models: list[str] = []
    for line in lines:
        model_name = line.split()[0]
        if model_name not in models:
            models.append(model_name)
    return models


def _init_session() -> None:
    if "settings" in st.session_state:
        return

    settings = load_settings()
    st.session_state.settings = settings
    st.session_state.agent = _new_agent(settings)
    st.session_state.messages: list[dict[str, Any]] = [{"role": "assistant", "content": WELCOME_TEXT}]
    st.session_state.tts = BanglaTTS(voice=settings.edge_tts_voice)
    st.session_state.stt = None
    st.session_state.ollama_model_ui = settings.ollama_model
    st.session_state.last_debug = None


def _ensure_stt_loaded() -> bool:
    if st.session_state.stt is not None:
        return True
    settings: Settings = st.session_state.settings
    started = time.perf_counter()
    with st.spinner(
        f"Loading Whisper model `{settings.whisper_model}`... first time may take several minutes while downloading."
    ):
        try:
            st.session_state.stt = WhisperSTT.from_settings(settings)
        except Exception as exc:
            st.error(f"Whisper load failed: {exc}")
            st.info("Try `small` or `large-v3-turbo` for faster startup.")
            return False
    took = int(time.perf_counter() - started)
    st.success(f"Whisper ready in {took}s")
    return True


def _render_sidebar(settings: Settings) -> None:
    with st.sidebar:
        st.header("Demo Controls")
        st.caption("Bangla AI Sales Agent")

        st.write(f"LLM Provider: `{settings.llm_provider}`")
        if settings.llm_provider == "ollama":
            models = _available_ollama_models()
            if settings.ollama_model not in models:
                models = [settings.ollama_model] + models

            selected = st.selectbox("Ollama Model", options=models, key="ollama_model_ui")
            st.write(f"Model: `{selected}`")
            if selected != settings.ollama_model:
                st.session_state.settings.ollama_model = selected
                _rebuild_agent()
                st.success(f"Switched to `{selected}`")
                st.rerun()
        else:
            st.write(f"Model: `{settings.openai_model}`")

        whisper_options = ["small", "base", "medium", "large-v3-turbo", "large-v3"]
        if settings.whisper_model not in whisper_options:
            whisper_options = [settings.whisper_model] + whisper_options
        selected_whisper = st.selectbox(
            "Whisper Model",
            options=whisper_options,
            index=whisper_options.index(settings.whisper_model),
        )
        if selected_whisper != settings.whisper_model:
            st.session_state.settings.whisper_model = selected_whisper
            st.session_state.stt = None
            st.success(f"Whisper switched to `{selected_whisper}`")
            st.rerun()
        st.write(f"Whisper: `{selected_whisper}`")
        if selected_whisper == "large-v3" and settings.whisper_device == "cpu":
            st.warning("`large-v3` on CPU can take long on first load. Use `large-v3-turbo` or `small` for faster demo.")
            if st.button("Switch To large-v3-turbo"):
                st.session_state.settings.whisper_model = "large-v3-turbo"
                st.session_state.stt = None
                st.rerun()

        if st.button("New Conversation"):
            _rebuild_agent()
            st.rerun()

        st.divider()
        st.subheader("Demo Products")
        products = list_products(settings.db_path)
        st.dataframe(products, use_container_width=True, hide_index=True)


def _render_messages() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if "audio_bytes" in message:
                try:
                    st.audio(message["audio_bytes"], format="audio/mp3", autoplay=True)
                except TypeError:
                    st.audio(message["audio_bytes"], format="audio/mp3")


def _assistant_turn(user_text: str, enable_tts: bool, system_speaker: bool) -> None:
    user_text = user_text.strip()
    if not user_text:
        return

    st.session_state.messages.append({"role": "user", "content": user_text})
    result = st.session_state.agent.respond_with_debug(user_text)
    answer = result["answer"]
    st.session_state.last_debug = result["debug"]

    assistant_message: dict[str, Any] = {"role": "assistant", "content": answer}
    if enable_tts:
        try:
            audio_bytes = st.session_state.tts.synthesize_bytes(answer)
            assistant_message["audio_bytes"] = audio_bytes
        except Exception as exc:
            st.warning(f"TTS failed: {exc}")
    if system_speaker:
        try:
            st.session_state.tts.speak(answer)
        except Exception as exc:
            st.warning(f"System speaker playback failed: {exc}")

    st.session_state.messages.append(assistant_message)


def _voice_input_panel(enable_tts: bool, system_speaker: bool) -> None:
    st.subheader("Voice Input")
    st.caption("One-click server mic: press button, speak, auto-transcribe, get reply.")
    st.caption("Browser mic still available below, plus audio uploader fallback.")

    col1, col2 = st.columns([2, 1])
    with col1:
        duration = st.slider("Mac mic record seconds", min_value=2, max_value=12, value=5, step=1)
    with col2:
        st.write("")
        st.write("")
        one_click = st.button("Push To Talk (Mac Mic)", type="primary", use_container_width=True)

    if one_click:
        if not _ensure_stt_loaded():
            return

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            try:
                with st.spinner(f"Recording from Mac microphone for {duration}s..."):
                    record_wav(
                        tmp.name,
                        duration_sec=duration,
                        sample_rate=st.session_state.settings.audio_sample_rate_hz,
                        channels=st.session_state.settings.audio_channels,
                        pre_roll_ms=st.session_state.settings.audio_pre_roll_ms,
                        post_roll_ms=st.session_state.settings.audio_post_roll_ms,
                        normalize_audio=st.session_state.settings.audio_normalize,
                    )
                with st.spinner("Transcribing..."):
                    transcript = st.session_state.stt.transcribe(tmp.name)
            except Exception as exc:
                st.error(f"Mac mic recording failed: {exc}")
                st.info("Allow microphone for Terminal/Python in macOS Privacy & Security > Microphone.")
                return

        if not transcript:
            st.warning("Audio বোঝা যায়নি। আবার চেষ্টা করুন।")
            return

        st.info(f"Transcript: {transcript}")
        with st.spinner("Generating answer..."):
            _assistant_turn(transcript, enable_tts=enable_tts, system_speaker=system_speaker)
        st.rerun()

    st.divider()
    st.caption("Browser microphone path")
    st.caption("মাইকে সমস্যা হলে নিচের uploader দিয়ে `.wav/.mp3/.m4a/.webm` ফাইল দিন।")
    st.info(
        "If microphone shows 'An error has occurred': use Chrome, allow mic access for localhost, or upload audio file below."
    )

    if not hasattr(st, "audio_input"):
        st.info("`st.audio_input` আপনার Streamlit ভার্সনে নেই। অনুগ্রহ করে text chat ব্যবহার করুন।")
        audio_data = None
    else:
        audio_data = st.audio_input("Record Bangla query")

    uploaded = st.file_uploader(
        "Or upload audio",
        type=["wav", "mp3", "m4a", "webm", "ogg"],
        accept_multiple_files=False,
    )

    payload_bytes = None
    suffix = ".wav"
    if audio_data is not None:
        payload_bytes = audio_data.getvalue()
        st.audio(audio_data)
    elif uploaded is not None:
        payload_bytes = uploaded.getvalue()
        suffix = f".{uploaded.name.split('.')[-1].lower()}" if "." in uploaded.name else ".wav"
        st.audio(payload_bytes)
    else:
        return

    if not st.button("Transcribe And Ask Agent", type="primary", key="voice_transcribe_btn"):
        return

    if not _ensure_stt_loaded():
        return

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(payload_bytes)
        tmp.flush()
        try:
            with st.spinner("Transcribing..."):
                transcript = st.session_state.stt.transcribe(tmp.name)
        except Exception as exc:
            st.error(f"Voice transcription failed: {exc}")
            st.info("Try Chrome browser and allow microphone permission for localhost.")
            return

    if not transcript:
        st.warning("Audio বোঝা যায়নি। আবার চেষ্টা করুন।")
        return

    st.info(f"Transcript: {transcript}")
    with st.spinner("Generating answer..."):
        _assistant_turn(transcript, enable_tts=enable_tts, system_speaker=system_speaker)
    st.rerun()


def _render_debug_panels() -> None:
    debug = st.session_state.get("last_debug")
    if not debug:
        return

    st.subheader("Debug Panels")
    c1, c2 = st.columns(2)
    with c1:
        st.text_area("raw_whisper_transcript", value=str(debug.get("raw_whisper_transcript", "")), height=90)
        st.text_area("normalized_transcript", value=str(debug.get("normalized_transcript", "")), height=90)
    with c2:
        st.json(debug.get("intent_json", {}), expanded=True)
        st.caption(f"model={debug.get('model_name', 'unknown')} | latency_ms={debug.get('latency_ms', 0)}")
    st.json({"tool_call_request": debug.get("tool_call_request"), "db_result": debug.get("db_result")}, expanded=True)


def main() -> None:
    st.set_page_config(page_title="Bangla AI Sales Agent", layout="wide")
    _inject_styles()
    _init_session()
    settings: Settings = st.session_state.settings

    _render_sidebar(settings)
    st.title("Bangla AI Sales Agent")
    st.markdown('<div class="agent-card">Database-backed Bangla sales conversation demo for local use.</div>', unsafe_allow_html=True)

    if st.session_state.agent.llm is None:
        st.warning("LLM unavailable. Running fallback tool-based response mode.")

    enable_tts = st.toggle("Play Bangla voice reply in browser", value=True)
    system_speaker = st.toggle("Play reply on Mac speaker (fallback)", value=True)
    _render_messages()

    user_text = st.chat_input("বাংলায় প্রশ্ন লিখুন...")
    if user_text:
        _assistant_turn(user_text, enable_tts=enable_tts, system_speaker=system_speaker)
        st.rerun()

    _voice_input_panel(enable_tts=enable_tts, system_speaker=system_speaker)
    _render_debug_panels()


if __name__ == "__main__":
    main()
