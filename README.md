# Bangla Voice Agent

Bangla Voice Agent is a specialized AI assistant focused on the Bengali language. This project aims to bridge the gap in voice AI by combining advanced Speech-to-Text (STT) for Bengali dialects, a context-aware LLM for natural conversation, and high-fidelity Bengali Text-to-Speech (TTS) for a human-like voice response.

This repository contains a local prototype by **Gazi Asif Imtiaz** for a Bangla-speaking AI sales assistant that:

- understands Bangla speech (faster-whisper)
- checks product `price` and `quantity` from SQLite
- avoids hallucinated stock/price by always using a database tool path
- responds in short, natural Bangla
- can speak replies using free Edge TTS Bangla voice

## Author

- Gazi Asif Imtiaz

## 1) Setup (macOS)

```bash
python3 -m venv venv
source venv/bin/activate
python3 -m pip install -r requirements.txt
cp .env.example .env
```

Install system deps once:

```bash
brew install ffmpeg portaudio
```

## 2) Configure `.env`

Choose one LLM mode:

- `LLM_PROVIDER=ollama` (local, low cost)
- `LLM_PROVIDER=openai` (uses OpenAI API key)

If using OpenAI:

```bash
export OPENAI_API_KEY="your_key"
```

If using Ollama, make sure model is available locally:

```bash
ollama pull qwen2.5:7b-instruct
```

If no LLM is available, app still runs in fallback mode (tool-based deterministic Bangla replies).

## 3) Run Demo

Text demo (fastest for boss demo):

```bash
python app.py --mode text
```

Web demo (recommended):

```bash
source venv/bin/activate
streamlit run web_app.py
```

If browser mic widget fails, use the built-in audio uploader in the web page.

Voice demo:

```bash
python app.py --mode voice --duration 5
```

Note: first Whisper run downloads model files (can take time). Cache path defaults to `.cache/whisper`.

## 4) What Is Enforced

- For any price/stock intent, agent calls `get_product_info` (SQLite).
- It does not invent numbers when tool data is missing.
- Replies stay short and phone-friendly in Bangla.
- STT uses faster-whisper `large-v3` with Bangla language forcing, beam search, and VAD.
- Pipeline includes transcript normalization + JSON intent router before tool use.
- Web UI shows debug panels: raw transcript, normalized transcript, intent JSON, tool request, DB result.

## 5) Example Demo Queries (Bangla)

- `স্যামসাং গ্যালাক্সি A15 এর দাম কত?`
- `রেডমি নোট 13 স্টকে আছে?`
- `iPhone 15 এর দাম আর স্টক বলুন`

In web demo, you can use both:

- text chat (`chat input`)
- voice query (`audio_input` + transcribe button)
- uploaded audio file (`wav/mp3/m4a/webm`)
- ollama model switch from sidebar (no restart needed)
- whisper model switch from sidebar (`large-v3` recommended for Bangla accuracy)

## 6) Current Limits

- Product matching is heuristic (demo-safe but not production grade).
- No order placement yet (planned next phase).
- Voice quality depends on mic + room noise.
