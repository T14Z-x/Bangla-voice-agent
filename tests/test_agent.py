import tempfile

from bangla_sales_agent.agent import SalesAgent
from bangla_sales_agent.config import Settings
from bangla_sales_agent.db import init_database, seed_demo_products


def _fallback_settings(db_path: str) -> Settings:
    return Settings(
        llm_provider="unknown",
        openai_model="gpt-4.1-mini",
        ollama_model="qwen2.5:7b-instruct",
        db_path=db_path,
        whisper_model="large-v3",
        whisper_device="cpu",
        whisper_compute_type="int8",
        whisper_beam_size=5,
        whisper_vad_filter=True,
        whisper_condition_on_previous_text=False,
        audio_sample_rate_hz=16000,
        audio_channels=1,
        audio_pre_roll_ms=200,
        audio_post_roll_ms=600,
        audio_normalize=True,
        edge_tts_voice="bn-BD-NabanitaNeural",
        max_history_turns=6,
    )


def test_price_stock_turn_uses_tool_result():
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = f"{tmp_dir}/products.db"
        init_database(db_path)
        seed_demo_products(db_path)
        agent = SalesAgent(_fallback_settings(db_path))
        result = agent.respond_with_debug("রেডমি নোট ১৩ এর দাম কত?")
        debug = result["debug"]
        assert debug["intent_json"]["intent"] == "price_stock"
        assert debug["tool_call_request"]["tool_name"] == "get_product_info"
        assert int(debug["db_result"]["price"]) == 21999


def test_missing_product_handling():
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = f"{tmp_dir}/products.db"
        init_database(db_path)
        seed_demo_products(db_path)
        agent = SalesAgent(_fallback_settings(db_path))
        result = agent.respond_with_debug("আইফোন ২০ এর দাম কত?")
        assert "পাচ্ছি না" in result["answer"]

