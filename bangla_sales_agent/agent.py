from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from bangla_sales_agent.config import Settings
from bangla_sales_agent.db import get_product_info
from bangla_sales_agent.intents import extract_product_candidate, needs_product_lookup
from bangla_sales_agent.llm import LLMClient

logger = logging.getLogger("bangla_sales_agent")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

ALLOWED_INTENTS = {"price_stock", "order", "greeting", "other"}
GREETING_HINTS = {"আসসালামু", "সালাম", "হ্যালো", "hello", "hi"}
ORDER_HINTS = {"অর্ডার", "order", "নিতে", "কিনবো", "কিনতে"}


class SalesAgent:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.history: list[dict[str, str]] = []
        self.llm: LLMClient | None = None
        self.llm_error: str | None = None
        try:
            self.llm = LLMClient(settings)
        except Exception as exc:
            self.llm_error = str(exc)

    def _append_history(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        max_messages = max(2, self.settings.max_history_turns * 2)
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    def _tool_get_product_info(self, product_name: str) -> dict[str, Any]:
        info = get_product_info(self.settings.db_path, product_name)
        return {"tool_name": "get_product_info", "input": {"product_name": product_name}, "output": info}

    def _fallback_reply(self, intent: str, tool_result: dict[str, Any] | None) -> str:
        if intent == "greeting":
            return "ওয়ালাইকুমুস সালাম ভাই, কী লাগবে বলুন?"
        if intent == "order":
            return "জি, অর্ডার নিতে পারি। পণ্যের নাম আর কত পিস লাগবে বলবেন?"
        if tool_result is None:
            return "জি, কোন পণ্যের দাম বা স্টক জানতে চান বলুন।"

        result = tool_result["output"]
        if not result["found"]:
            return "দুঃখিত ভাই/স্যার, এই নামে পণ্যটা সিস্টেমে পাচ্ছি না। একটু ঠিক নাম/মডেলটা বলবেন?"

        if result["in_stock"]:
            return f"{result['product']} এর দাম {result['price']:.0f} টাকা, স্টকে আছে {result['quantity']}টা। অর্ডার করবেন?"
        return f"{result['product']} এর দাম {result['price']:.0f} টাকা, এই মুহূর্তে স্টকে নেই। অর্ডার করবেন?"

    def _normalize_transcript(self, raw_text: str) -> str:
        if self.llm is None:
            return raw_text
        try:
            normalized = self.llm.normalize_transcript(raw_text)
            return normalized.strip() or raw_text
        except Exception:
            return raw_text

    def _fallback_intent(self, text: str) -> dict[str, Any]:
        lowered = text.casefold()
        if needs_product_lookup(lowered):
            return {"intent": "price_stock", "product": extract_product_candidate(text)}
        if any(token in lowered for token in GREETING_HINTS):
            return {"intent": "greeting", "product": ""}
        if any(token in lowered for token in ORDER_HINTS):
            return {"intent": "order", "product": ""}
        return {"intent": "other", "product": ""}

    def _parse_intent_json(self, raw: str) -> dict[str, Any] | None:
        candidates = [raw]
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if match:
            candidates.append(match.group(0))
        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            intent = str(parsed.get("intent", "")).strip().lower()
            if intent not in ALLOWED_INTENTS:
                continue
            product = str(parsed.get("product", "")).strip()
            return {"intent": intent, "product": product}
        return None

    def _route_intent(self, normalized_text: str) -> dict[str, Any]:
        if self.llm is None:
            return self._fallback_intent(normalized_text)
        try:
            raw = self.llm.classify_intent(normalized_text)
            parsed = self._parse_intent_json(raw)
            if parsed is None:
                parsed = self._fallback_intent(normalized_text)
            parsed["raw_router"] = raw
            return parsed
        except Exception:
            return self._fallback_intent(normalized_text)

    def _non_price_reply(self) -> str:
        if self.llm is None:
            return "জি, বলুন আমি কীভাবে সাহায্য করতে পারি?"
        try:
            answer = self.llm.generate_sales_reply(self.history)
            return answer.strip() or "জি, বলুন আমি কীভাবে সাহায্য করতে পারি?"
        except Exception:
            return "জি, বলুন আমি কীভাবে সাহায্য করতে পারি?"

    def respond_with_debug(self, raw_user_text: str) -> dict[str, Any]:
        started_at = time.perf_counter()
        raw_user_text = raw_user_text.strip()
        if not raw_user_text:
            return {
                "answer": "জ্বি, আপনি বলুন কী জানতে চান।",
                "debug": {
                    "raw_whisper_transcript": "",
                    "normalized_transcript": "",
                    "intent_json": {"intent": "other", "product": ""},
                    "tool_call_request": None,
                    "db_result": None,
                    "model_name": self.llm.model_name if self.llm else "fallback",
                    "latency_ms": 0,
                },
            }

        normalized_text = self._normalize_transcript(raw_user_text)
        intent_payload = self._route_intent(normalized_text)
        intent = intent_payload["intent"]
        product_name = intent_payload.get("product", "").strip()

        self._append_history("user", normalized_text)

        tool_result = None
        tool_call_request = None
        if intent == "price_stock":
            if not product_name:
                product_name = extract_product_candidate(normalized_text)
            tool_call_request = {"tool_name": "get_product_info", "args": {"product_name": product_name}}
            tool_result = self._tool_get_product_info(product_name)
            answer = self._fallback_reply(intent, tool_result)
        elif intent in {"greeting", "order"}:
            answer = self._fallback_reply(intent, None)
        else:
            answer = self._non_price_reply()

        self._append_history("assistant", answer)

        latency_ms = int((time.perf_counter() - started_at) * 1000)
        debug = {
            "raw_whisper_transcript": raw_user_text,
            "normalized_transcript": normalized_text,
            "intent_json": {"intent": intent, "product": product_name},
            "tool_call_request": tool_call_request,
            "db_result": tool_result["output"] if tool_result else None,
            "model_name": self.llm.model_name if self.llm else "fallback",
            "latency_ms": latency_ms,
        }

        logger.info(
            "agent_turn model=%s intent=%s tool_called=%s latency_ms=%d",
            debug["model_name"],
            intent,
            bool(tool_call_request),
            latency_ms,
        )
        if tool_call_request:
            logger.info("tool_call request=%s result=%s", tool_call_request, debug["db_result"])

        return {"answer": answer, "debug": debug}

    def respond(self, user_text: str) -> str:
        result = self.respond_with_debug(user_text)
        return result["answer"]
