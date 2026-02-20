from __future__ import annotations

from typing import Any

from bangla_sales_agent.config import Settings

SALES_SYSTEM_PROMPT = """আপনি বাংলাদেশের একজন দক্ষ সেলস কল এজেন্ট।
নিয়ম:
1) সবসময় শুধু বাংলায় উত্তর দিন।
2) উত্তর সর্বোচ্চ ২টি বাক্য হবে, ফোন কলে বলার মতো ছোট হবে।
3) কখনও বলবেন না: "আমি বুঝতে পেরেছি" বা "এখন আমি বুঝতে পারছি"।
4) ব্যবহারকারী যা বলেছে সেটি ব্যাখ্যা করবেন না; সরাসরি কাজে লাগা উত্তর দিন।
5) দামের কথা হলে অবশ্যই "টাকা" বলবেন।
6) দাম/স্টক বলার পর অবশ্যই "অর্ডার করবেন?" দিয়ে শেষ করবেন।
7) টুল ছাড়া কখনও দাম বা স্টক অনুমান করবেন না।
"""

TRANSCRIPT_NORMALIZER_PROMPT = """তুমি একজন Bangla transcript editor।
নিচের কথাটা ফোন কলে বলার মতো করে পরিষ্কার বানানে লিখো।
অর্থ বদলাবে না। শুধু ১টি পরিষ্কার বাক্য দেবে।
"""

INTENT_ROUTER_PROMPT = """তুমি একটি intent classifier।
শুধুমাত্র JSON রিটার্ন করবে।
স্কিমা:
{
  "intent": "price_stock|order|greeting|other",
  "product": "string অথবা empty"
}
যদি দাম/স্টক/অ্যাভেইলেবল/কত টাকা/স্টকে আছে ধরনের প্রশ্ন থাকে intent হবে "price_stock"।
"""


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = settings.llm_provider
        self._openai_client = None
        self._ollama = None

        if self.provider == "openai":
            from openai import OpenAI

            self._openai_client = OpenAI()
        elif self.provider == "ollama":
            import ollama

            self._ollama = ollama
        else:
            raise ValueError(f"Unsupported LLM_PROVIDER: {self.provider}")

    @property
    def model_name(self) -> str:
        if self.provider == "openai":
            return self.settings.openai_model
        return self.settings.ollama_model

    def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        if self.provider == "openai":
            kwargs: dict[str, Any] = {
                "model": self.settings.openai_model,
                "temperature": temperature,
                "messages": messages,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            response = self._openai_client.chat.completions.create(**kwargs)
            return (response.choices[0].message.content or "").strip()

        kwargs = {
            "model": self.settings.ollama_model,
            "options": {"temperature": temperature},
            "messages": messages,
        }
        if json_mode:
            kwargs["format"] = "json"
        response = self._ollama.chat(**kwargs)
        return response["message"]["content"].strip()

    def normalize_transcript(self, text: str) -> str:
        messages = [
            {"role": "system", "content": TRANSCRIPT_NORMALIZER_PROMPT},
            {"role": "user", "content": text},
        ]
        return self._chat(messages, temperature=0.0)

    def classify_intent(self, text: str) -> str:
        messages = [
            {"role": "system", "content": INTENT_ROUTER_PROMPT},
            {"role": "user", "content": text},
        ]
        return self._chat(messages, temperature=0.0, json_mode=True)

    def generate_sales_reply(
        self,
        conversation: list[dict[str, str]],
        tool_result: dict[str, Any] | None = None,
    ) -> str:
        messages = [{"role": "system", "content": SALES_SYSTEM_PROMPT}]
        if tool_result is not None:
            tool_context = (
                "এটি `get_product_info` টুলের রেজাল্ট। এই ডেটার বাইরে কিছু অনুমান করবেন না:\n"
                f"{tool_result}"
            )
            messages.append({"role": "system", "content": tool_context})
        messages.extend(conversation)
        return self._chat(messages, temperature=0.2)
