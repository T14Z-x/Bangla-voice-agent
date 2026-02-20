from __future__ import annotations

import re

DIGIT_TRANSLATION = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

PRICE_KEYWORDS = {
    "দাম",
    "price",
    "মূল্য",
    "কত",
}

STOCK_KEYWORDS = {
    "স্টক",
    "stock",
    "available",
    "আছে",
    "quantity",
}

FILLER_WORDS = {
    "এর",
    "টার",
    "টা",
    "টি",
    "কত",
    "দাম",
    "মূল্য",
    "স্টক",
    "আছে",
    "কি",
    "কী",
    "বলুন",
    "জানান",
    "please",
}


def _normalize_text(text: str) -> str:
    lowered = text.strip().casefold().translate(DIGIT_TRANSLATION)
    cleaned = re.sub(r"[^0-9a-z\u0980-\u09ff\s]+", " ", lowered)
    return " ".join(cleaned.split())


def needs_product_lookup(text: str) -> bool:
    normalized = _normalize_text(text)
    return any(keyword in normalized for keyword in PRICE_KEYWORDS | STOCK_KEYWORDS)


def extract_product_candidate(text: str) -> str:
    cleaned = re.sub(r"[?.,!]", " ", text.strip())
    words = cleaned.split()
    remaining = [w for w in words if _normalize_text(w) not in FILLER_WORDS]
    candidate = " ".join(remaining).strip()
    if candidate:
        return candidate
    return text.strip()
