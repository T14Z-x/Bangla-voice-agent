from __future__ import annotations

import difflib
import re
import sqlite3
from pathlib import Path
from typing import Any

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS products (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    price REAL NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity >= 0)
);
"""

DEMO_PRODUCTS = [
    ("স্যামসাং গ্যালাক্সি A15", 23999, 12),
    ("রেডমি নোট 13", 21999, 8),
    ("iPhone 15", 139999, 3),
    ("vivo Y27", 18999, 15),
    ("রাইস কুকার 1.8L", 3499, 20),
]

DIGIT_TRANSLATION = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
TOKEN_ALIASES = {
    "আইফোন": "iphone",
    "স্যামসাং": "samsung",
    "গ্যালাক্সি": "galaxy",
    "রেডমি": "redmi",
    "নোট": "note",
    "ভিভো": "vivo",
    "রাইস": "rice",
    "কুকার": "cooker",
}


def _normalize_text(value: str) -> str:
    lowered = value.strip().casefold().translate(DIGIT_TRANSLATION)
    cleaned = re.sub(r"[^0-9a-z\u0980-\u09ff\s]+", " ", lowered)
    normalized_tokens = [TOKEN_ALIASES.get(token, token) for token in cleaned.split()]
    return " ".join(normalized_tokens)


def _fetch_all_products(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT id, name, price, quantity FROM products").fetchall()
    return [
        {
            "id": row[0],
            "name": row[1],
            "price": float(row[2]),
            "quantity": int(row[3]),
        }
        for row in rows
    ]


def init_database(db_path: str) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(SCHEMA_SQL)
        conn.commit()


def seed_demo_products(db_path: str) -> None:
    with sqlite3.connect(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
        if count > 0:
            return
        conn.executemany(
            "INSERT INTO products(name, price, quantity) VALUES(?, ?, ?)",
            DEMO_PRODUCTS,
        )
        conn.commit()


def list_products(db_path: str) -> list[dict[str, Any]]:
    with sqlite3.connect(db_path) as conn:
        return _fetch_all_products(conn)


def _best_product_match(products: list[dict[str, Any]], query: str) -> dict[str, Any] | None:
    normalized_query = _normalize_text(query)
    if not normalized_query:
        return None
    query_tokens = normalized_query.split()
    query_numeric = {token for token in query_tokens if token.isdigit()}

    exact_match = next(
        (p for p in products if _normalize_text(p["name"]) == normalized_query),
        None,
    )
    if exact_match:
        return exact_match

    contains_match = next(
        (
            p
            for p in products
            if normalized_query in _normalize_text(p["name"])
            and (
                not query_numeric
                or query_numeric.issubset(
                    {token for token in _normalize_text(p["name"]).split() if token.isdigit()}
                )
            )
        ),
        None,
    )
    if contains_match:
        return contains_match

    scored = []
    for product in products:
        product_name = _normalize_text(product["name"])
        product_numeric = {token for token in product_name.split() if token.isdigit()}
        if query_numeric and not query_numeric.issubset(product_numeric):
            continue
        score = sum(1 for token in query_tokens if token in product_name)
        if score > 0:
            scored.append((score, product))

    if not scored:
        # Fuzzy similarity fallback for imperfect STT transcripts.
        fuzzy_scored = []
        for product in products:
            product_name = _normalize_text(product["name"])
            ratio = difflib.SequenceMatcher(None, normalized_query, product_name).ratio()
            query_non_numeric = {t for t in query_tokens if not t.isdigit()}
            product_non_numeric = {t for t in product_name.split() if not t.isdigit()}
            shared_non_numeric = len(query_non_numeric & product_non_numeric)
            product_numeric = {token for token in product_name.split() if token.isdigit()}
            numeric_ok = not query_numeric or query_numeric.issubset(product_numeric)
            if not numeric_ok:
                continue
            fuzzy_scored.append((ratio, shared_non_numeric, product))
        if not fuzzy_scored:
            return None
        fuzzy_scored.sort(key=lambda item: item[0], reverse=True)
        best_ratio, shared_non_numeric, best_product = fuzzy_scored[0]
        if best_ratio >= 0.8 or (best_ratio >= 0.66 and shared_non_numeric > 0):
            return best_product
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def get_product_info(db_path: str, product_name: str) -> dict[str, Any]:
    with sqlite3.connect(db_path) as conn:
        product = _best_product_match(_fetch_all_products(conn), product_name)

    if not product:
        return {
            "found": False,
            "query": product_name,
            "message": "Product not found",
        }

    return {
        "found": True,
        "query": product_name,
        "product": product["name"],
        "price": product["price"],
        "quantity": product["quantity"],
        "in_stock": product["quantity"] > 0,
    }
