from bangla_sales_agent.intents import extract_product_candidate, needs_product_lookup


def test_needs_product_lookup_bangla_price():
    assert needs_product_lookup("স্যামসাং গ্যালাক্সি A15 এর দাম কত?")


def test_needs_product_lookup_bangla_stock():
    assert needs_product_lookup("রেডমি নোট 13 স্টকে আছে?")


def test_extract_product_candidate():
    value = extract_product_candidate("iPhone 15 এর দাম কত?")
    assert "iphone 15" in value.casefold()

