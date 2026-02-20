import tempfile

from bangla_sales_agent.db import get_product_info, init_database, seed_demo_products


def test_get_product_info_found():
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = f"{tmp_dir}/products.db"
        init_database(db_path)
        seed_demo_products(db_path)
        result = get_product_info(db_path, "iPhone 15")
        assert result["found"] is True
        assert result["product"] == "iPhone 15"


def test_get_product_info_not_found():
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = f"{tmp_dir}/products.db"
        init_database(db_path)
        seed_demo_products(db_path)
        result = get_product_info(db_path, "unknown device")
        assert result["found"] is False

