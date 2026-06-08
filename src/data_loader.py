"""
Carga centralizada de los CSV de Olist con tipos correctos.

Uso típico:
    from src.data_loader import load_all
    tablas = load_all("data/raw")
    customers = tablas["customers"]
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd


# Mapeo nombre corto -> archivo y columnas datetime
TABLES = {
    "customers": {
        "file": "olist_customers_dataset.csv",
        "datetime_cols": [],
    },
    "orders": {
        "file": "olist_orders_dataset.csv",
        "datetime_cols": [
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    },
    "order_items": {
        "file": "olist_order_items_dataset.csv",
        "datetime_cols": ["shipping_limit_date"],
    },
    "order_payments": {
        "file": "olist_order_payments_dataset.csv",
        "datetime_cols": [],
    },
    "order_reviews": {
        "file": "olist_order_reviews_dataset.csv",
        "datetime_cols": ["review_creation_date", "review_answer_timestamp"],
    },
    "products": {
        "file": "olist_products_dataset.csv",
        "datetime_cols": [],
    },
    "sellers": {
        "file": "olist_sellers_dataset.csv",
        "datetime_cols": [],
    },
    "category_translation": {
        "file": "product_category_name_translation.csv",
        "datetime_cols": [],
    },
}


def load_table(name: str, raw_dir: str | Path) -> pd.DataFrame:
    """Carga una tabla de Olist por nombre corto, parseando fechas."""
    if name not in TABLES:
        raise KeyError(f"Tabla desconocida: {name}. Opciones: {list(TABLES)}")
    spec = TABLES[name]
    path = Path(raw_dir) / spec["file"]
    # encoding utf-8-sig maneja el BOM del translation file
    df = pd.read_csv(path, encoding="utf-8-sig")
    for col in spec["datetime_cols"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def load_all(raw_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Carga las 8 tablas y devuelve un dict por nombre corto."""
    return {name: load_table(name, raw_dir) for name in TABLES}
