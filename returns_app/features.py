"""Feature building shared by training (train.py) and serving (the web app).

Mirrors section 5 of Copy_of_analysis.ipynb ("tree form", feature set `selected`):
- yearOfBirth 1900 is a placeholder and years outside 1920-2005 are implausible -> missing
- missing flags: no_customer_row, no_product_row, birth_year_placeholder
- one-hot of shippingCountry / productType / brandDesc with the training categories
- engineered: log1p of salesPerCustomer, salesPerProduct, avgGbpPrice; price_vs_type_median
- `selected` = `safe` (no return-history features) minus avgGbpPrice (corr > 0.9 with price_vs_type_median)

Keeping one implementation for both paths means a served prediction sees exactly the
features the model was trained on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PLACEHOLDER_BIRTH_YEAR = 1900
MIN_BIRTH_YEAR, MAX_BIRTH_YEAR = 1920, 2005

CATEGORICAL_COLUMNS = ["shippingCountry", "productType", "brandDesc"]

# Raw inputs the model needs, per source table.
CUSTOMER_INPUTS = ["yearOfBirth", "isMale", "shippingCountry", "premier", "salesPerCustomer"]
PRODUCT_INPUTS = ["productType", "brandDesc", "avgGbpPrice", "avgDiscountValue", "salesPerProduct"]
RAW_INPUTS = CUSTOMER_INPUTS + PRODUCT_INPUTS

NUMERIC_SAFE = ["yearOfBirth", "isMale", "premier", "salesPerCustomer", "avgDiscountValue", "salesPerProduct"]
FLAG_COLUMNS = ["no_customer_row", "no_product_row", "birth_year_placeholder"]
ENGINEERED = ["log_salesPerCustomer", "log_salesPerProduct", "log_avgGbpPrice", "price_vs_type_median"]

# Which raw input each model feature comes from (used to group explanations).
def feature_source(feature: str) -> str:
    if "=" in feature:
        return feature.split("=", 1)[0]
    if feature.startswith("log_"):
        return feature.removeprefix("log_")
    if feature == "price_vs_type_median":
        return "avgGbpPrice"
    if feature == "birth_year_placeholder":
        return "yearOfBirth"
    return feature


def clean_birth_year(year: pd.Series) -> pd.Series:
    year = year.astype("float64")
    bad = (year == PLACEHOLDER_BIRTH_YEAR) | (year.notna() & ~year.between(MIN_BIRTH_YEAR, MAX_BIRTH_YEAR))
    return year.mask(bad)


def feature_columns(categories: dict[str, list[str]]) -> list[str]:
    one_hot = [f"{col}={cat}" for col in CATEGORICAL_COLUMNS for cat in categories[col]]
    return NUMERIC_SAFE + FLAG_COLUMNS + one_hot + ENGINEERED


def build_features(
    df: pd.DataFrame,
    categories: dict[str, list[str]],
    type_median_price: dict[str, float],
) -> pd.DataFrame:
    """Model features (float32) from a frame with the RAW_INPUTS columns.

    Rows with no customer data have isMale missing; rows with no product data have
    avgGbpPrice missing - exactly how the notebook detects missing node rows.
    """
    df = df.reset_index(drop=True)
    year = clean_birth_year(df["yearOfBirth"])
    no_customer = df["isMale"].isna()
    no_product = df["avgGbpPrice"].isna()

    out = pd.DataFrame(index=df.index)
    for col in NUMERIC_SAFE:
        out[col] = (year if col == "yearOfBirth" else pd.to_numeric(df[col], errors="coerce")).astype("float32")
    out["no_customer_row"] = no_customer.astype("uint8")
    out["no_product_row"] = no_product.astype("uint8")
    out["birth_year_placeholder"] = (~no_customer & year.isna()).astype("uint8")
    for col in CATEGORICAL_COLUMNS:
        values = df[col]
        for cat in categories[col]:
            out[f"{col}={cat}"] = (values == cat).astype("uint8")
    price = pd.to_numeric(df["avgGbpPrice"], errors="coerce")
    out["log_salesPerCustomer"] = np.log1p(pd.to_numeric(df["salesPerCustomer"], errors="coerce")).astype("float32")
    out["log_salesPerProduct"] = np.log1p(pd.to_numeric(df["salesPerProduct"], errors="coerce")).astype("float32")
    out["log_avgGbpPrice"] = np.log1p(price).astype("float32")
    out["price_vs_type_median"] = (price / df["productType"].map(type_median_price)).astype("float32")
    return out[feature_columns(categories)].astype("float32")
