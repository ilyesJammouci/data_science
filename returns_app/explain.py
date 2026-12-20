"""SHAP explanations: per prediction (waterfall) and global (mean |SHAP|, beeswarm).

Uses shap.TreeExplainer on the XGBoost booster (exact TreeSHAP). SHAP values are in
log-odds; they add up exactly to the model's raw score, so the waterfall converts them
into probability steps that start at the average prediction and end at the prediction.
"""
from __future__ import annotations

import math
import threading

import numpy as np
import pandas as pd
import shap

from .features import feature_source

INPUT_LABELS = {
    "yearOfBirth": "Birth year",
    "isMale": "Gender",
    "premier": "Premier member",
    "shippingCountry": "Shipping country",
    "salesPerCustomer": "Customer's past purchases",
    "productType": "Product type",
    "brandDesc": "Brand",
    "avgGbpPrice": "Average price",
    "avgDiscountValue": "Average discount",
    "salesPerProduct": "Product's past sales",
    "data_completeness": "Customer & product records",
}

# The missing-record flags are always 0 for a filled-in form; they still carry a small SHAP
# value, so they are shown together as one "records on file" factor.
GROUP_OVERRIDES = {"no_customer_row": "data_completeness", "no_product_row": "data_completeness"}


def input_group(feature: str) -> str:
    return GROUP_OVERRIDES.get(feature, feature_source(feature))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def describe_value(key: str, value) -> str:
    if key == "data_completeness":
        return "both on file"
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "unknown"
    if key == "isMale":
        return "male" if value else "female"
    if key == "premier":
        return "yes" if value else "no"
    if key == "avgGbpPrice":
        return f"£{float(value):.2f}"
    if key == "avgDiscountValue":
        return f"{float(value):g}"
    return str(value)


def strength(points: float) -> str:
    size = abs(points)
    return "strong" if size >= 8 else "moderate" if size >= 3 else "slight"


class ShapExplainer:
    def __init__(self, booster, features: list[str]):
        self.explainer = shap.TreeExplainer(booster)
        self.features = features
        self._lock = threading.Lock()

    def shap_values(self, X: pd.DataFrame) -> tuple[np.ndarray, float]:
        with self._lock:
            result = self.explainer(X[self.features])
        return np.asarray(result.values), float(np.ravel(result.base_values)[0])

    def explain(self, X: pd.DataFrame, inputs: dict) -> dict:
        """Waterfall for one row: factors ordered by impact, each with its probability step."""
        values, base = self.shap_values(X)
        grouped: dict[str, float] = {}
        for feature, v in zip(self.features, values[0]):
            key = input_group(feature)
            grouped[key] = grouped.get(key, 0.0) + float(v)

        factors, logit = [], base
        for key, v in sorted(grouped.items(), key=lambda kv: -abs(kv[1])):
            start, logit = sigmoid(logit), logit + v
            end = sigmoid(logit)
            points = (end - start) * 100
            factors.append({
                "input": key,
                "label": INPUT_LABELS.get(key, key),
                "value": inputs.get(key),
                "value_text": describe_value(key, inputs.get(key)),
                "shap": round(v, 5),
                "start": round(start, 5),
                "end": round(end, 5),
                "impact_pp": round(points, 2),
                "direction": "raises" if v > 0 else "lowers",
                "strength": strength(points),
            })
        return {
            "base_logit": round(base, 5),
            "base_probability": round(sigmoid(base), 5),
            "final_probability": round(sigmoid(logit), 5),
            "factors": factors,
        }


def compute_global(booster, features: list[str], X: pd.DataFrame, sample: int = 5000,
                   beeswarm_features: int = 12, points_per_feature: int = 300, seed: int = 42) -> dict:
    """Global SHAP summary on a random sample of rows (normally the testing split)."""
    Xs = X.sample(min(sample, len(X)), random_state=seed)[features]
    result = shap.TreeExplainer(booster)(Xs)
    values = np.asarray(result.values)
    base = float(np.ravel(result.base_values)[0])

    mean_abs = np.abs(values).mean(axis=0)
    by_feature = sorted(({"feature": f, "mean_abs_shap": round(float(m), 5)} for f, m in zip(features, mean_abs)),
                        key=lambda r: -r["mean_abs_shap"])

    groups: dict[str, np.ndarray] = {}
    for j, f in enumerate(features):
        key = input_group(f)
        groups[key] = groups.get(key, 0) + values[:, j]
    by_input = sorted(({"input": k, "label": INPUT_LABELS.get(k, k), "mean_abs_shap": round(float(np.abs(v).mean()), 5),
                        "mean_shap": round(float(v.mean()), 5)} for k, v in groups.items()),
                      key=lambda r: -r["mean_abs_shap"])

    rng = np.random.default_rng(seed)
    beeswarm = []
    for row in by_feature[:beeswarm_features]:
        j = features.index(row["feature"])
        idx = rng.choice(len(Xs), size=min(points_per_feature, len(Xs)), replace=False)
        raw = Xs.iloc[idx, j].to_numpy(dtype="float64")
        finite = Xs.iloc[:, j].dropna()
        lo, hi = (finite.quantile(0.05), finite.quantile(0.95)) if len(finite) else (0.0, 1.0)
        span = (hi - lo) or 1.0
        beeswarm.append({
            "feature": row["feature"],
            "points": [
                {"shap": round(float(values[i, j]), 4),
                 "value": None if np.isnan(r) else round(float(r), 4),
                 "norm": None if np.isnan(r) else round(float(np.clip((r - lo) / span, 0, 1)), 3)}
                for i, r in zip(idx, raw)
            ],
        })
    return {"n_rows": int(len(Xs)), "base_logit": round(base, 5), "base_probability": round(sigmoid(base), 5),
            "by_input": by_input, "by_feature": by_feature, "beeswarm": beeswarm}
