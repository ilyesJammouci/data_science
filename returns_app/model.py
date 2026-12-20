"""Loads the trained model and turns one client's inputs into a prediction with a SHAP explanation."""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .explain import ShapExplainer
from .features import CATEGORICAL_COLUMNS, build_features

RISK_LEVELS = [(0.35, "low"), (0.65, "medium"), (1.01, "high")]


def risk_level(probability: float) -> str:
    return next(level for limit, level in RISK_LEVELS if probability < limit)


class ReturnModel:
    def __init__(self, model_dir: Path):
        self.metadata = json.loads((model_dir / "metadata.json").read_text())
        global_path = model_dir / "shap_global.json"
        self.shap_global = json.loads(global_path.read_text()) if global_path.exists() else None
        self.booster = xgb.Booster()
        self.booster.load_model(model_dir / "model.json")
        self.features: list[str] = self.metadata["features"]
        self.categories: dict[str, list[str]] = self.metadata["categories"]
        self.type_median_price: dict[str, float] = self.metadata["type_median_price"]
        self.version: str = self.metadata["version"]
        self.threshold: float = self.metadata["threshold"]
        self.explainer = ShapExplainer(self.booster, self.features)
        self._lock = threading.Lock()

    def validate(self, inputs: dict) -> list[str]:
        """Human-readable problems with the inputs (empty when they are fine)."""
        errors = []
        for col in CATEGORICAL_COLUMNS:
            if inputs[col] not in self.categories[col]:
                errors.append(f"{col}: '{inputs[col]}' is not one of {', '.join(self.categories[col])}")
        for col, stats in self.metadata["inputs"]["numeric"].items():
            value = inputs.get(col)
            if value is None:
                continue
            if not math.isfinite(value) or not stats["min"] <= value <= stats["max"]:
                errors.append(f"{col}: {value} is outside the range seen in training "
                              f"({stats['min']:g} to {stats['max']:g})")
        return errors

    def features_for(self, inputs: dict) -> pd.DataFrame:
        row = pd.DataFrame([{**inputs, "isMale": int(inputs["isMale"]), "premier": int(inputs["premier"]),
                             "yearOfBirth": np.nan if inputs.get("yearOfBirth") is None else inputs["yearOfBirth"]}])
        return build_features(row, self.categories, self.type_median_price)

    def predict(self, inputs: dict) -> dict:
        X = self.features_for(inputs)
        with self._lock:
            probability = float(self.booster.predict(xgb.DMatrix(X, feature_names=self.features))[0])
        explanation = self.explainer.explain(X, inputs)
        return {
            "probability": round(probability, 4),
            "label": int(probability >= self.threshold),
            "risk": risk_level(probability),
            "threshold": self.threshold,
            "explanation": explanation,
            "model_version": self.version,
        }
