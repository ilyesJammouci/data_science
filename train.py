"""Train the return-prediction model and write models/model.json + models/metadata.json.

Usage:
    python train.py --data-dir path/to/dataset

The data directory holds the six pickles used by Copy_of_analysis.ipynb
(customer_nodes_*.p, product_nodes_*.p, event_table_*.p for training and testing).
The model trains on the training split and is evaluated on the testing split.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

from returns_app.explain import compute_global
from returns_app.features import (
    CATEGORICAL_COLUMNS, CUSTOMER_INPUTS, PRODUCT_INPUTS, build_features, clean_birth_year,
)

ROOT = Path(__file__).resolve().parent
CATEGORY_RENAMES = {"brandDesc": {"Pull&Bear": "Brand_H"}, "productType": {"Jeans": "productType_K"}}
THRESHOLD = 0.5
PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": ["auc", "logloss"],
    "tree_method": "hist",
    "max_depth": 8,
    "learning_rate": 0.08,
    "min_child_weight": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "seed": 42,
}
MAX_ROUNDS = 2000
EARLY_STOPPING = 50


def load(data_dir: Path, name: str, split: str) -> pd.DataFrame:
    df = pd.read_pickle(data_dir / f"{name}_{split}.p")
    for col, names in CATEGORY_RENAMES.items():
        if col in df.columns:
            df[col] = df[col].replace(names)
    return df


def flatten(data_dir: Path, split: str) -> pd.DataFrame:
    """One row per (deduplicated) event with the raw customer and product inputs joined on."""
    events = load(data_dir, "event_table", split).drop_duplicates()
    customers = load(data_dir, "customer_nodes", split)[["hash(customerId)"] + CUSTOMER_INPUTS]
    products = load(data_dir, "product_nodes", split)[["hash(variantID)"] + PRODUCT_INPUTS]
    return (events.merge(customers, on="hash(customerId)", how="left")
                  .merge(products, on="hash(variantID)", how="left"))


def summarise_inputs(flat: pd.DataFrame) -> dict:
    """Ranges and defaults for the form, from training rows that have the value."""
    numeric = {}
    for col in ["yearOfBirth", "salesPerCustomer", "avgGbpPrice", "avgDiscountValue", "salesPerProduct"]:
        values = clean_birth_year(flat[col]) if col == "yearOfBirth" else flat[col]
        values = values.dropna()
        q = values.quantile([0.01, 0.5, 0.99])
        numeric[col] = {"min": float(values.min()), "max": float(values.max()),
                        "p01": float(q[0.01]), "median": float(q[0.5]), "p99": float(q[0.99])}
    binary = {col: float(flat[col].dropna().mean()) for col in ["isMale", "premier"]}
    shares = {col: flat[col].value_counts(normalize=True).round(4).to_dict() for col in CATEGORICAL_COLUMNS}
    return {"numeric": numeric, "binary_share": binary, "category_share": shares}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "dataset")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("Loading and flattening ...", flush=True)
    flat = {split: flatten(args.data_dir, split) for split in ("training", "testing")}
    train = flat["training"]
    categories = {col: sorted(train[col].dropna().unique().tolist()) for col in CATEGORICAL_COLUMNS}
    type_median_price = train.groupby("productType")["avgGbpPrice"].median().astype(float).to_dict()

    X = {s: build_features(df, categories, type_median_price) for s, df in flat.items()}
    y = {s: df["isReturned"].astype("uint8").to_numpy() for s, df in flat.items()}
    features = list(X["training"].columns)
    print(f"  training {X['training'].shape}, testing {X['testing'].shape}, {len(features)} features", flush=True)

    # Early-stopping validation set: random 10% of training events.
    rng = np.random.default_rng(42)
    is_valid = rng.random(len(X["training"])) < 0.10
    dtrain = xgb.DMatrix(X["training"][~is_valid], label=y["training"][~is_valid], feature_names=features)
    dvalid = xgb.DMatrix(X["training"][is_valid], label=y["training"][is_valid], feature_names=features)
    dtest = xgb.DMatrix(X["testing"], label=y["testing"], feature_names=features)

    print("Training XGBoost ...", flush=True)
    t_fit = time.time()
    history: dict = {}
    booster = xgb.train(PARAMS, dtrain, num_boost_round=MAX_ROUNDS, evals=[(dtrain, "train"), (dvalid, "valid")],
                        early_stopping_rounds=EARLY_STOPPING, evals_result=history, verbose_eval=100)
    fit_seconds = time.time() - t_fit
    best = booster.best_iteration
    booster = booster[: best + 1]

    # Evaluation on the held-out testing split.
    proba = booster.predict(dtest)
    pred = (proba >= THRESHOLD).astype("uint8")
    yt = y["testing"]
    tn, fp, fn, tp = confusion_matrix(yt, pred).ravel()
    fpr, tpr, _ = roc_curve(yt, proba)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 120).astype(int))
    metrics = {
        "roc_auc": roc_auc_score(yt, proba), "accuracy": accuracy_score(yt, pred),
        "precision": precision_score(yt, pred), "recall": recall_score(yt, pred), "f1": f1_score(yt, pred),
        "log_loss": log_loss(yt, proba), "brier": brier_score_loss(yt, proba),
        "baseline_accuracy": float(max(yt.mean(), 1 - yt.mean())),
    }
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}

    bins = np.linspace(0, 1, 11)
    which = np.clip(np.digitize(proba, bins) - 1, 0, 9)
    calibration = [
        {"bin": f"{bins[i]:.1f}-{bins[i + 1]:.1f}", "predicted": float(proba[which == i].mean()),
         "actual": float(yt[which == i].mean()), "count": int((which == i).sum())}
        for i in range(10) if (which == i).any()
    ]
    hist_counts, _ = np.histogram(proba, bins=20, range=(0, 1))

    test_flat = flat["testing"].assign(proba=proba, isReturned=yt)
    by_country = (test_flat.groupby("shippingCountry")
                  .agg(events=("proba", "size"), actual=("isReturned", "mean"), predicted=("proba", "mean"))
                  .reset_index().rename(columns={"shippingCountry": "segment"}))
    by_country["auc"] = [
        round(float(roc_auc_score(g["isReturned"], g["proba"])), 4)
        for _, g in test_flat.dropna(subset=["shippingCountry"]).groupby("shippingCountry")
    ]
    missing_rows = {
        "events with no customer row (testing)": round(float(X["testing"]["no_customer_row"].mean()), 4),
        "events with no product row (testing)": round(float(X["testing"]["no_product_row"].mean()), 4),
    }

    gain = booster.get_score(importance_type="total_gain")
    total_gain = sum(gain.values())
    importance = sorted(({"feature": f, "gain_share": round(g / total_gain, 5)} for f, g in gain.items()),
                        key=lambda r: -r["gain_share"])

    booster.save_model(args.out_dir / "model.json")
    metadata = {
        "model_name": "Return risk model",
        "version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": f"XGBoost {xgb.__version__} gradient-boosted trees (binary:logistic)",
        "target": "isReturned (1 = the customer returned the item)",
        "feature_set": "selected (notebook section 5): return-history features excluded to avoid leakage",
        "params": {k: v for k, v in PARAMS.items() if k != "eval_metric"},
        "best_iteration": int(best), "n_trees": int(best + 1), "fit_seconds": round(fit_seconds, 1),
        "threshold": THRESHOLD,
        "data": {
            "train_events": int((~is_valid).sum()), "valid_events": int(is_valid.sum()),
            "test_events": int(len(yt)),
            "train_return_rate": round(float(y["training"].mean()), 4),
            "test_return_rate": round(float(yt.mean()), 4),
            **missing_rows,
        },
        "metrics_test": metrics,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_curve": [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in keep],
        "calibration": calibration,
        "test_probability_histogram": hist_counts.tolist(),
        "by_country": by_country.round(4).to_dict(orient="records"),
        "learning_curve": {
            "train_auc": [round(v, 4) for v in history["train"]["auc"][: best + 1]],
            "valid_auc": [round(v, 4) for v in history["valid"]["auc"][: best + 1]],
        },
        "feature_importance": importance,
        "features": features,
        "categories": categories,
        "type_median_price": type_median_price,
        "inputs": summarise_inputs(train),
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print("Computing global SHAP summary ...", flush=True)
    shap_summary = compute_global(booster, features, X["testing"])
    (args.out_dir / "shap_global.json").write_text(json.dumps(shap_summary))
    print(json.dumps(metrics, indent=2))
    print(f"Done in {time.time() - t0:.0f}s, best iteration {best}. Saved to {args.out_dir}")


if __name__ == "__main__":
    main()
