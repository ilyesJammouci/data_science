"""Model training shared by train.py (pickles on disk) and the admin "Train from CSV" feature.

`train_model` takes flat frames (one row per event: the RAW_INPUTS columns + isReturned) and
writes model.json, metadata.json and shap_global.json into an output folder.

`parse_training_csv` turns an uploaded CSV into such a frame, `apply_filters` keeps the rows
the admin chose (country, product type, brand, price, unknown customers, implausible birth
years, date range), and `TrainingJob` runs one training at a time in a background thread,
then swaps the new model in, keeping the old one in models/previous.
"""
from __future__ import annotations

import io
import json
import shutil
import threading
import time
import traceback
from collections import OrderedDict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

from .explain import compute_global
from .features import CATEGORICAL_COLUMNS, CUSTOMER_INPUTS, RAW_INPUTS, build_features, clean_birth_year

TARGET = "isReturned"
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
MODEL_FILES = ("model.json", "metadata.json", "shap_global.json")

# Uploaded CSVs
MIN_ROWS = 200
MIN_PER_CLASS = 20
TEST_SHARE = 0.2
TEST_SHARE_RANGE = (0.1, 0.3)
THRESHOLD_RANGE = (0.05, 0.95)
KEEP_UPLOADS = 3
NUMERIC_INPUTS = ["yearOfBirth", "salesPerCustomer", "avgGbpPrice", "avgDiscountValue", "salesPerProduct"]
BOOL_INPUTS = ["isMale", "premier"]
TRUE_TEXT = {"1", "true", "yes", "y", "t", "male", "m"}
FALSE_TEXT = {"0", "false", "no", "n", "f", "female"}


class CsvError(ValueError):
    """The uploaded CSV cannot be used; the message lists every problem found."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def rename_categories(df: pd.DataFrame) -> pd.DataFrame:
    for col, names in CATEGORY_RENAMES.items():
        if col in df.columns:
            df[col] = df[col].replace(names)
    return df


# ---------------------------------------------------------------------------------------------
# CSV upload
# ---------------------------------------------------------------------------------------------
def _to_bool(series: pd.Series, col: str, problems: list[str]) -> pd.Series:
    """0/1, true/false, yes/no (and male/female for isMale) -> 1.0/0.0; blank -> missing."""
    text = series.astype("string").str.strip().str.lower()
    text = text.str.replace(r"\.0$", "", regex=True)
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out[text.isin(TRUE_TEXT)] = 1.0
    out[text.isin(FALSE_TEXT)] = 0.0
    bad = text.notna() & (text != "") & out.isna()
    if bad.any():
        examples = ", ".join(sorted(set(series[bad].astype(str)))[:3])
        problems.append(f"{col}: {int(bad.sum())} values are not true/false or 0/1 (e.g. {examples})")
    return out


def _date_columns(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Extra (non-required) columns that hold dates, parsed to naive UTC timestamps."""
    found = {}
    for col in df.columns:
        if col in RAW_INPUTS or col == TARGET or pd.api.types.is_numeric_dtype(df[col]):
            continue
        values = df[col].dropna().astype(str).str.strip()
        values = values[values != ""]
        if values.empty:
            continue
        sample = pd.to_datetime(values.head(500), errors="coerce", utc=True, format="mixed")
        if sample.notna().mean() < 0.9:
            continue
        parsed = pd.to_datetime(df[col], errors="coerce", utc=True)
        if parsed.notna().sum() < 0.9 * len(values):          # inconsistent formats: parse one by one
            parsed = pd.to_datetime(df[col], errors="coerce", utc=True, format="mixed")
        found[col] = parsed.dt.tz_localize(None)
    return found


def parse_training_csv(data: bytes) -> tuple[pd.DataFrame, list[str]]:
    """Parse and type-check an uploaded CSV.

    Returns a frame with RAW_INPUTS + isReturned (+ any date columns found) and the date column names.
    Row-count checks happen later, after filtering (see `trainable_problems`).
    """
    try:
        df = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
    except Exception as exc:  # pandas raises several types for unreadable files
        raise CsvError([f"could not read the file as CSV: {exc}"]) from exc
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in RAW_INPUTS + [TARGET] if c not in df.columns]
    if missing:
        raise CsvError([f"missing column{'s' if len(missing) > 1 else ''}: {', '.join(missing)}. "
                        f"Required: {', '.join(RAW_INPUTS + [TARGET])}"])
    dates = _date_columns(df)
    df = df[RAW_INPUTS + [TARGET]].copy()
    problems: list[str] = []

    target = _to_bool(df[TARGET], TARGET, problems)
    if target.isna().any():
        problems.append(f"{TARGET}: {int(target.isna().sum())} rows have no value (it must be 0 or 1 on every row)")
    df[TARGET] = target

    for col in BOOL_INPUTS:
        df[col] = _to_bool(df[col], col, problems)
    for col in NUMERIC_INPUTS:
        raw = df[col]
        num = pd.to_numeric(raw, errors="coerce")
        bad = raw.notna() & (raw.astype(str).str.strip() != "") & num.isna()
        if bad.any():
            examples = ", ".join(sorted(set(raw[bad].astype(str)))[:3])
            problems.append(f"{col}: {int(bad.sum())} values are not numbers (e.g. {examples})")
        if num.notna().sum() == 0:
            problems.append(f"{col}: the column has no values")
        df[col] = num
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("string").str.strip().replace("", pd.NA).astype(object)
        df[col] = df[col].where(df[col].notna(), np.nan)
        if df[col].notna().sum() == 0:
            problems.append(f"{col}: the column has no values")
    rename_categories(df)
    if problems:
        raise CsvError(problems)
    df[TARGET] = df[TARGET].astype("uint8")
    for col, values in dates.items():
        df[col] = values
    return df.reset_index(drop=True), list(dates)


def trainable_problems(df: pd.DataFrame) -> list[str]:
    """Why these rows are too few to train and test a model (empty when they are enough)."""
    n = len(df)
    positives = int(df[TARGET].sum()) if n else 0
    problems = []
    if n < MIN_ROWS:
        problems.append(f"{n:,} rows are left; at least {MIN_ROWS} are needed to train and test a model")
    if min(positives, n - positives) < MIN_PER_CLASS:
        problems.append(f"{TARGET} needs at least {MIN_PER_CLASS} returned (1) and {MIN_PER_CLASS} kept (0) rows; "
                        f"there are {positives:,} returned and {n - positives:,} kept")
    return problems


def read_training_csv(data: bytes) -> pd.DataFrame:
    """Parse an uploaded CSV and check it has enough rows to train on (no filters)."""
    df, _ = parse_training_csv(data)
    problems = trainable_problems(df)
    if problems:
        raise CsvError(problems)
    return df


def unknown_customer_mask(df: pd.DataFrame) -> pd.Series:
    """Rows where every customer cell is blank (the purchase has no customer record)."""
    return df[CUSTOMER_INPUTS].isna().all(axis=1)


def bad_birth_year_mask(df: pd.DataFrame) -> pd.Series:
    """Rows with a birth year that is the 1900 placeholder or outside 1920-2005 (blank years are fine)."""
    return df["yearOfBirth"].notna() & clean_birth_year(df["yearOfBirth"]).isna()


def summarise_upload(df: pd.DataFrame, date_columns: list[str]) -> dict:
    """What the filter panel needs: categories with counts, price range, counts of droppable rows, dates."""
    price = df["avgGbpPrice"].dropna()
    return {
        "rows": int(len(df)),
        "returned": int(df[TARGET].sum()),
        "return_rate": round(float(df[TARGET].mean()), 4),
        "categories": {col: [{"value": str(v), "count": int(c)} for v, c in df[col].value_counts().items()]
                       for col in CATEGORICAL_COLUMNS},
        "price": {"min": round(float(price.min()), 2), "max": round(float(price.max()), 2)} if len(price) else None,
        "no_price_rows": int(df["avgGbpPrice"].isna().sum()),
        "unknown_customers": int(unknown_customer_mask(df).sum()),
        "bad_birth_years": int(bad_birth_year_mask(df).sum()),
        "date_columns": [{"name": c, "min": df[c].min().date().isoformat(), "max": df[c].max().date().isoformat(),
                          "missing": int(df[c].isna().sum())} for c in date_columns if df[c].notna().any()],
    }


def _as_date(value) -> date | None:
    if value in (None, ""):
        return None
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def apply_filters(df: pd.DataFrame, filters: dict | None, date_columns: list[str]) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Keep the rows the admin chose. Returns (rows, problems with the filters, human-readable summary).

    filters keys (all optional): shippingCountry / productType / brandDesc (values to keep),
    min_price, max_price, drop_unknown_customers, drop_bad_birth_years, date_column, date_from, date_to.
    """
    filters = filters or {}
    keep = pd.Series(True, index=df.index)
    problems: list[str] = []
    applied: list[str] = []

    for col in CATEGORICAL_COLUMNS:
        values = filters.get(col)
        if values is None:
            continue
        if not values:
            problems.append(f"{col}: choose at least one value")
            continue
        keep &= df[col].isin(values)
        applied.append(f"{col} in {', '.join(map(str, values))}")

    lo, hi = filters.get("min_price"), filters.get("max_price")
    if lo is not None and hi is not None and lo > hi:
        problems.append(f"price: the minimum (£{lo:g}) is above the maximum (£{hi:g})")
    elif lo is not None or hi is not None:
        price = df["avgGbpPrice"]
        keep &= price.notna() & price.between(-np.inf if lo is None else lo, np.inf if hi is None else hi)
        applied.append(f"price £{'' if lo is None else f'{lo:g}'}–{'' if hi is None else f'{hi:g}'} (rows without a price removed)")

    if filters.get("drop_unknown_customers"):
        keep &= ~unknown_customer_mask(df)
        applied.append("unknown customers removed")
    if filters.get("drop_bad_birth_years"):
        keep &= ~bad_birth_year_mask(df)
        applied.append("implausible birth years removed")

    col = filters.get("date_column")
    try:
        d_from, d_to = _as_date(filters.get("date_from")), _as_date(filters.get("date_to"))
    except ValueError:
        problems.append("dates must be in YYYY-MM-DD form")
        d_from = d_to = None
    if col:
        if col not in date_columns:
            problems.append(f"'{col}' is not a date column in this file")
        elif d_from and d_to and d_from > d_to:
            problems.append(f"dates: the start ({d_from}) is after the end ({d_to})")
        elif d_from or d_to:
            when = df[col]
            mask = when.notna()
            if d_from:
                mask &= when >= pd.Timestamp(d_from)
            if d_to:
                mask &= when < pd.Timestamp(d_to + timedelta(days=1))
            keep &= mask
            applied.append(f"{col} from {d_from or 'start'} to {d_to or 'end'}")
    elif d_from or d_to:
        problems.append("choose which date column the date range applies to")

    return df[keep].reset_index(drop=True), problems, applied


def split_train_test(df: pd.DataFrame, test_share: float = TEST_SHARE, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Stratified random split, so both parts keep the file's return rate."""
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(df), dtype=bool)
    for label in (0, 1):
        idx = np.flatnonzero(df[TARGET].to_numpy() == label)
        is_test[rng.choice(idx, size=max(1, round(len(idx) * test_share)), replace=False)] = True
    return {"training": df[~is_test].reset_index(drop=True), "testing": df[is_test].reset_index(drop=True)}


def template_csv() -> str:
    """A small example file showing the expected columns and value formats."""
    rows = [
        {"yearOfBirth": 1993, "isMale": 0, "premier": 0, "shippingCountry": "Country_G", "salesPerCustomer": 12,
         "productType": "productType_B", "brandDesc": "Brand_K", "avgGbpPrice": 19.69, "avgDiscountValue": 17.27,
         "salesPerProduct": 60, TARGET: 0},
        {"yearOfBirth": 1982, "isMale": 1, "premier": 0, "shippingCountry": "Country_B", "salesPerCustomer": 5,
         "productType": "productType_B", "brandDesc": "Brand_C", "avgGbpPrice": 89.52, "avgDiscountValue": 17.27,
         "salesPerProduct": 300, TARGET: 1},
        # unknown customer: customer cells left blank
        {"productType": "productType_A", "brandDesc": "Brand_A", "avgGbpPrice": 25.0, "avgDiscountValue": 0,
         "salesPerProduct": 40, TARGET: 0},
    ]
    cols = RAW_INPUTS + [TARGET]
    lines = [",".join(cols)] + [",".join(str(r.get(c, "")) for c in cols) for r in rows]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------
def summarise_inputs(flat: pd.DataFrame) -> dict:
    """Ranges and defaults for the form, from training rows that have the value."""
    numeric = {}
    for col in NUMERIC_INPUTS:
        values = clean_birth_year(flat[col]) if col == "yearOfBirth" else pd.to_numeric(flat[col], errors="coerce")
        values = values.dropna()
        q = values.quantile([0.01, 0.5, 0.99])
        numeric[col] = {"min": float(values.min()), "max": float(values.max()),
                        "p01": float(q[0.01]), "median": float(q[0.5]), "p99": float(q[0.99])}
    binary = {col: float(pd.to_numeric(flat[col], errors="coerce").dropna().mean()) for col in BOOL_INPUTS}
    shares = {col: flat[col].value_counts(normalize=True).round(4).to_dict() for col in CATEGORICAL_COLUMNS}
    return {"numeric": numeric, "binary_share": binary, "category_share": shares}


def _safe_auc(y, p) -> float | None:
    return round(float(roc_auc_score(y, p)), 4) if len(np.unique(y)) == 2 else None


def train_model(flat: dict[str, pd.DataFrame], out_dir: Path, log: Callable[[str], None] = print,
                source: str = "pickles", max_rounds: int = MAX_ROUNDS, threshold: float = THRESHOLD,
                options: dict | None = None) -> dict:
    """Train on flat["training"], evaluate on flat["testing"], write the model files. Returns test metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train = flat["training"]
    categories = {col: sorted(train[col].dropna().unique().tolist()) for col in CATEGORICAL_COLUMNS}
    type_median_price = (train.groupby("productType")["avgGbpPrice"].median().dropna().astype(float).to_dict())

    X = {s: build_features(df, categories, type_median_price) for s, df in flat.items()}
    y = {s: df[TARGET].astype("uint8").to_numpy() for s, df in flat.items()}
    features = list(X["training"].columns)
    log(f"Training {X['training'].shape[0]:,} rows, testing {X['testing'].shape[0]:,} rows, {len(features)} features")

    # Early-stopping validation set: random 10% of training events.
    rng = np.random.default_rng(42)
    is_valid = rng.random(len(X["training"])) < 0.10
    if len(np.unique(y["training"][is_valid])) < 2:      # tiny files: make sure both classes are in it
        is_valid[np.flatnonzero(y["training"] == 0)[0]] = is_valid[np.flatnonzero(y["training"] == 1)[0]] = True
    dtrain = xgb.DMatrix(X["training"][~is_valid], label=y["training"][~is_valid], feature_names=features)
    dvalid = xgb.DMatrix(X["training"][is_valid], label=y["training"][is_valid], feature_names=features)
    dtest = xgb.DMatrix(X["testing"], label=y["testing"], feature_names=features)

    log("Training XGBoost (early stopping on a 10% validation split) ...")
    t_fit = time.time()
    history: dict = {}

    class Progress(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            if epoch % 50 == 0:
                log(f"  round {epoch}: validation AUC {evals_log['valid']['auc'][-1]:.4f}")
            return False

    booster = xgb.train(PARAMS, dtrain, num_boost_round=max_rounds, evals=[(dtrain, "train"), (dvalid, "valid")],
                        early_stopping_rounds=EARLY_STOPPING, evals_result=history, verbose_eval=False,
                        callbacks=[Progress()])
    fit_seconds = time.time() - t_fit
    best = booster.best_iteration
    booster = booster[: best + 1]
    log(f"Stopped at round {best} after {fit_seconds:.1f}s")

    log("Evaluating on the testing split ...")
    proba = booster.predict(dtest)
    pred = (proba >= threshold).astype("uint8")
    yt = y["testing"]
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(yt, proba)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 120).astype(int))
    metrics = {
        "roc_auc": roc_auc_score(yt, proba), "accuracy": accuracy_score(yt, pred),
        "precision": precision_score(yt, pred, zero_division=0), "recall": recall_score(yt, pred, zero_division=0),
        "f1": f1_score(yt, pred, zero_division=0),
        "log_loss": log_loss(yt, proba, labels=[0, 1]), "brier": brier_score_loss(yt, proba),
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

    test_flat = flat["testing"].assign(proba=proba, **{TARGET: yt})
    by_country = [
        {"segment": country, "events": int(len(g)), "actual": round(float(g[TARGET].mean()), 4),
         "predicted": round(float(g["proba"].mean()), 4), "auc": _safe_auc(g[TARGET], g["proba"])}
        for country, g in test_flat.dropna(subset=["shippingCountry"]).groupby("shippingCountry")
    ]
    missing_rows = {
        "events with no customer row (testing)": round(float(X["testing"]["no_customer_row"].mean()), 4),
        "events with no product row (testing)": round(float(X["testing"]["no_product_row"].mean()), 4),
    }

    gain = booster.get_score(importance_type="total_gain")
    total_gain = sum(gain.values()) or 1.0
    importance = sorted(({"feature": f, "gain_share": round(g / total_gain, 5)} for f, g in gain.items()),
                        key=lambda r: -r["gain_share"])

    booster.save_model(out_dir / "model.json")
    now = datetime.now(timezone.utc)
    metadata = {
        "model_name": "Return risk model",
        "version": now.strftime("%Y%m%d-%H%M%S"),
        "trained_at": now.isoformat(timespec="seconds"),
        "source": source,
        "algorithm": f"XGBoost {xgb.__version__} gradient-boosted trees (binary:logistic)",
        "target": "isReturned (1 = the customer returned the item)",
        "feature_set": "selected (notebook section 5): return-history features excluded to avoid leakage",
        "params": {k: v for k, v in PARAMS.items() if k != "eval_metric"},
        "best_iteration": int(best), "n_trees": int(best + 1), "fit_seconds": round(fit_seconds, 1),
        "threshold": threshold,
        "training_options": options or {},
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
        "by_country": by_country,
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
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    log("Computing global SHAP summary ...")
    shap_summary = compute_global(booster, features, X["testing"])
    (out_dir / "shap_global.json").write_text(json.dumps(shap_summary))
    log(f"Test ROC AUC {metrics['roc_auc']:.4f}, accuracy {metrics['accuracy']:.4f} at threshold {threshold:g}")
    return metrics


# ---------------------------------------------------------------------------------------------
# Background job (admin upload)
# ---------------------------------------------------------------------------------------------
class TrainingBusy(RuntimeError):
    pass


class TrainingJob:
    """Runs one CSV training at a time in a background thread.

    On success the new files replace those in model_dir (the old ones go to model_dir/previous)
    and `on_success` is called so the app can load the new model. On failure model_dir is untouched.
    """

    def __init__(self, model_dir: Path, work_dir: Path, on_success: Callable[[], None]):
        self.model_dir = model_dir
        self.work_dir = work_dir
        self.on_success = on_success
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._uploads: OrderedDict[str, dict] = OrderedDict()     # newest last, at most KEEP_UPLOADS
        self.state: dict = {"status": "idle"}

    def status(self) -> dict:
        with self._lock:
            state = {**self.state, "log": list(self.state.get("log", []))}
        state["previous_available"] = all((self.model_dir / "previous" / f).exists() for f in MODEL_FILES[:2])
        return state

    def running(self) -> bool:
        return self.state.get("status") == "running"

    def _log(self, line: str) -> None:
        stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
        with self._lock:
            self.state["log"].append(f"{stamp}  {line}")

    # -- step 1: upload ------------------------------------------------------------------------
    def add_upload(self, data: bytes, filename: str) -> dict:
        """Parse and keep an uploaded CSV (errors raise CsvError). Returns its id and a summary for the filters."""
        df, date_columns = parse_training_csv(data)
        upload_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        folder = self.work_dir / upload_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "upload.csv").write_bytes(data)
        with self._lock:
            self._uploads[upload_id] = {"df": df, "date_columns": date_columns, "filename": filename, "folder": folder}
            while len(self._uploads) > KEEP_UPLOADS:
                self._uploads.popitem(last=False)
        return {"upload_id": upload_id, "filename": filename, **summarise_upload(df, date_columns)}

    def _upload(self, upload_id: str) -> dict:
        with self._lock:
            upload = self._uploads.get(upload_id)
        if upload is None:
            raise KeyError("This upload is no longer available; choose the file again")
        return upload

    # -- step 2: preview the filters -------------------------------------------------------------
    def preview(self, upload_id: str, filters: dict | None, test_share: float = TEST_SHARE) -> dict:
        upload = self._upload(upload_id)
        rows, problems, applied = apply_filters(upload["df"], filters, upload["date_columns"])
        problems = problems or trainable_problems(rows)
        n, returned = len(rows), int(rows[TARGET].sum()) if len(rows) else 0
        return {"rows": n, "total_rows": int(len(upload["df"])), "returned": returned, "kept": n - returned,
                "return_rate": round(returned / n, 4) if n else None,
                "test_rows": round(n * test_share), "train_rows": n - round(n * test_share),
                "filters_applied": applied, "problems": problems, "ok": not problems}

    # -- step 3: train ---------------------------------------------------------------------------
    def start(self, upload_id: str, filters: dict | None = None, test_share: float = TEST_SHARE,
              threshold: float = THRESHOLD, max_rounds: int = MAX_ROUNDS) -> dict:
        """Filter the upload and train on it in the background (bad filters / too few rows raise CsvError)."""
        if not TEST_SHARE_RANGE[0] <= test_share <= TEST_SHARE_RANGE[1]:
            raise CsvError([f"test share must be between {TEST_SHARE_RANGE[0]:.0%} and {TEST_SHARE_RANGE[1]:.0%}"])
        if not THRESHOLD_RANGE[0] <= threshold <= THRESHOLD_RANGE[1]:
            raise CsvError([f"decision threshold must be between {THRESHOLD_RANGE[0]} and {THRESHOLD_RANGE[1]}"])
        upload = self._upload(upload_id)
        rows, problems, applied = apply_filters(upload["df"], filters, upload["date_columns"])
        problems = problems or trainable_problems(rows)
        if problems:
            raise CsvError(problems)
        with self._lock:
            if self.state.get("status") == "running":
                raise TrainingBusy("A training run is already in progress")
            self.state = {
                "status": "running", "run_id": upload_id, "filename": upload["filename"], "rows": int(len(rows)),
                "total_rows": int(len(upload["df"])), "return_rate": round(float(rows[TARGET].mean()), 4),
                "test_share": test_share, "threshold": threshold, "filters_applied": applied,
                "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "finished_at": None, "metrics": None, "error": None, "log": [],
            }
        options = {"filename": upload["filename"], "rows_in_file": int(len(upload["df"])), "rows_used": int(len(rows)),
                   "filters": filters or {}, "filters_applied": applied, "test_share": test_share, "threshold": threshold}
        self._thread = threading.Thread(target=self._run, args=(rows, upload["folder"], options, max_rounds), daemon=True)
        self._thread.start()
        return self.status()

    def start_csv(self, data: bytes, filename: str, **kwargs) -> dict:
        """Upload and train in one call, with no filters."""
        if self.running():
            raise TrainingBusy("A training run is already in progress")
        return self.start(self.add_upload(data, filename)["upload_id"], **kwargs)

    def wait(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    def _run(self, df: pd.DataFrame, folder: Path, options: dict, max_rounds: int) -> None:
        try:
            self._log(f"Using {len(df):,} of {options['rows_in_file']:,} rows from {options['filename']} "
                      f"({df[TARGET].mean():.1%} returned)")
            for line in options["filters_applied"]:
                self._log(f"  filter: {line}")
            self._log(f"Test share {options['test_share']:.0%}, decision threshold {options['threshold']:g}")
            flat = split_train_test(df.drop(columns=[c for c in df.columns if c not in RAW_INPUTS + [TARGET]]),
                                    test_share=options["test_share"])
            out = folder / "model"
            metrics = train_model(flat, out, log=self._log, source=f"CSV upload: {options['filename']}",
                                  max_rounds=max_rounds, threshold=options["threshold"], options=options)
            from .model import ReturnModel
            ReturnModel(out)                                # make sure it loads before it replaces anything
            self._log("Activating the new model (the previous one is kept in models/previous) ...")
            self._install(out)
            self.on_success()
            self._finish("succeeded", metrics=metrics)
            self._log("Done. The app now serves the new model.")
        except Exception as exc:
            self._log("Failed: " + "".join(traceback.format_exception_only(exc)).strip())
            self._finish("failed", error=str(exc))

    def _finish(self, status: str, metrics: dict | None = None, error: str | None = None) -> None:
        with self._lock:
            self.state.update(status=status, metrics=metrics, error=error,
                              finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def _install(self, new_dir: Path) -> None:
        backup = self.model_dir / "previous"
        if all((self.model_dir / f).exists() for f in MODEL_FILES[:2]):
            backup.mkdir(parents=True, exist_ok=True)
            for f in MODEL_FILES:
                (backup / f).unlink(missing_ok=True)
                if (self.model_dir / f).exists():
                    shutil.copy2(self.model_dir / f, backup / f)
        for f in MODEL_FILES:
            if (new_dir / f).exists():
                shutil.copy2(new_dir / f, self.model_dir / f)

    def restore_previous(self) -> None:
        """Swap the current model files with those in model_dir/previous."""
        with self._lock:
            if self.state.get("status") == "running":
                raise TrainingBusy("Wait for the training run to finish")
        backup = self.model_dir / "previous"
        if not all((backup / f).exists() for f in MODEL_FILES[:2]):
            raise FileNotFoundError("No previous model to restore")
        swap = self.work_dir / "swap"
        shutil.rmtree(swap, ignore_errors=True)
        swap.mkdir(parents=True)
        for f in MODEL_FILES:
            if (self.model_dir / f).exists():
                shutil.copy2(self.model_dir / f, swap / f)
        for f in MODEL_FILES:
            (self.model_dir / f).unlink(missing_ok=True)
            if (backup / f).exists():
                shutil.copy2(backup / f, self.model_dir / f)
            (backup / f).unlink(missing_ok=True)
            if (swap / f).exists():
                shutil.copy2(swap / f, backup / f)
        shutil.rmtree(swap, ignore_errors=True)
        self.on_success()
