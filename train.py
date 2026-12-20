"""Train the return-prediction model and write models/model.json + models/metadata.json.

Usage:
    python train.py --data-dir path/to/dataset

The data directory holds the six pickles used by Copy_of_analysis.ipynb
(customer_nodes_*.p, product_nodes_*.p, event_table_*.p for training and testing).
The model trains on the training split and is evaluated on the testing split.

The same training also runs from the admin console ("Training" tab) on an uploaded CSV;
the shared code is in returns_app/training.py.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from returns_app.features import CUSTOMER_INPUTS, PRODUCT_INPUTS
from returns_app.training import rename_categories, train_model

ROOT = Path(__file__).resolve().parent


def load(data_dir: Path, name: str, split: str) -> pd.DataFrame:
    return rename_categories(pd.read_pickle(data_dir / f"{name}_{split}.p"))


def flatten(data_dir: Path, split: str) -> pd.DataFrame:
    """One row per (deduplicated) event with the raw customer and product inputs joined on."""
    events = load(data_dir, "event_table", split).drop_duplicates()
    customers = load(data_dir, "customer_nodes", split)[["hash(customerId)"] + CUSTOMER_INPUTS]
    products = load(data_dir, "product_nodes", split)[["hash(variantID)"] + PRODUCT_INPUTS]
    return (events.merge(customers, on="hash(customerId)", how="left")
                  .merge(products, on="hash(variantID)", how="left"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "dataset")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    t0 = time.time()

    print("Loading and flattening ...", flush=True)
    flat = {split: flatten(args.data_dir, split) for split in ("training", "testing")}
    metrics = train_model(flat, args.out_dir, log=lambda s: print(s, flush=True), source=f"pickles: {args.data_dir}")
    print(json.dumps(metrics, indent=2))
    print(f"Done in {time.time() - t0:.0f}s. Saved to {args.out_dir}")


if __name__ == "__main__":
    main()
