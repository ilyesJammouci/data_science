"""Compute the global SHAP summary for the trained model -> models/shap_global.json.

Usage:
    python shap_global.py --data-dir path/to/dataset

train.py runs this automatically after training; use this script to refresh it on its own.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from returns_app.explain import compute_global
from returns_app.features import build_features
from returns_app.model import ReturnModel
from train import flatten

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "dataset")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--sample", type=int, default=5000)
    args = parser.parse_args()
    model = ReturnModel(args.model_dir)
    flat = flatten(args.data_dir, "testing")
    X = build_features(flat, model.categories, model.type_median_price)
    summary = compute_global(model.booster, model.features, X, sample=args.sample)
    (args.model_dir / "shap_global.json").write_text(json.dumps(summary))
    top = ", ".join(f"{r['label']} {r['mean_abs_shap']:.3f}" for r in summary["by_input"][:5])
    print(f"Global SHAP on {summary['n_rows']:,} testing events. Top inputs (mean |SHAP|): {top}")


if __name__ == "__main__":
    main()
