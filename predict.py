#!/usr/bin/env python3
"""
LEGACY FILE - not used in the final pipeline.

This file uses -104 dBm for undetected signals and different scaling
from the final pipeline. Do not use it to reproduce the reported results.

Final pipeline: data_preparation/prepare_data.py (sentinel 100 to -110 dBm,
637 exact duplicates removed) and predict.py (scaler fit on training
rows only, stratified 80/20 split, seed 42).
"""
"""
Standalone prediction script for Wi-Fi indoor localization.

Run from the repository root, with no notebook and no Jupyter:

    python predict.py --input data_preparation/processed/validation_cleaned.csv \
        --output predictions.csv --model rf

    python predict.py --input my_new_scan.csv --output predictions.csv --model knn
    python predict.py --input my_new_scan.csv --output predictions.csv --model mlp
    python predict.py --input my_new_scan.csv --output predictions.csv --model zerorule

What it does, in the same order as model_implementation_tuning.ipynb:
  1. Loads data_preparation/processed/train_cleaned.csv (19,300 rows, 520 WAPs).
  2. Replaces the undetected-signal sentinel 100 with -110 dBm.
     NOTE: data_preparation/prepare_data.py and the tuning notebook use -110.
     preprocessing.py currently uses -104. This script follows -110, the
     convention the reported models were trained and evaluated with. Do not
     mix the two without re-running the evaluation.
  3. Splits the training file 80/20, stratified, random_state=42.
  4. Fits StandardScaler on the 80% train split ONLY, then transforms
     the input file with that same scaler. No scaler statistics leak
     from the input file.
  5. Trains the chosen model on that 80% split, using the tuned
     hyperparameters stored in the tuning notebook's outputs:
       - rf:  RandomForestClassifier(n_estimators=300, max_depth=None,
              max_features="log2", min_samples_split=2, random_state=42)
              Holdout: 91.09% accuracy, 0.8969 macro-F1
       - knn: KNeighborsClassifier(n_neighbors=1, metric="manhattan",
              weights="uniform")
              Holdout: 84.34% accuracy, 0.8209 macro-F1
       - mlp: 520 -> 512 -> 256 -> 128 -> 13, BatchNorm, ReLU, Dropout 0.2,
              weights loaded from best_mlp_weights.pt
              Holdout: 89.29% accuracy, 0.8876 macro-F1
       - zerorule: predicts the majority LOCATION_CLASS from training.
              Holdout: 3.60% accuracy, 0.0053 macro-F1
  6. Writes <output> with one row per input row:
     predicted_location_class, and confidence when the model provides
     probabilities (RF / k-NN predict_proba, MLP softmax).

Input file: a CSV with the 520 WAP columns (WAP001 ... WAP520).
  It may also contain LOCATION_CLASS, or BUILDINGID + FLOOR, in which
  case this script prints accuracy and macro-F1 for that file.
  It must NOT be expected to contain the training file itself.

No saved sklearn model is needed, because no RF / k-NN joblib exists
in the repo yet. Training on the fly is the reproducible fallback.
If the group later saves a model with joblib, add a --model-file
option and load it instead of retraining; do not change the
preprocessing or the scaler fit in this script without re-checking
the holdout numbers above.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

SENTINEL = 100
REPLACEMENT_DBM = -110
RANDOM_STATE = 42

# Expected holdout numbers from the README / tuning notebook, for the
# validation_cleaned.csv file (1,111 rows). Used only for the check
# printed at the end, not for training.
EXPECTED = {
    "zerorule": (3.60, 0.0053),
    "knn": (84.34, 0.8209),
    "rf": (91.09, 0.8969),
    "mlp": (89.29, 0.8876),
}


def find_repo_root() -> Path:
    """Find the repo root by walking up from this file.

    Works whether this file lives at the root (predict.py) or in
    src/ (src/predict.py), as long as data_preparation/ is below it.
    """
    here = Path(__file__).resolve()
    for candidate in [here.parent, *here.parents]:
        if (candidate / "data_preparation" / "processed" / "train_cleaned.csv").exists():
            return candidate
    # Fall back to the parent of src/, or the file's own folder.
    return here.parent.parent if here.parent.name == "src" else here.parent


def wap_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith("WAP")]
    if len(cols) != 520:
        raise ValueError(f"Expected 520 WAP columns, found {len(cols)}")
    return cols


def true_labels(df: pd.DataFrame) -> pd.Series | None:
    if "LOCATION_CLASS" in df.columns:
        return df["LOCATION_CLASS"]
    if {"BUILDINGID", "FLOOR"}.issubset(df.columns):
        return "B" + df["BUILDINGID"].astype(str) + "_F" + df["FLOOR"].astype(str)
    return None


def build_model(name: str):
    if name == "zerorule":
        # Defined inline so this script stays standalone: no import
        # from baselines.py is needed to run it.
        from sklearn.base import BaseEstimator, ClassifierMixin

        class ZeroRuleClassifier(BaseEstimator, ClassifierMixin):
            def fit(self, X, y):
                self.classes_, counts = np.unique(y, return_counts=True)
                self.majority_class_ = self.classes_[np.argmax(counts)]
                return self

            def predict(self, X):
                return np.array([self.majority_class_] * len(X))

        return ZeroRuleClassifier()
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=1, metric="manhattan", weights="uniform")
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            max_features="log2",
            min_samples_split=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    if name == "mlp":
        return None  # built in predict_with_mlp, after torch is imported
    raise ValueError(f"Unknown model: {name}")


def predict_with_mlp(X_input_scaled, y_train, weights_path: Path):
    try:
        import torch
        import torch.nn as nn
        from sklearn.preprocessing import LabelEncoder
    except ImportError as exc:  # pragma: no cover - environment error
        raise SystemExit(
            "MLP needs torch, which is in requirements.txt. "
            "Run: python -m pip install -r requirements.txt"
        ) from exc

    le = LabelEncoder()
    y_train_idx = le.fit_transform(y_train)

    class IndoorLocalizationMLP(nn.Module):
        def __init__(self, input_dim=520, num_classes=13, dropout_rate=0.2):
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(input_dim, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(512, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(128, 13),
            )

        def forward(self, x):
            return self.network(x)

    if not weights_path.exists():
        raise SystemExit(f"MLP weights not found: {weights_path}")

    model = IndoorLocalizationMLP()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.eval()

    with torch.no_grad():
        logits = model(torch.tensor(X_input_scaled, dtype=torch.float32))
        probs = torch.softmax(logits, dim=1).numpy()
    pred_idx = probs.argmax(axis=1)
    return le.inverse_transform(pred_idx), probs.max(axis=1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV with 520 WAP columns to predict")
    parser.add_argument("--output", required=True, help="Where to write predictions CSV")
    parser.add_argument(
        "--model", default="rf", choices=["rf", "knn", "mlp", "zerorule"],
        help="Model to use (default: rf, the best holdout model)",
    )
    parser.add_argument(
        "--train-data", default=None,
        help="Training CSV, default: data_preparation/processed/train_cleaned.csv",
    )
    parser.add_argument(
        "--weights", default=None,
        help="MLP weights, default: best_mlp_weights.pt (mlp only)",
    )
    args = parser.parse_args(argv)

    root = find_repo_root()
    train_path = Path(args.train_data) if args.train_data else (
        root / "data_preparation" / "processed" / "train_cleaned.csv"
    )
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not train_path.exists():
        print(f"Training file not found: {train_path}", file=sys.stderr)
        print("From the repo root, run: python data_preparation/prepare_data.py", file=sys.stderr)
        return 2
    if not input_path.exists():
        print(f"Input file not found: {input_path}", file=sys.stderr)
        return 2

    train_df = pd.read_csv(train_path)
    input_df = pd.read_csv(input_path)
    cols = wap_columns(train_df)

    missing = [c for c in cols if c not in input_df.columns]
    if missing:
        print(f"Input is missing {len(missing)} WAP columns, e.g. {missing[:5]}", file=sys.stderr)
        return 2

    # Sentinel handling, matching the cleaned training data.
    X_raw = train_df[cols].replace(SENTINEL, REPLACEMENT_DBM)
    y_raw = train_df["LOCATION_CLASS"]
    X_in_raw = input_df[cols].replace(SENTINEL, REPLACEMENT_DBM)

    # Replicate the tuning notebook exactly: stratified 80/20 split,
    # scaler fit on the 80% train split only.
    X_train, _X_test, y_train, _y_test = train_test_split(
        X_raw, y_raw, test_size=0.2, random_state=RANDOM_STATE, stratify=y_raw
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_in_scaled = scaler.transform(X_in_raw)

    print(f"Train file: {train_path}  shape={train_df.shape}")
    print(f"Input file: {input_path}  rows={len(input_df)}  features={len(cols)}")
    print(f"Model: {args.model}  (scaler fit on {X_train_scaled.shape[0]} train rows only)")

    if args.model == "mlp":
        weights = Path(args.weights) if args.weights else root / "best_mlp_weights.pt"
        preds, confidence = predict_with_mlp(X_in_scaled, y_train, weights)
    else:
        model = build_model(args.model)
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_in_scaled)
        if hasattr(model, "predict_proba"):
            confidence = model.predict_proba(X_in_scaled).max(axis=1)
        else:
            confidence = np.full(len(preds), np.nan)

    out = pd.DataFrame({
        "predicted_location_class": preds,
        "confidence": confidence,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    print(f"Wrote {len(out)} predictions to {output_path}")

    y_true = true_labels(input_df)
    if y_true is not None:
        acc = accuracy_score(y_true, preds) * 100
        macro_f1 = f1_score(y_true, preds, average="macro")
        print(f"Accuracy: {acc:.2f}%   Macro-F1: {macro_f1:.4f}")
        if args.model in EXPECTED:
            exp_acc, exp_f1 = EXPECTED[args.model]
            print(f"Expected on validation_cleaned.csv: {exp_acc:.2f}% / {exp_f1:.4f}")
            if abs(acc - exp_acc) > 1.0:
                print(
                    "Warning: accuracy is more than 1 point from the README value. "
                    "Check that the input is the cleaned validation file, and that "
                    "the -110 sentinel convention was used.",
                    file=sys.stderr,
                )
    else:
        print("No LOCATION_CLASS / BUILDINGID+FLOOR in input, so no accuracy printed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
