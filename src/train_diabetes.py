"""
Train the Type 2 Diabetes risk model on the Pima Indians Diabetes Dataset.

Usage:
    python src/train_diabetes.py

Outputs:
    models/diabetes_model.joblib   -- trained XGBoost classifier
    models/diabetes_features.json  -- ordered list of feature names the
                                       model expects at inference time
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "pima_diabetes.csv"
MODEL_DIR = ROOT / "models"

COLUMNS = [
    "pregnancies",
    "glucose",
    "blood_pressure",
    "skin_thickness",
    "insulin",
    "bmi",
    "diabetes_pedigree",
    "age",
    "target",
]


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, header=None, names=COLUMNS)

    # Pima dataset encodes several missing measurements as 0, which is not
    # physiologically possible for these fields. Treat 0 as missing and
    # impute with the column median instead of silently keeping a bogus 0.
    zero_as_missing = [
        "glucose",
        "blood_pressure",
        "skin_thickness",
        "insulin",
        "bmi",
    ]
    for col in zero_as_missing:
        df[col] = df[col].astype(float)
        df.loc[df[col] == 0, col] = pd.NA
        df[col] = df[col].astype(float)
        df[col] = df[col].fillna(df[col].median())

    return df


def train() -> None:
    df = load_data()
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("=== Diabetes risk model — holdout performance ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print(f"ROC AUC:  {roc_auc_score(y_test, y_proba):.3f}")
    print(classification_report(y_test, y_pred, target_names=["No Diabetes", "Diabetes"]))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "diabetes_model.joblib")
    with open(MODEL_DIR / "diabetes_features.json", "w") as f:
        json.dump(list(X.columns), f, indent=2)

    print(f"\nSaved model to {MODEL_DIR / 'diabetes_model.joblib'}")


if __name__ == "__main__":
    train()
