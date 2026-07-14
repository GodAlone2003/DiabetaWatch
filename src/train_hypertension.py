"""
Train the Hypertension / cardiovascular risk model on the UCI Heart
Disease Dataset (Cleveland subset, 303 patients, 14 attributes).

Usage:
    python src/train_hypertension.py

Outputs:
    models/hypertension_model.joblib
    models/hypertension_features.json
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
DATA_PATH = ROOT / "data" / "heart.csv"
MODEL_DIR = ROOT / "models"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    # Standardise column naming style with the rest of the project.
    df = df.rename(columns={"target": "target"})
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

    print("=== Hypertension / CV risk model — holdout performance ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print(f"ROC AUC:  {roc_auc_score(y_test, y_proba):.3f}")
    print(classification_report(y_test, y_pred, target_names=["Low/No Risk", "At Risk"]))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "hypertension_model.joblib")
    with open(MODEL_DIR / "hypertension_features.json", "w") as f:
        json.dump(list(X.columns), f, indent=2)

    print(f"\nSaved model to {MODEL_DIR / 'hypertension_model.joblib'}")


if __name__ == "__main__":
    train()
