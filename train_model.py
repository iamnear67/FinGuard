"""Train the FinGuard fraud detection model on standardized_DATA.CSV.csv with a 90/10 split."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from finguard_ml import FEATURE_COLUMNS, extract_features_df


def train(
    data_path: str | Path = "output/standardized_DATA.CSV.csv",
    model_out: str | Path = "models/finguard_fraud_model.joblib",
    metrics_out: str | Path = "models/training_metrics.json",
) -> dict:
    t0 = time.perf_counter()
    print(f"Loading standardised training data from {data_path}...")
    usecols = ["amount", "transaction_type", "payment_method", "counterparty_id", "is_fraud"]
    df = pd.read_csv(data_path, usecols=usecols)
    print(f"Loaded {len(df):,} rows in {time.perf_counter() - t0:.2f}s.")

    t_feat = time.perf_counter()
    X = extract_features_df(df)
    y = df["is_fraud"].to_numpy(dtype=np.int8)
    print(f"Extracted {X.shape[1]} features in {time.perf_counter() - t_feat:.2f}s.")

    # Stratified 90% train / 10% test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.10,
        random_state=42,
        stratify=y,
    )
    print(
        f"Split complete -> Train: {len(X_train):,} rows (fraud={int(y_train.sum()):,}) | "
        f"Test (10%): {len(X_test):,} rows (fraud={int(y_test.sum()):,})"
    )

    t_train = time.perf_counter()
    model = HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.08,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)
    train_secs = time.perf_counter() - t_train
    print(f"Model trained in {train_secs:.2f}s.")

    # Evaluate on the held-out 10% test set
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)

    cm = confusion_matrix(y_test, y_pred).tolist()
    roc_auc = float(roc_auc_score(y_test, y_prob))
    pr_auc = float(average_precision_score(y_test, y_prob))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))

    metrics = {
        "dataset": str(data_path),
        "total_rows": int(len(df)),
        "train_rows_90pct": int(len(X_train)),
        "test_rows_10pct": int(len(X_test)),
        "train_fraud_positives": int(y_train.sum()),
        "test_fraud_positives": int(y_test.sum()),
        "model_type": "HistGradientBoostingClassifier (class_weight='balanced')",
        "features": list(FEATURE_COLUMNS),
        "training_seconds": round(train_secs, 2),
        "test_metrics": {
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "precision_at_0.5": round(precision, 4),
            "recall_at_0.5": round(recall, 4),
            "f1_at_0.5": round(f1, 4),
            "confusion_matrix": {
                "tn": int(cm[0][0]),
                "fp": int(cm[0][1]),
                "fn": int(cm[1][0]),
                "tp": int(cm[1][1]),
            },
        },
        "classification_report": classification_report(
            y_test, y_pred, target_names=["Legitimate", "Fraud"], output_dict=True
        ),
    }

    model_path = Path(model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": list(FEATURE_COLUMNS), "metrics": metrics}, model_path)

    metrics_path = Path(metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Saved model to:", model_path)
    print("Saved metrics to:", metrics_path)
    print(json.dumps(metrics["test_metrics"], indent=2))
    return metrics


if __name__ == "__main__":
    train()
