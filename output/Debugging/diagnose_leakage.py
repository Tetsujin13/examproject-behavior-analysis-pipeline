"""
Leakage diagnostic for the D&D narrative ML pipeline.

Trains the same Random Forest and SVM models the main pipeline uses, but
progressively removes suspected leakage features and reports how F1 changes.

Run from anywhere. Just point RAW_PROCESSED_CSV at your processed file.

Usage:
    python diagnose_leakage.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# Edit this if your processed CSV lives elsewhere.
RAW_PROCESSED_CSV = Path(
    r"C:\Users\steff\PycharmProjects\ExamProject\data_pipeline\data\processed\processed_events.csv"
)

TARGET_COL = "outcome_label"

# Same as your pipeline's DROP_COLS.
BASE_DROP_COLS = {
    "run_id",
    "generation_mode",
    "session_id",
    "conversation_id",
    "scene_id",
    "agent_id",
    "turn_index",
    "action_text",
    "dm_narrative",
    "agent_utterance",
    "roll_type",
    "skill_used",
    "rule_refs",
    "timestamp_utc",
}

# Each scenario adds extra columns to drop, on top of BASE_DROP_COLS.
# Ordered by suspicion: most-suspected leakage first.
SCENARIOS = [
    ("baseline (current pipeline)", []),
    ("drop outcome_score", ["outcome_score"]),
    ("drop outcome_score + risk_level", ["outcome_score", "risk_level"]),
    ("drop outcome_score + risk_level + cooperation_level", ["outcome_score", "risk_level", "cooperation_level"]),
    ("drop outcome_score + risk_level + coop_level + rule_violation",
     ["outcome_score", "risk_level", "cooperation_level", "rule_violation",
      "risk_band_low", "risk_band_medium", "risk_band_high",
      "coop_band_low", "coop_band_medium", "coop_band_high"]),
]


def evaluate(df: pd.DataFrame, drop_cols: set[str]) -> dict[str, float]:
    """Train RF + SVM with the given columns dropped, return F1 + accuracy."""
    feature_cols = [c for c in df.columns if c not in drop_cols and c != TARGET_COL]
    X = df[feature_cols]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(n_estimators=250, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    svm = Pipeline(
        [
            ("scaler", StandardScaler(with_mean=False)),
            ("svc", SVC(kernel="rbf", C=2.0, gamma="scale", random_state=42)),
        ]
    )
    svm.fit(X_train, y_train)
    svm_pred = svm.predict(X_test)

    return {
        "rf_acc": accuracy_score(y_test, rf_pred),
        "rf_f1": f1_score(y_test, rf_pred, average="weighted"),
        "svm_acc": accuracy_score(y_test, svm_pred),
        "svm_f1": f1_score(y_test, svm_pred, average="weighted"),
        "n_features": len(feature_cols),
    }


def feature_importance_top(df: pd.DataFrame, drop_cols: set[str], top_n: int = 15) -> pd.DataFrame:
    """Return the top-N most important RF features for the given config."""
    feature_cols = [c for c in df.columns if c not in drop_cols and c != TARGET_COL]
    X = df[feature_cols]
    y = df[TARGET_COL]

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=250, random_state=42)
    rf.fit(X_train, y_train)

    importances = pd.DataFrame(
        {"feature": feature_cols, "importance": rf.feature_importances_}
    )
    return importances.sort_values("importance", ascending=False).head(top_n)


def main() -> None:
    print(f"Loading {RAW_PROCESSED_CSV}...")
    df = pd.read_csv(RAW_PROCESSED_CSV, low_memory=False)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns.\n")

    print("=" * 78)
    print("LEAKAGE ABLATION — F1 scores as suspected leakage features are removed")
    print("=" * 78)
    print(f"{'Scenario':<58} {'RF F1':>8} {'SVM F1':>8} {'#feat':>5}")
    print("-" * 78)

    for name, extra_drops in SCENARIOS:
        drop_cols = BASE_DROP_COLS | set(extra_drops)
        try:
            result = evaluate(df, drop_cols)
            print(f"{name:<58} {result['rf_f1']:>8.3f} {result['svm_f1']:>8.3f} {result['n_features']:>5}")
        except Exception as exc:
            print(f"{name:<58}   ERROR: {exc}")

    print("\n" + "=" * 78)
    print("TOP 15 FEATURES BY RANDOM FOREST IMPORTANCE — current pipeline config")
    print("=" * 78)
    top = feature_importance_top(df, BASE_DROP_COLS, top_n=15)
    for _, row in top.iterrows():
        bar = "#" * int(row["importance"] * 60)
        print(f"  {row['feature']:<45} {row['importance']:.4f}  {bar}")

    print("\nDone.")


if __name__ == "__main__":
    main()