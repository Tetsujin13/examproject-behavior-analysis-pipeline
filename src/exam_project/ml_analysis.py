from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split


TARGET_COL = "outcome_label"

# Columns that are non-features by design: identifiers, free text, raw mechanical
# fields whose information is already captured via one-hot encoding.
DROP_COLS = {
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

# Features identified as target-leaking via the diagnose_leakage.py ablation.
# `outcome_score` is a deterministic encoding of `outcome_label`
# (success=0.74, neutral=0.5, failure=0.26) and dominates feature importance
# (~0.60) when included. Models trained with this feature score ~0.999 F1
# but learn nothing transferable; without it they score ~0.62 F1, which is
# the honest performance number.
LEAKAGE_FEATURES = {
    "outcome_score",
}


def _rule_based_baseline(frame: pd.DataFrame) -> list[str]:
    """Heuristic baseline used as a sanity floor for the supervised models."""
    labels: list[str] = []
    for _, row in frame.iterrows():
        if row["rule_violation"] == 1:
            labels.append("failure")
        elif row["cooperation_level"] > 0.6 and row["risk_level"] < 0.7:
            labels.append("success")
        elif row["risk_level"] > 0.82:
            labels.append("failure")
        else:
            labels.append("neutral")
    return labels


def _empty_supervised_metrics() -> dict[str, float | None]:
    """Placeholder metrics dict for when supervised training cannot run."""
    return {
        "random_forest_accuracy": None,
        "random_forest_precision_weighted": None,
        "random_forest_recall_weighted": None,
        "random_forest_f1_weighted": None,
        "svm_accuracy": None,
        "svm_precision_weighted": None,
        "svm_recall_weighted": None,
        "svm_f1_weighted": None,
        "baseline_accuracy": None,
        "baseline_f1_weighted": None,
        "n_features": 0,
        "feature_set_label": None,
    }


def _train_supervised(
    df: pd.DataFrame,
    drop_cols: set[str],
    feature_set_label: str,
) -> dict[str, float | None]:
    """Train RF + SVM with the given drop set and return the full metric block."""
    feature_cols = [col for col in df.columns if col not in drop_cols and col != TARGET_COL]
    X = df[feature_cols]
    y = df[TARGET_COL]

    if y.nunique() < 2 or len(y) < 5:
        metrics = _empty_supervised_metrics()
        metrics["feature_set_label"] = feature_set_label
        return metrics

    min_class_count = int(y.value_counts().min())
    class_count = int(y.nunique())
    test_size = max(1, int(round(len(y) * 0.2)))
    can_stratify = (
        min_class_count >= 2
        and test_size >= class_count
        and (len(y) - test_size) >= class_count
    )
    stratify_target = y if can_stratify else None

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify_target
        )
    except ValueError:
        metrics = _empty_supervised_metrics()
        metrics["feature_set_label"] = feature_set_label
        return metrics

    rf_model = RandomForestClassifier(n_estimators=250, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)

    svm_model = Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=False)),
            ("svc", SVC(kernel="rbf", C=2.0, gamma="scale", random_state=42)),
        ]
    )
    svm_model.fit(X_train, y_train)
    svm_pred = svm_model.predict(X_test)

    baseline_pred = _rule_based_baseline(X_test)

    return {
        "random_forest_accuracy": float(accuracy_score(y_test, rf_pred)),
        "random_forest_precision_weighted": float(
            precision_score(y_test, rf_pred, average="weighted", zero_division=0)
        ),
        "random_forest_recall_weighted": float(recall_score(y_test, rf_pred, average="weighted")),
        "random_forest_f1_weighted": float(f1_score(y_test, rf_pred, average="weighted")),
        "svm_accuracy": float(accuracy_score(y_test, svm_pred)),
        "svm_precision_weighted": float(
            precision_score(y_test, svm_pred, average="weighted", zero_division=0)
        ),
        "svm_recall_weighted": float(recall_score(y_test, svm_pred, average="weighted")),
        "svm_f1_weighted": float(f1_score(y_test, svm_pred, average="weighted")),
        "baseline_accuracy": float(accuracy_score(y_test, baseline_pred)),
        "baseline_f1_weighted": float(f1_score(y_test, baseline_pred, average="weighted")),
        "n_features": len(feature_cols),
        "feature_set_label": feature_set_label,
    }


def _build_leakage_analysis(
    with_proxy: dict[str, float | None],
    honest: dict[str, float | None],
) -> dict[str, object]:
    """Construct the leakage transparency block from the two metric sets."""
    rf_with = with_proxy.get("random_forest_f1_weighted")
    rf_without = honest.get("random_forest_f1_weighted")
    delta = (rf_with - rf_without) if (rf_with is not None and rf_without is not None) else None

    return {
        "leaked_features": sorted(LEAKAGE_FEATURES),
        "rationale": (
            "outcome_score is computed as a deterministic lookup from outcome_label "
            "(success=0.74, neutral=0.5, failure=0.26). Including it in the feature "
            "matrix lets the model recover the label directly, producing inflated "
            "metrics that do not reflect generalizable learning."
        ),
        "rf_f1_with_proxy": rf_with,
        "rf_f1_honest": rf_without,
        "rf_f1_delta": delta,
        "interpretation": (
            "The honest score is the value to cite when discussing model performance. "
            "The with_proxy score is reported only to make the leakage measurable and "
            "to demonstrate that it was identified and characterized rather than ignored."
        ),
    }


def run_ml(processed_csv: Path, model_dir: Path) -> dict[str, object]:
    """Run the full supervised + unsupervised analysis with dual reporting."""
    df = pd.read_csv(processed_csv, low_memory=False)

    # ----- Supervised: train twice -----
    # 1. with_proxy: includes outcome_score (mirrors what the original pipeline
    #    reported, retained for transparency).
    # 2. honest: outcome_score removed — the defensible performance number.
    supervised_with_proxy = _train_supervised(
        df,
        drop_cols=DROP_COLS,
        feature_set_label="with_outcome_score_proxy",
    )
    supervised_honest = _train_supervised(
        df,
        drop_cols=DROP_COLS | LEAKAGE_FEATURES,
        feature_set_label="honest_no_proxy",
    )
    leakage_analysis = _build_leakage_analysis(supervised_with_proxy, supervised_honest)

    # ----- Unsupervised: KMeans + PCA, unaffected by the leakage issue -----
    feature_cols = [col for col in df.columns if col not in DROP_COLS and col != TARGET_COL]
    X = df[feature_cols]
    numeric = X.select_dtypes(include=["number"]).copy()
    n_clusters = max(1, min(4, len(numeric)))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(numeric)
    silhouette = (
        silhouette_score(numeric, clusters)
        if len(numeric) > 10 and len(set(clusters)) > 1
        else 0.0
    )

    if len(numeric) >= 2:
        pca = PCA(n_components=2, random_state=42)
        pca_points = pca.fit_transform(numeric)
    else:
        pca_points = [[0.0, 0.0] for _ in range(len(numeric))]

    pca_frame = pd.DataFrame(pca_points, columns=["pca_x", "pca_y"])
    cluster_df = df.copy()
    cluster_df["cluster_id"] = clusters
    cluster_df["pca_x"] = pca_frame["pca_x"]
    cluster_df["pca_y"] = pca_frame["pca_y"]
    cluster_summary = (
        cluster_df.groupby("cluster_id")
        .agg(
            rows=("cluster_id", "size"),
            mean_risk=("risk_level", "mean"),
            mean_cooperation=("cooperation_level", "mean"),
            mean_rule_violation=("rule_violation", "mean"),
        )
        .reset_index()
    )

    # ----- Persist artifacts -----
    model_dir.mkdir(parents=True, exist_ok=True)
    cluster_csv = model_dir / "cluster_assignments.csv"
    cluster_df.to_csv(cluster_csv, index=False)

    summary_json = model_dir / "ml_summary.json"
    output = {
        # Honest metrics are the headline. Read these first.
        "supervised_honest": supervised_honest,
        # With-proxy metrics retained for full transparency about the leak.
        "supervised_with_proxy": supervised_with_proxy,
        # Diagnostic block explaining what was leaked, why, and the impact.
        "leakage_analysis": leakage_analysis,
        # Backwards-compatible alias: any code reading "supervised" gets the
        # honest version. Old reports that referenced `metrics.supervised`
        # continue to work and now show the corrected numbers.
        "supervised": supervised_honest,
        "unsupervised": {
            "silhouette_score": float(silhouette),
            "cluster_summary": cluster_summary.to_dict(orient="records"),
            "cluster_assignments_csv": str(cluster_csv),
        },
    }
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    return output