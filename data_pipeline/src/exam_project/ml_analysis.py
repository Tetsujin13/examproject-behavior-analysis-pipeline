import json

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# Column the models are trained to predict.
TARGET_COL = "outcome_label"

# Columns excluded from ML features.
# they are removed to avoid noise or duplicates.
DROP_COLS = [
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
]

# Features that leak the target label into the input data.
# outcome_score is removed in the honest model.
LEAKAGE_FEATURES = ["outcome_score"]

# creates a simple rule-based baseline classifier.
# a loop assigns labels so that ML models can be compared against baseline.
def rule_based_baseline(frame):
    labels = []
    for i, row in frame.iterrows():
        if row["rule_violation"] == 1:
            labels.append("failure")
        elif row["cooperation_level"] > 0.6 and row["risk_level"] < 0.7:
            labels.append("success")
        elif row["risk_level"] > 0.82:
            labels.append("failure")
        else:
            labels.append("neutral")
    return labels

# returns empty metric values when supervised training cannot be performed.
def empty_metrics():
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

# trains random forest and SVM models using the selected features.
# drop_cols controls if the model includes leaking features or only honest features.
def train_supervised(df, drop_cols, label):
    feature_cols = []
    for col in df.columns:
        if col not in drop_cols and col != TARGET_COL:
            feature_cols.append(col)

    X = df[feature_cols]
    y = df[TARGET_COL]

    # Skip if the dataset is too small or only has one class.
    if y.nunique() < 2 or len(y) < 5:
        metrics = empty_metrics()
        metrics["feature_set_label"] = label
        return metrics

    # Tries to use stratified split so each class appears in both train and test.
    # If that's not possible, falls back to a non-stratified split.
    min_class_count = y.value_counts().min()
    class_count = y.nunique()
    test_size = max(1, int(round(len(y) * 0.2)))

    can_stratify = (
        min_class_count >= 2
        and test_size >= class_count
        and (len(y) - test_size) >= class_count
    )

    if can_stratify:
        stratify = y
    else:
        stratify = None

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify
        )
    except ValueError:
        metrics = empty_metrics()
        metrics["feature_set_label"] = label
        return metrics

    rf_model = RandomForestClassifier(n_estimators=250, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)

    # Trains an SVM model with scaling inside a pipeline.
    # The scaler learns only from training data and avoids leakage from the test set.
    svm_model = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("svc", SVC(kernel="rbf", C=2.0, gamma="scale", random_state=42)),
    ])
    svm_model.fit(X_train, y_train)
    svm_pred = svm_model.predict(X_test)

    # runs the rule-based baseline on the same test set as the ML models, so they can be compared.
    baseline_pred = rule_based_baseline(X_test)

    # returns the supervised model metrics for the selected features.
    # weighted metrics are used because the outcome classes may be imbalanced.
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
        "feature_set_label": label,
    }

# creates a summary that explains the leakage and how it affects the models performance.
# random forest F1 is compared with and without the leaking feature.
def build_leakage_analysis(with_proxy, honest):
    rf_with = with_proxy["random_forest_f1_weighted"]
    rf_without = honest["random_forest_f1_weighted"]

    if rf_with is not None and rf_without is not None:
        delta = rf_with - rf_without
    else:
        delta = None

    return {
        "leaked_features": LEAKAGE_FEATURES,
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

# runs the supervised and unsupervised ML analysis on the processed dataset.
# the function produces model metrics, leakage information, clusters and summary files.
def run_ml(processed_csv, model_dir):
    df = pd.read_csv(processed_csv, low_memory=False)

    # trains the supervised models twice with_proxy and honest.
    drop_cols_with_proxy = DROP_COLS
    drop_cols_honest = DROP_COLS + LEAKAGE_FEATURES

    supervised_with_proxy = train_supervised(
        df, drop_cols_with_proxy, "with_outcome_score_proxy"
    )
    supervised_honest = train_supervised(
        df, drop_cols_honest, "honest_no_proxy"
    )
    leakage_analysis = build_leakage_analysis(supervised_with_proxy, supervised_honest)

    # creates feature-column list used for ML training.
    # columns in DROP_COLS and the target column are excluded so that models only trains on valid inputs.
    feature_cols = []
    for col in df.columns:
        if col not in DROP_COLS and col != TARGET_COL:
            feature_cols.append(col)

    X = df[feature_cols]
    # selects numeric feature columns for unsupervised clustering.
    # non-numeric values are not included because K-means requires numeric inputs.
    numeric = X.select_dtypes(include=["number"]).copy()

    # sets the number of clusters with a cap at 4.
    # min() prevents requesting more clusters than available rows.
    n_clusters = min(4, len(numeric))
    if n_clusters < 1:
        n_clusters = 1

    # Fits the k-means clustering on the numeric feature matrix.
    # n_init=10 improves the stability by trying multiple initial cluster positions.
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(numeric)

    # Calculates the silhouette score only when its meaningful.
    # Enough rows are needed and more than one cluster to prevent invalid evaluation.
    if len(numeric) > 10 and len(set(clusters)) > 1:
        silhouette = silhouette_score(numeric, clusters)
    else:
        silhouette = 0.0

    # Reduce the numeric features to two PCA dimensions for visualization.
    # Scaling is applied first so large-range columns doesn't dominate.
    if len(numeric) >= 2:
        scaler = StandardScaler()
        numeric_scaled = scaler.fit_transform(numeric)

        pca = PCA(n_components=2, random_state=42)
        pca_points = pca.fit_transform(numeric_scaled)
    else:
        pca_points = [[0.0, 0.0] for _ in range(len(numeric))]

    pca_frame = pd.DataFrame(pca_points, columns=["pca_x", "pca_y"])

    # Attaches cluster ID and PCA coordinates to the original dataframe.
    cluster_df = df.copy()
    cluster_df["cluster_id"] = clusters
    cluster_df["pca_x"] = pca_frame["pca_x"]
    cluster_df["pca_y"] = pca_frame["pca_y"]

    # Summarizes the average behavioral values inside each cluster.
    # groupby().agg() creates compact information aboutt he clusters.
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

    # Saves the cluster assignments so that the evaluation step can use it.
    # parent directories are created automatically if missing.
    model_dir.mkdir(parents=True, exist_ok=True)
    cluster_csv = model_dir / "cluster_assignments.csv"
    cluster_df.to_csv(cluster_csv, index=False)

    # Saves the ML summary into a JSON.
    output = {
        "supervised_honest": supervised_honest,
        "supervised_with_proxy": supervised_with_proxy,
        "leakage_analysis": leakage_analysis,

        # The honest supervised results are also stored under "supervised" for backwards compatibility.
        "supervised": supervised_honest,
        "unsupervised": {
            "silhouette_score": float(silhouette),
            "cluster_summary": cluster_summary.to_dict(orient="records"),
            "cluster_assignments_csv": str(cluster_csv),
        },
    }

    summary_json = model_dir / "ml_summary.json"

    # Exports the ML summary as JSON.
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    return output