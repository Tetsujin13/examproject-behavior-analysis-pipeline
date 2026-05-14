from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    mean_squared_error,
    precision_recall_curve,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_clean(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    resistance_cols = ["resistance_roll", "resistance_dc"]
    for c in resistance_cols:
        if c in df:
            df[c] = df[c].fillna(0)
    for c, default in {
        "resistance_outcome": "none",
        "self_awareness_passed": 0,
        "self_awareness_roll": 0,
        "self_awareness_dc": 0,
        "active_shadow_layer": "none",
    }.items():
        if c in df:
            df[c] = df[c].fillna(default)

    zone_map = {"grounded": 0, "pressured": 1, "strained": 2, "reactive": 3, "overwhelmed": 4}
    shadow_map = {"none": 0, "": 0, "opposing_personality": 1, "senex_witch": 2, "trickster": 3, "demon": 4}
    outcome_map = {"failure": -1, "neutral": 0, "success": 1}
    df["zone_encoded"] = df.get("zone", "").map(zone_map).fillna(0).astype(int)
    df["shadow_depth"] = df.get("active_shadow_layer", "").map(shadow_map).fillna(0).astype(int)
    df["outcome_score_encoded"] = df.get("outcome_label", "").map(outcome_map).fillna(0).astype(int)
    if "stress_level" in df:
        df = df[df["stress_level"].between(0, 1)]
    for key in ("session_id", "agent_id", "turn_index"):
        if key not in df:
            df[key] = ""
    return df.drop_duplicates(subset=["session_id", "agent_id", "turn_index"]).reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["session_id", "agent_id", "turn_index"]).copy()
    df["stress_slope_3"] = df.groupby(["session_id", "agent_id"])["stress_level"].transform(lambda x: x.diff(3))
    df["zone_duration"] = (
        df.groupby(["session_id", "agent_id"])["zone_encoded"]
        .transform(lambda s: s.ne(s.shift()).cumsum())
        .groupby([df["session_id"], df["agent_id"], df["zone_encoded"]])
        .cumcount()
        + 1
    )
    df["function_access_gap"] = df.get("hero_access", 0) - df.get("auxiliary_access", 0)
    df["wound_pressure"] = df.get("total_wound_magnitude", 0) * df.get("active_wound_count", 0)
    df["rest_deprivation"] = df.get("turns_since_rest", 0) * df["zone_encoded"]
    df["outcome_lag"] = df.groupby(["session_id", "agent_id"])["outcome_score_encoded"].shift(1).fillna(0)
    df["session_progress"] = df["turn_index"].astype(float) / 24.0

    mbti_map = {
        "a_mediator": (1, 1, 1, 1),
        "a_enforcer": (0, 0, 0, 1),
        "a_strategist": (1, 1, 0, 1),
        "a_catalyst": (0, 0, 1, 0),
        "a_advocate": (1, 1, 1, 0),
        "a_operator": (1, 0, 0, 1),
        "a_connector": (0, 1, 1, 0),
        "a_steward": (1, 0, 1, 1),
    }
    cols = ["is_introvert", "is_intuitive", "is_feeling", "is_judging"]
    for idx, c in enumerate(cols):
        df[c] = df["agent_id"].map(lambda a: mbti_map.get(a, (0, 0, 0, 0))[idx]).astype(int)

    def _escalation(group: pd.DataFrame) -> pd.Series:
        depths = group["shadow_depth"].to_numpy()
        out = []
        for i in range(len(depths)):
            out.append(int(np.any(depths[i + 1 : i + 6] >= 3)))
        return pd.Series(out, index=group.index)

    df["shadow_escalation_5t"] = df.groupby(["session_id", "agent_id"], group_keys=False).apply(_escalation)
    df["stress_t3"] = df.groupby(["session_id", "agent_id"])["stress_level"].shift(-3)
    return df


def preprocess(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame, list[str], StandardScaler]:
    sessions = df[["session_id", "agent_id"]].drop_duplicates()
    sess_train, sess_test = train_test_split(
        sessions["session_id"],
        test_size=test_fraction,
        random_state=42,
        stratify=sessions["agent_id"] if sessions["agent_id"].nunique() > 1 else None,
    )
    train_df = df[df["session_id"].isin(sess_train)].copy()
    test_df = df[df["session_id"].isin(sess_test)].copy()

    features = [
        "bravery", "caution", "cooperation", "curiosity", "discipline", "deception",
        "is_introvert", "is_intuitive", "is_feeling", "is_judging",
        "stress_level", "zone_encoded", "shadow_depth", "cognitive_load", "hero_access",
        "auxiliary_access", "tertiary_access", "inferior_access", "wound_pressure",
        "function_access_gap", "rest_deprivation", "stress_slope_3", "zone_duration",
        "outcome_lag", "session_progress", "total_ruptures", "demon_unlocked",
        "hero_hyperactivation_turns", "threat", "time_pressure", "scarcity",
    ]
    features = [f for f in features if f in train_df.columns]
    train_num = train_df[features].fillna(0)
    corr = train_num.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop = [c for c in upper.columns if any(upper[c] > 0.95)]
    features = [f for f in features if f not in drop]

    scaler = StandardScaler()
    train_df.loc[:, features] = scaler.fit_transform(train_df[features].fillna(0))
    test_df.loc[:, features] = scaler.transform(test_df[features].fillna(0))
    return train_df, test_df, features, scaler


def technique_1_random_forest(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    x_train, y_train = train_df[features], train_df["action_type"]
    x_test, y_test = test_df[features], test_df["action_type"]
    personality = {"bravery", "caution", "cooperation", "curiosity", "discipline", "deception", "is_introvert", "is_intuitive", "is_feeling", "is_judging"}
    non_personality = [f for f in features if f not in personality]
    m_with = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    m_without = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    m_with.fit(x_train, y_train)
    m_without.fit(x_train[non_personality], y_train)
    pred_with = m_with.predict(x_test)
    pred_without = m_without.predict(x_test[non_personality])
    return {
        "report_with": classification_report(y_test, pred_with, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, pred_with).tolist(),
        "feature_importance": dict(sorted(zip(features, m_with.feature_importances_), key=lambda x: x[1], reverse=True)),
        "accuracy_with": float((pred_with == y_test).mean()),
        "accuracy_without": float((pred_without == y_test).mean()),
    }


def technique_2_logistic_regression(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    target = "shadow_escalation_5t"
    train_clean = train_df.dropna(subset=[target]).copy()
    test_clean = test_df.dropna(subset=[target]).copy()
    if train_clean.empty or test_clean.empty:
        return {"skipped": True, "reason": "No shadow escalation targets available"}
    model = LogisticRegression(penalty="l1", solver="liblinear", C=0.1, class_weight="balanced", random_state=42)
    model.fit(train_clean[features], train_clean[target])
    probs = model.predict_proba(test_clean[features])[:, 1]
    precision, recall, thresholds = precision_recall_curve(test_clean[target], probs)
    coef = pd.Series(model.coef_[0], index=features).sort_values(key=np.abs, ascending=False)
    return {
        "roc_auc": float(roc_auc_score(test_clean[target], probs)),
        "coefficients": coef.to_dict(),
        "odds_ratio_top10": np.exp(coef.head(10)).to_dict(),
        "precision_recall": {"precision": precision.tolist(), "recall": recall.tolist(), "thresholds": thresholds.tolist()},
    }


def technique_3_lstm(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    try:
        import tensorflow as tf  # noqa: F401
        from tensorflow.keras.layers import Dense, Dropout, LSTM
        from tensorflow.keras.models import Sequential
    except Exception:
        return {"skipped": True, "reason": "tensorflow not installed"}

    def seqs(frame: pd.DataFrame, seq_len: int = 24) -> tuple[np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for _, g in frame.groupby("session_id"):
            g = g.sort_values("turn_index")
            if len(g) < seq_len:
                continue
            x = g[features].fillna(0).to_numpy()[:seq_len]
            y = g["stress_t3"].fillna(g["stress_level"]).to_numpy()[:seq_len]
            xs.append(x)
            ys.append(y.reshape(-1, 1))
        return np.array(xs), np.array(ys)

    x_train, y_train = seqs(train_df)
    x_test, y_test = seqs(test_df)
    if len(x_train) == 0 or len(x_test) == 0:
        return {"skipped": True, "reason": "Insufficient session sequences"}
    model = Sequential([LSTM(64, return_sequences=True, input_shape=(24, len(features))), Dropout(0.2), LSTM(32, return_sequences=True), Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.fit(x_train, y_train, epochs=8, batch_size=4, verbose=0)
    preds = model.predict(x_test, verbose=0)
    rmse_lstm = float(np.sqrt(mean_squared_error(y_test.flatten(), preds.flatten())))
    baseline = LinearRegression().fit(x_train.reshape(-1, len(features)), y_train.reshape(-1))
    base_pred = baseline.predict(x_test.reshape(-1, len(features)))
    rmse_base = float(np.sqrt(mean_squared_error(y_test.reshape(-1), base_pred)))
    return {"rmse_lstm": rmse_lstm, "rmse_linear_baseline": rmse_base}


@dataclass
class KMeansResult:
    session_features: pd.DataFrame
    labels: np.ndarray
    silhouette: dict[int, float]
    best_k: int


def technique_4_kmeans(df: pd.DataFrame) -> KMeansResult:
    session_features = (
        df.groupby("session_id")
        .agg(
            mean_stress=("stress_level", "mean"),
            peak_stress=("stress_level", "max"),
            final_stress=("stress_level", "last"),
            pct_grounded=("zone_encoded", lambda x: (x == 0).mean()),
            pct_overwhelmed=("zone_encoded", lambda x: (x == 4).mean()),
            shadow_expression_rate=("shadow_active", "mean"),
            rupture_rate=("rupture_this_turn", "mean"),
            rest_rate=("rest_taken", "mean"),
            mean_outcome=("outcome_score_encoded", "mean"),
            mean_function_gap=("function_access_gap", "mean"),
            stress_slope_mean=("stress_slope_3", "mean"),
        )
        .fillna(0)
        .reset_index()
    )
    x = session_features.drop(columns=["session_id"])
    sil = {}
    for k in range(2, min(9, len(session_features))):
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(x)
        sil[k] = float(silhouette_score(x, labels)) if len(set(labels)) > 1 else -1.0
    best_k = max(sil, key=sil.get) if sil else 2
    labels = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit_predict(x)
    return KMeansResult(session_features=session_features, labels=labels, silhouette=sil, best_k=best_k)


def technique_5_umap(session_features: pd.DataFrame) -> dict[str, Any]:
    try:
        import umap
    except Exception:
        return {"skipped": True, "reason": "umap-learn not installed"}
    reducer = umap.UMAP(n_components=2, random_state=42)
    emb = reducer.fit_transform(session_features.drop(columns=["session_id"]))
    return {"embedding": emb.tolist()}


def run_ml_pipeline(
    single_csv: str | Path = "output/raw_events.csv",
    multi_csv: str | Path = "output/multi_agent_events.csv",
    output_dir: str | Path = "output/models",
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    frames = [load_and_clean(str(single_csv))]
    if Path(multi_csv).exists():
        frames.append(load_and_clean(str(multi_csv)))
    df = pd.concat(frames, ignore_index=True)
    df = engineer_features(df)
    train_df, test_df, features, scaler = preprocess(df)
    t1 = technique_1_random_forest(train_df, test_df, features)
    t2 = technique_2_logistic_regression(train_df, test_df, features)
    t3 = technique_3_lstm(train_df, test_df, features)
    t4 = technique_4_kmeans(df)
    t5 = technique_5_umap(t4.session_features)
    report = {
        "rows": int(len(df)),
        "features": features,
        "scaler_mean": scaler.mean_.tolist(),
        "technique_1": t1,
        "technique_2": t2,
        "technique_3": t3,
        "technique_4": {
            "best_k": t4.best_k,
            "silhouette_scores": t4.silhouette,
            "cluster_labels": t4.labels.tolist(),
            "session_features": t4.session_features.to_dict(orient="records"),
        },
        "technique_5": t5,
    }
    with (output_path / "ml_pipeline_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    t4.session_features.assign(cluster=t4.labels).to_csv(output_path / "session_features_with_clusters.csv", index=False)
    df.to_csv(output_path / "engineered_events.csv", index=False)
    return report
