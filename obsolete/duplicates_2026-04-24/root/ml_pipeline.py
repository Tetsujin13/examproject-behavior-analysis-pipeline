from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

MBTI_MAP: dict[str, dict[str, int]] = {
    "a_mediator": {"is_introvert": 1, "is_intuitive": 1, "is_feeling": 1, "is_judging": 1},
    "a_enforcer": {"is_introvert": 0, "is_intuitive": 0, "is_feeling": 0, "is_judging": 1},
    "a_strategist": {"is_introvert": 1, "is_intuitive": 1, "is_feeling": 0, "is_judging": 1},
    "a_catalyst": {"is_introvert": 0, "is_intuitive": 0, "is_feeling": 1, "is_judging": 0},
    "a_advocate": {"is_introvert": 1, "is_intuitive": 1, "is_feeling": 1, "is_judging": 0},
    "a_operator": {"is_introvert": 1, "is_intuitive": 0, "is_feeling": 0, "is_judging": 1},
    "a_connector": {"is_introvert": 0, "is_intuitive": 1, "is_feeling": 1, "is_judging": 0},
    "a_steward": {"is_introvert": 1, "is_intuitive": 0, "is_feeling": 1, "is_judging": 1},
}

DOMINANT_FUNCTION_MAP = {
    "a_mediator": "Fe",
    "a_enforcer": "Te",
    "a_strategist": "Ni",
    "a_catalyst": "Se",
    "a_advocate": "Fi",
    "a_operator": "Ti",
    "a_connector": "Ne",
    "a_steward": "Si",
}

SCENARIO_TYPE_MAP = {
    "fixed_scenario": "adversarial",
    "generic_open_crisis": "adversarial",
    "scenario_project": "cooperative",
    "scenario_game": "competitive",
}

STAT_FEATURES = [
    "stat_STR",
    "stat_DEX",
    "stat_CON",
    "stat_INT",
    "stat_WIS",
    "stat_CHA",
    "mod_STR",
    "mod_DEX",
    "mod_CON",
    "mod_INT",
    "mod_WIS",
    "mod_CHA",
]

TRAIT_FEATURES = ["bravery", "caution", "cooperation", "curiosity", "discipline", "deception"]
MBTI_FEATURES = ["is_introvert", "is_intuitive", "is_feeling", "is_judging"]
CORE_DYNAMIC_FEATURES = [
    "stress_level",
    "zone_encoded",
    "shadow_depth",
    "hero_access",
    "auxiliary_access",
    "tertiary_access",
    "inferior_access",
    "cognitive_load",
    "turns_since_rest",
    "rest_taken",
    "active_wound_count",
    "total_wound_magnitude",
    "wound_pressure",
    "threat",
    "time_pressure",
    "scarcity",
    "hero_hyperactivation_turns",
]

RANDOM_STATE = 42


def run_technique_safe(name: str, func, *args, **kwargs):
    try:
        result = func(*args, **kwargs)
        print(f"[OK] {name} completed")
        return result
    except Exception as exc:  # pragma: no cover
        print(f"[WARN] {name} failed: {exc}")
        return None


def print_personality_signal_summary(acc_with: float, acc_without: float, agent_type: str = "agent"):
    gap = acc_with - acc_without
    print("\n=== PERSONALITY SIGNAL SUMMARY ===")
    print("Action type prediction accuracy:")
    print(f"  With personality features:    {acc_with:.3f}")
    print(f"  Without personality features: {acc_without:.3f}")
    print(f"  Personality signal gap:       {gap:.3f} ({gap * 100:.1f} percentage points)")
    if gap > 0.05:
        print(f"  RESULT: Personality features improve prediction by {gap * 100:.1f}pp")
        print("          This is the measured personality signal.")
    else:
        print("  RESULT: Personality signal is weak (<5pp improvement)")
        print("          May indicate insufficient data or weak effect size")


def load_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    if data.empty:
        return data

    for c in ("session_id", "agent_id", "scenario_id", "action_type", "outcome_label"):
        if c not in data.columns:
            data[c] = ""

    if "turn_index" not in data.columns:
        data["turn_index"] = 0

    numeric_cols = data.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        medians = data[numeric_cols].median(numeric_only=True)
        data[numeric_cols] = data[numeric_cols].fillna(medians)

    categorical_cols = [c for c in data.columns if c not in numeric_cols]
    for c in categorical_cols:
        data[c] = data[c].fillna("unknown")

    zone_map = {"grounded": 0, "pressured": 1, "strained": 2, "reactive": 3, "overwhelmed": 4}
    shadow_map = {"none": 0, "": 0, "opposing_personality": 1, "senex_witch": 2, "trickster": 3, "demon": 4}
    data["zone_encoded"] = data.get("zone", "").astype(str).str.lower().map(zone_map).fillna(0).astype(int)
    data["shadow_depth"] = data.get("active_shadow_layer", "").astype(str).str.lower().map(shadow_map).fillna(0).astype(int)
    data["wound_pressure"] = data.get("active_wound_count", 0).astype(float) * data.get("total_wound_magnitude", 0).astype(float)

    data = data.sort_values(["session_id", "agent_id", "turn_index"]).drop_duplicates(
        subset=["session_id", "agent_id", "turn_index"], keep="last"
    )
    return data.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    for col in MBTI_FEATURES:
        data[col] = data["agent_id"].map(lambda a: MBTI_MAP.get(a, {}).get(col, 0)).astype(int)

    data["dominant_function"] = data["agent_id"].map(DOMINANT_FUNCTION_MAP).fillna("unknown")
    data["scenario_type"] = data["scenario_id"].map(SCENARIO_TYPE_MAP).fillna("unknown")
    data["session_progress"] = data.groupby(["session_id", "agent_id"])["turn_index"].transform(
        lambda s: s / max(1, float(s.max()))
    )
    data["stress_slope_3"] = data.groupby(["session_id", "agent_id"])["stress_level"].transform(lambda s: s.diff(3)).fillna(0)
    data["function_access_gap"] = data.get("hero_access", 0).astype(float) - data.get("auxiliary_access", 0).astype(float)
    data["rest_deprivation"] = data.get("turns_since_rest", 0).astype(float) * data["zone_encoded"].astype(float)

    data["shadow_escalation_5t"] = 0
    for (_, _), idx in data.groupby(["session_id", "agent_id"]).groups.items():
        g = data.loc[idx].sort_values("turn_index")
        depths = g["shadow_depth"].to_numpy()
        out = np.zeros_like(depths)
        for i in range(len(depths)):
            out[i] = int(np.any(depths[i + 1 : i + 6] >= 3))
        data.loc[g.index, "shadow_escalation_5t"] = out

    data["stress_t3"] = data.groupby(["session_id", "agent_id"])["stress_level"].shift(-3)
    data["stress_t3"] = data["stress_t3"].fillna(data["stress_level"])
    return data


def _train_test_split_by_session(df: pd.DataFrame):
    sessions = df[["session_id", "agent_id"]].drop_duplicates()
    if sessions.empty:
        return df.iloc[0:0], df.iloc[0:0]
    stratify = sessions["agent_id"] if sessions["agent_id"].nunique() >= 5 else None
    try:
        train_sessions, test_sessions = train_test_split(
            sessions["session_id"],
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=stratify,
        )
    except Exception:
        train_sessions, test_sessions = train_test_split(
            sessions["session_id"], test_size=0.2, random_state=RANDOM_STATE, stratify=None
        )
    train_df = df[df["session_id"].isin(train_sessions)].copy()
    test_df = df[df["session_id"].isin(test_sessions)].copy()
    return train_df, test_df


def preprocess(df: pd.DataFrame):
    train_df, test_df = _train_test_split_by_session(df)
    feature_candidates = TRAIT_FEATURES + STAT_FEATURES + MBTI_FEATURES + CORE_DYNAMIC_FEATURES + [
        "session_progress",
        "stress_slope_3",
        "function_access_gap",
        "rest_deprivation",
    ]
    features = [f for f in feature_candidates if f in train_df.columns]
    scaler = StandardScaler()
    if features and not train_df.empty:
        train_numeric = train_df[features].fillna(0).astype(float)
        test_numeric = test_df[features].fillna(0).astype(float)
        train_scaled = pd.DataFrame(
            scaler.fit_transform(train_numeric), columns=features, index=train_df.index
        )
        test_scaled = pd.DataFrame(
            scaler.transform(test_numeric), columns=features, index=test_df.index
        )
        train_df = train_df.copy()
        test_df = test_df.copy()
        for col in features:
            train_df[col] = train_scaled[col]
            test_df[col] = test_scaled[col]
    return train_df, test_df, features, scaler


def technique_1_random_forest(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    if train_df.empty or test_df.empty:
        raise ValueError("Insufficient train/test data")
    x_train, y_train = train_df[features], train_df["action_type"]
    x_test, y_test = test_df[features], test_df["action_type"]
    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError("Insufficient action class diversity")

    personality_features = [f for f in (TRAIT_FEATURES + STAT_FEATURES + MBTI_FEATURES) if f in features]
    non_personality = [f for f in features if f not in personality_features]
    if not non_personality:
        raise ValueError("No non-personality baseline features available")

    rf_with = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE)
    rf_without = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE)
    rf_with.fit(x_train, y_train)
    rf_without.fit(x_train[non_personality], y_train)

    pred_with = rf_with.predict(x_test)
    pred_without = rf_without.predict(x_test[non_personality])
    acc_with = float(accuracy_score(y_test, pred_with))
    acc_without = float(accuracy_score(y_test, pred_without))

    return {
        "accuracy_with_personality": acc_with,
        "accuracy_without_personality": acc_without,
        "classification_report_with": classification_report(y_test, pred_with, output_dict=True, zero_division=0),
        "classification_report_without": classification_report(y_test, pred_without, output_dict=True, zero_division=0),
        "confusion_matrix_with": confusion_matrix(y_test, pred_with).tolist(),
        "feature_importance": dict(
            sorted(zip(features, rf_with.feature_importances_), key=lambda kv: kv[1], reverse=True)
        ),
        "used_features": features,
        "baseline_features": non_personality,
    }


def technique_2_logistic_regression(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    target = "shadow_escalation_5t"
    tr = train_df.dropna(subset=[target]).copy()
    te = test_df.dropna(subset=[target]).copy()
    if tr.empty or te.empty or tr[target].nunique() < 2:
        raise ValueError("Insufficient escalation labels")

    model = LogisticRegression(
        penalty="l1",
        solver="liblinear",
        C=0.2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        max_iter=1000,
    )
    model.fit(tr[features], tr[target])
    pred = model.predict(te[features])
    coef = pd.Series(model.coef_[0], index=features).sort_values(key=np.abs, ascending=False)
    return {
        "accuracy": float(accuracy_score(te[target], pred)),
        "classification_report": classification_report(te[target], pred, output_dict=True, zero_division=0),
        "coefficients": coef.to_dict(),
    }


def technique_3_lstm(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    try:
        from tensorflow.keras.layers import Dense, LSTM
        from tensorflow.keras.models import Sequential
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"TensorFlow unavailable: {exc}")

    seq_len = 24

    def build_sequences(frame: pd.DataFrame):
        x_list: list[np.ndarray] = []
        y_list: list[np.ndarray] = []
        for (_, _), g in frame.groupby(["session_id", "agent_id"]):
            g = g.sort_values("turn_index")
            if len(g) < seq_len:
                continue
            x_list.append(g[features].fillna(0).to_numpy()[:seq_len])
            y_list.append(g["stress_t3"].to_numpy()[:seq_len].reshape(-1, 1))
        return np.array(x_list), np.array(y_list)

    x_train, y_train = build_sequences(train_df)
    x_test, y_test = build_sequences(test_df)
    n_sequences = len(x_train) + len(x_test)
    if n_sequences < 10:
        raise ValueError(f"insufficient sequences (need 10+), found {n_sequences}")
    if len(x_train) == 0 or len(x_test) == 0:
        raise ValueError("no valid train/test sequences")

    model = Sequential(
        [
            LSTM(48, return_sequences=True, input_shape=(seq_len, len(features))),
            LSTM(24, return_sequences=True),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    model.fit(x_train, y_train, epochs=8, batch_size=4, verbose=0)
    pred_lstm = model.predict(x_test, verbose=0)
    rmse_lstm = float(np.sqrt(mean_squared_error(y_test.flatten(), pred_lstm.flatten())))

    lr = LinearRegression().fit(x_train.reshape(-1, len(features)), y_train.reshape(-1))
    base_pred = lr.predict(x_test.reshape(-1, len(features)))
    rmse_base = float(np.sqrt(mean_squared_error(y_test.reshape(-1), base_pred)))
    return {"rmse_lstm": rmse_lstm, "rmse_linear_baseline": rmse_base, "n_sequences": int(n_sequences)}


def _build_session_features(df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df.groupby("session_id")
        .agg(
            mean_stress=("stress_level", "mean"),
            peak_stress=("stress_level", "max"),
            final_stress=("stress_level", "last"),
            shadow_rate=("shadow_active", "mean"),
            rupture_rate=("rupture_this_turn", "mean"),
            wound_pressure_mean=("wound_pressure", "mean"),
            rest_rate=("rest_taken", "mean"),
            outcome_mean=("outcome_score", "mean"),
        )
        .reset_index()
    )
    session_meta = (
        df.groupby("session_id")
        .agg(
            agent_id=("agent_id", "first"),
            scenario_id=("scenario_id", "first"),
            dominant_function=("dominant_function", "first"),
            scenario_type=("scenario_type", "first"),
        )
        .reset_index()
    )
    return agg.merge(session_meta, on="session_id", how="left")


def technique_4_kmeans(df: pd.DataFrame) -> dict[str, Any]:
    sf = _build_session_features(df)
    feat_cols = [
        c
        for c in sf.columns
        if c not in {"session_id", "agent_id", "scenario_id", "dominant_function", "scenario_type"}
    ]
    x = sf[feat_cols].fillna(0)
    if len(x) < 2:
        raise ValueError("Need at least 2 sessions for clustering")
    k_max = min(8, len(x) - 1)
    if k_max < 2:
        raise ValueError("Need at least 3 sessions for silhouette")
    silhouette_scores: dict[int, float] = {}
    for k in range(2, k_max + 1):
        labels = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20).fit_predict(x)
        if len(set(labels)) > 1:
            silhouette_scores[k] = float(silhouette_score(x, labels))
    if not silhouette_scores:
        raise ValueError("Could not compute silhouette scores")
    best_k = max(silhouette_scores, key=silhouette_scores.get)
    labels = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=20).fit_predict(x)
    sf = sf.copy()
    sf["cluster"] = labels
    return {
        "best_k": int(best_k),
        "silhouette_scores": {str(k): v for k, v in silhouette_scores.items()},
        "session_features": sf.to_dict(orient="records"),
        "labels": labels.tolist(),
    }


def technique_5_umap(df: pd.DataFrame, session_features: pd.DataFrame | None, labels: list[int] | None) -> dict[str, Any]:
    if session_features is None or session_features.empty:
        raise ValueError("No session features for UMAP")
    if len(session_features) < 5:
        raise ValueError("Need at least 5 sessions for stable UMAP")
    import umap

    feat_cols = [
        c
        for c in session_features.columns
        if c
        not in {"session_id", "agent_id", "scenario_id", "dominant_function", "scenario_type", "cluster"}
    ]
    x = session_features[feat_cols].fillna(0)
    reducer = umap.UMAP(n_components=2, random_state=RANDOM_STATE, n_neighbors=max(3, min(15, len(x) - 1)))
    embedding = reducer.fit_transform(x)

    umap_df = session_features[["session_id", "agent_id", "scenario_id", "dominant_function", "scenario_type"]].copy()
    umap_df["umap_x"] = embedding[:, 0]
    umap_df["umap_y"] = embedding[:, 1]
    if labels is not None and len(labels) == len(umap_df):
        umap_df["cluster"] = labels
    return {"embedding": umap_df.to_dict(orient="records")}


def _load_csvs(csv_path: str, multi_agent_csv: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    if os.path.exists(csv_path):
        frames.append(pd.read_csv(csv_path))
        print(f"Loaded solo sessions: {len(frames[-1])} rows from {csv_path}")
    if os.path.exists(multi_agent_csv):
        frames.append(pd.read_csv(multi_agent_csv))
        print(f"Loaded multi-agent sessions: {len(frames[-1])} rows from {multi_agent_csv}")
    if not frames:
        raise FileNotFoundError("No CSV data found. Run session generation first.")
    return pd.concat(frames, ignore_index=True)


def main(
    csv_path: str = "output/raw_events.csv",
    multi_agent_csv: str = "output/multi_agent_events.csv",
    output_dir: str = "output/figures",
):
    os.makedirs(output_dir, exist_ok=True)

    df = _load_csvs(csv_path, multi_agent_csv)
    print(f"Total rows: {len(df)}")
    print(f"Sessions: {df['session_id'].nunique() if 'session_id' in df.columns else 0}")
    print(f"Agents: {df['agent_id'].nunique() if 'agent_id' in df.columns else 0}")
    print(f"Scenarios: {df['scenario_id'].dropna().unique() if 'scenario_id' in df.columns else []}")
    if len(df) < 200:
        print("WARNING: Dataset is very small. Results will be noisy.")
        print("Recommended minimum: 1000 rows for reliable ML results.")

    df = load_and_clean(df)
    df = engineer_features(df)
    train_df, test_df, features, scaler = preprocess(df)
    print(f"Feature count: {len(features)}")

    results: dict[str, Any] = {}
    results["rf"] = run_technique_safe("Technique 1: Random Forest", technique_1_random_forest, train_df, test_df, features)
    if results["rf"] is not None:
        print_personality_signal_summary(
            results["rf"]["accuracy_with_personality"],
            results["rf"]["accuracy_without_personality"],
            "agent",
        )
    results["lr"] = run_technique_safe("Technique 2: Logistic Regression", technique_2_logistic_regression, train_df, test_df, features)
    results["lstm"] = run_technique_safe("Technique 3: LSTM", technique_3_lstm, train_df, test_df, features)
    km_result = run_technique_safe("Technique 4: K-Means", technique_4_kmeans, df)
    results["kmeans"] = km_result
    umap_session_features = pd.DataFrame(km_result["session_features"]) if km_result else None
    umap_labels = km_result.get("labels") if km_result else None
    results["umap"] = run_technique_safe(
        "Technique 5: UMAP",
        technique_5_umap,
        df,
        umap_session_features,
        umap_labels,
    )

    output_base = Path(output_dir)
    output_base.mkdir(parents=True, exist_ok=True)
    engineered_csv = output_base / "engineered_events.csv"
    df.to_csv(engineered_csv, index=False)
    with (output_base / "ml_results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    if km_result:
        pd.DataFrame(km_result["session_features"]).to_csv(output_base / "session_features.csv", index=False)
    if results.get("umap") and isinstance(results["umap"], dict) and "embedding" in results["umap"]:
        pd.DataFrame(results["umap"]["embedding"]).to_csv(output_base / "umap_embedding.csv", index=False)

    try:
        import visualisation

        visualisation.generate_plots(df=df, results=results, output_dir=output_dir)
    except Exception as exc:  # pragma: no cover
        print(f"[WARN] Visualisation generation failed: {exc}")

    print(f"\nAll outputs saved to {output_dir}/")
    return results


if __name__ == "__main__":
    main()
