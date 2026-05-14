from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import pandas as pd


def _load_pyplot() -> ModuleType | None:
    try:
        import matplotlib
        matplotlib.use("Agg")  # non-GUI backend, avoids Tcl/Tk on Windows
        import matplotlib.pyplot as plt  # type: ignore
        return plt
    except ModuleNotFoundError:
        return None


def _save_decision_distribution(df: pd.DataFrame, out_path: Path) -> None:
    plt = _load_pyplot()
    if plt is None:
        return
    ax = df["action_type"].value_counts().plot(kind="bar", figsize=(9, 5), color="#2a6f97")
    ax.set_title("Decision Distribution by Action Type")
    ax.set_xlabel("Action Type")
    ax.set_ylabel("Count")
    ax.figure.tight_layout()
    ax.figure.savefig(out_path, dpi=160)
    plt.close(ax.figure)


def _save_personality_vs_behavior(df: pd.DataFrame, out_path: Path) -> None:
    plt = _load_pyplot()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    scatter = ax.scatter(
        df["bravery"],
        df["risk_level"],
        c=df["cooperation_level"],
        cmap="viridis",
        alpha=0.5,
        s=16,
    )
    ax.set_title("Personality vs Behavior (Bravery vs Risk)")
    ax.set_xlabel("Bravery")
    ax.set_ylabel("Risk Level")
    fig.colorbar(scatter, ax=ax, label="Cooperation Level")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_cluster_plot(cluster_df: pd.DataFrame, out_path: Path) -> None:
    plt = _load_pyplot()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for cluster_id, chunk in cluster_df.groupby("cluster_id"):
        ax.scatter(chunk["pca_x"], chunk["pca_y"], s=12, alpha=0.55, label=f"Cluster {cluster_id}")
    ax.set_title("Cluster Visualization (PCA)")
    ax.set_xlabel("PCA X")
    ax.set_ylabel("PCA Y")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_behavior_drift(df: pd.DataFrame, out_path: Path) -> None:
    plt = _load_pyplot()
    if plt is None:
        return
    drift = (
        df.groupby("seed")[["risk_level", "cooperation_level"]]
        .mean()
        .rolling(window=5, min_periods=1)
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(drift["seed"], drift["risk_level"], label="Risk Level (rolling mean)", color="#bc4749")
    ax.plot(drift["seed"], drift["cooperation_level"], label="Cooperation (rolling mean)", color="#386641")
    ax.set_title("Behavior Drift Over Time")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Normalized Level")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Computed-pattern helpers
# ---------------------------------------------------------------------------
# Each helper returns a string finding or None. None means this run can't
# support that finding — caller filters them out.

def _pattern_model_vs_baseline(supervised: dict) -> str | None:
    """Compare best ML model F1 to the rule-based baseline F1 (honest metrics)."""
    baseline = supervised.get("baseline_f1_weighted")
    rf = supervised.get("random_forest_f1_weighted")
    svm = supervised.get("svm_f1_weighted")
    if baseline is None or (rf is None and svm is None):
        return None
    candidates = {name: score for name, score in [("Random Forest", rf), ("SVM", svm)] if score is not None}
    best_name, best_score = max(candidates.items(), key=lambda kv: kv[1])
    delta = best_score - baseline
    direction = "outperforms" if delta > 0 else "underperforms"
    return (
        f"{best_name} {direction} the rule-based baseline on weighted F1 "
        f"({best_score:.3f} vs {baseline:.3f}, delta {delta:+.3f}). "
        f"Reported on honest feature set (target-leaking columns excluded)."
    )


def _pattern_outcome_distribution(df: pd.DataFrame) -> str | None:
    if "outcome_label" not in df.columns or df.empty:
        return None
    counts = df["outcome_label"].value_counts(normalize=True)
    parts = [f"{label} {pct:.0%}" for label, pct in counts.items()]
    return f"Outcome distribution across {len(df)} turns: {', '.join(parts)}."


def _pattern_strongest_correlation(df: pd.DataFrame) -> str | None:
    traits = [c for c in ("bravery", "cooperation_level", "wisdom", "charisma") if c in df.columns]
    behaviors = [c for c in ("risk_level", "rule_violation") if c in df.columns]
    if not traits or not behaviors:
        return None
    best = None
    for trait in traits:
        for behavior in behaviors:
            try:
                corr = df[[trait, behavior]].corr().iloc[0, 1]
            except (ValueError, KeyError):
                continue
            if pd.isna(corr):
                continue
            if best is None or abs(corr) > abs(best[2]):
                best = (trait, behavior, float(corr))
    if best is None:
        return None
    trait, behavior, corr = best
    direction = "positive" if corr > 0 else "negative"
    return f"Strongest trait-behavior correlation: {trait} vs {behavior} (r = {corr:+.2f}, {direction})."


def _pattern_extreme_cluster(unsupervised: dict) -> str | None:
    summary = unsupervised.get("cluster_summary") or []
    if not summary:
        return None
    extreme = max(summary, key=lambda c: c.get("mean_risk", 0))
    return (
        f"Cluster {extreme['cluster_id']} (n={extreme['rows']}) shows the highest mean risk "
        f"({extreme['mean_risk']:.2f}), cooperation {extreme['mean_cooperation']:.2f}, "
        f"rule-violation rate {extreme['mean_rule_violation']:.2f}."
    )


def _pattern_leakage_finding(leakage_analysis: dict) -> str | None:
    """Headline statement of the leakage diagnostic."""
    if not leakage_analysis:
        return None
    rf_with = leakage_analysis.get("rf_f1_with_proxy")
    rf_honest = leakage_analysis.get("rf_f1_honest")
    delta = leakage_analysis.get("rf_f1_delta")
    leaked = leakage_analysis.get("leaked_features", [])
    if rf_with is None or rf_honest is None:
        return None
    return (
        f"Target-leakage diagnostic: removing {leaked} from features drops Random Forest "
        f"F1 from {rf_with:.3f} (with proxy) to {rf_honest:.3f} (honest), a delta of "
        f"{delta:+.3f}. The honest score is the defensible performance number."
    )


def _compute_key_patterns(df: pd.DataFrame, ml_summary: dict) -> list[str]:
    # Use the honest metrics (NOT supervised_with_proxy) for the headline finding.
    supervised = ml_summary.get("supervised_honest") or ml_summary.get("supervised", {}) or {}
    unsupervised = ml_summary.get("unsupervised", {}) or {}
    leakage = ml_summary.get("leakage_analysis", {}) or {}
    candidates = [
        _pattern_model_vs_baseline(supervised),
        _pattern_outcome_distribution(df),
        _pattern_strongest_correlation(df),
        _pattern_extreme_cluster(unsupervised),
        _pattern_leakage_finding(leakage),
    ]
    return [c for c in candidates if c]


def _compute_limitations(df: pd.DataFrame, ml_summary: dict, plots_generated: bool) -> list[str]:
    """Permanent methodological caveats plus run-specific flags."""
    limitations = [
        "Rule matching is keyword-based and not semantic retrieval.",
        "Simulation behavior is synthetic and does not include live players.",
        "Outcome labels are generated from modeled probability, not human annotations.",
    ]

    # If the leakage diagnostic ran and found a meaningful gap, document it.
    leakage = ml_summary.get("leakage_analysis", {}) or {}
    delta = leakage.get("rf_f1_delta")
    if delta is not None and delta > 0.05:
        leaked = leakage.get("leaked_features", [])
        limitations.append(
            f"Identified target leakage in feature(s) {leaked}: included version "
            f"inflates F1 by {delta:+.3f}. Honest metrics reported separately under "
            f"`supervised_honest`. Inflated metrics retained under `supervised_with_proxy` "
            f"for transparency."
        )

    supervised = ml_summary.get("supervised_honest") or ml_summary.get("supervised", {}) or {}
    if all(v is None for v in supervised.values()):
        limitations.append("Supervised metrics unavailable — dataset too small or single-class.")

    silhouette = (ml_summary.get("unsupervised") or {}).get("silhouette_score")
    if silhouette is not None and silhouette < 0.2:
        limitations.append(f"Cluster separation is weak (silhouette = {silhouette:.2f}).")

    if "outcome_label" in df.columns and not df.empty:
        rarest = int(df["outcome_label"].value_counts().min())
        if rarest < 30:
            limitations.append(f"Class imbalance — rarest outcome class has only {rarest} samples.")

    if not plots_generated:
        limitations.append("Plot generation skipped because matplotlib is not installed.")

    return limitations


def run_evaluation(
    raw_csv: Path,
    ml_summary_json: Path,
    cluster_csv: Path,
    plot_dir: Path,
    report_dir: Path,
) -> dict[str, object]:
    df = pd.read_csv(raw_csv, low_memory=False)
    cluster_df = pd.read_csv(cluster_csv, low_memory=False)
    with ml_summary_json.open("r", encoding="utf-8") as handle:
        ml_summary = json.load(handle)

    plot_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    decision_plot = plot_dir / "decision_distribution.png"
    personality_plot = plot_dir / "personality_vs_behavior.png"
    cluster_plot = plot_dir / "clusters_pca.png"
    drift_plot = plot_dir / "behavior_drift.png"

    plt = _load_pyplot()
    plots: list[str] = []
    if plt is not None:
        _save_decision_distribution(df, decision_plot)
        _save_personality_vs_behavior(df, personality_plot)
        _save_cluster_plot(cluster_df, cluster_plot)
        _save_behavior_drift(df, drift_plot)
        plots = [
            str(decision_plot),
            str(personality_plot),
            str(cluster_plot),
            str(drift_plot),
        ]

    key_patterns = _compute_key_patterns(df, ml_summary)
    limitations = _compute_limitations(df, ml_summary, plots_generated=plt is not None)

    report_payload = {
        "metrics": ml_summary,
        "key_patterns": key_patterns,
        "limitations": limitations,
        "plots": plots,
    }

    report_path = report_dir / "evaluation_summary.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report_payload, handle, indent=2)

    return report_payload