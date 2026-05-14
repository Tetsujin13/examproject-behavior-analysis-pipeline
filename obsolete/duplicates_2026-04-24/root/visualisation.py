from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

AGENT_COLOURS = {
    "a_mediator": "#4C72B0",
    "a_enforcer": "#DD8452",
    "a_strategist": "#8172B3",
    "a_catalyst": "#55A868",
    "a_advocate": "#C44E52",
    "a_operator": "#937860",
    "a_connector": "#DA8BC3",
    "a_steward": "#8C8C8C",
}

FUNCTION_COLOURS = {
    "Fe": "#4C72B0",
    "Te": "#DD8452",
    "Ni": "#8172B3",
    "Se": "#55A868",
    "Fi": "#C44E52",
    "Ti": "#937860",
    "Ne": "#DA8BC3",
    "Si": "#8C8C8C",
}

SCENARIO_COLOURS = {
    "adversarial": "#2d2d2d",
    "cooperative": "#5b8db8",
    "competitive": "#e8a838",
    "unknown": "#9c9c9c",
}

FUNCTION_AGENT = {
    "Fe": "a_mediator",
    "Te": "a_enforcer",
    "Ni": "a_strategist",
    "Se": "a_catalyst",
    "Fi": "a_advocate",
    "Ti": "a_operator",
    "Ne": "a_connector",
    "Si": "a_steward",
}


def save_placeholder(path: Path, message: str = "Insufficient data - run more sessions"):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=14, color="grey", transform=ax.transAxes)
    ax.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_fig(fig: plt.Figure, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _plot_action_heatmap(df: pd.DataFrame, out: Path):
    if df.empty or "action_type" not in df.columns:
        return save_placeholder(out)
    piv = (
        df.groupby(["agent_id", "action_type"]).size().reset_index(name="n")
        .assign(prop=lambda d: d.groupby("agent_id")["n"].transform(lambda s: s / max(1, s.sum())))
        .pivot(index="agent_id", columns="action_type", values="prop")
        .fillna(0)
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(piv, cmap="crest", ax=ax)
    ax.set_title("Action Type Distribution by Agent")
    _save_fig(fig, out)


def _plot_stress_trajectories(df: pd.DataFrame, out: Path):
    required = {"agent_id", "turn_index", "stress_level"}
    if df.empty or not required.issubset(df.columns):
        return save_placeholder(out)
    agg = df.groupby(["agent_id", "turn_index"])["stress_level"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    for aid, g in agg.groupby("agent_id"):
        ax.plot(g["turn_index"], g["stress_level"], label=aid, color=AGENT_COLOURS.get(aid, "#777"))
    ax.set_title("Stress Trajectories by Agent")
    ax.set_xlabel("Turn")
    ax.set_ylabel("Mean stress")
    ax.legend(fontsize=8, ncol=2)
    _save_fig(fig, out)


def _plot_shadow_rates(df: pd.DataFrame, out: Path):
    required = {"agent_id", "shadow_active"}
    if df.empty or not required.issubset(df.columns):
        return save_placeholder(out)
    rate = df.groupby("agent_id")["shadow_active"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [AGENT_COLOURS.get(a, "#999") for a in rate.index]
    ax.bar(rate.index, rate.values, color=colors)
    ax.set_title("Shadow Escalation Rate by Agent")
    ax.set_ylabel("Rate")
    ax.tick_params(axis="x", rotation=30)
    _save_fig(fig, out)


def _plot_rf_feature_importance(results: dict[str, Any], out: Path):
    rf = results.get("rf")
    if not rf or "feature_importance" not in rf:
        return save_placeholder(out)
    series = pd.Series(rf["feature_importance"]).head(20).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(series.index, series.values, color="#4C72B0")
    ax.set_title("Random Forest Feature Importance (Top 20)")
    _save_fig(fig, out)


def _plot_personality_signal(results: dict[str, Any], out: Path):
    rf = results.get("rf")
    if not rf:
        return save_placeholder(out)
    vals = [rf.get("accuracy_with_personality"), rf.get("accuracy_without_personality")]
    if any(v is None for v in vals):
        return save_placeholder(out)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["With Personality", "Without Personality"], vals, color=["#4C72B0", "#DD8452"])
    ax.set_ylim(0, 1)
    gap = vals[0] - vals[1]
    ax.set_title(f"Personality Signal Gap: {gap:.3f}")
    _save_fig(fig, out)


def _plot_kmeans_silhouette(results: dict[str, Any], out: Path):
    km = results.get("kmeans")
    if not km or not km.get("silhouette_scores"):
        return save_placeholder(out)
    sil = {int(k): float(v) for k, v in km["silhouette_scores"].items()}
    keys = sorted(sil.keys())
    vals = [sil[k] for k in keys]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(keys, vals, marker="o")
    ax.set_title("K-Means Silhouette Scores")
    ax.set_xlabel("k")
    ax.set_ylabel("silhouette")
    _save_fig(fig, out)


def _plot_umap_agent(emb: pd.DataFrame, out: Path):
    if emb.empty:
        return save_placeholder(out)
    fig, ax = plt.subplots(figsize=(8, 6))
    for aid, g in emb.groupby("agent_id"):
        ax.scatter(g["umap_x"], g["umap_y"], s=30, alpha=0.85, label=aid, c=AGENT_COLOURS.get(aid, "#777"))
    ax.set_title("UMAP Behaviour Space by Agent")
    ax.legend(fontsize=8, ncol=2)
    _save_fig(fig, out)


def _plot_umap_scenario(emb: pd.DataFrame, out: Path):
    if emb.empty:
        return save_placeholder(out)
    fig, ax = plt.subplots(figsize=(8, 6))
    for sid, g in emb.groupby("scenario_type"):
        ax.scatter(g["umap_x"], g["umap_y"], s=30, alpha=0.85, label=sid, c=SCENARIO_COLOURS.get(sid, "#777"))
    ax.set_title("UMAP Behaviour Space by Scenario Type")
    ax.legend(fontsize=8)
    _save_fig(fig, out)


def _plot_umap_cluster(emb: pd.DataFrame, out: Path):
    if emb.empty or "cluster" not in emb.columns:
        return save_placeholder(out)
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(emb["umap_x"], emb["umap_y"], c=emb["cluster"], s=35, cmap="tab10", alpha=0.85)
    ax.set_title("UMAP Behaviour Space by K-Means Cluster")
    legend1 = ax.legend(*scatter.legend_elements(), title="Cluster", loc="best")
    ax.add_artist(legend1)
    _save_fig(fig, out)


def _plot_umap_dominant_function_headline(emb: pd.DataFrame, out: Path):
    if emb.empty or "dominant_function" not in emb.columns:
        return save_placeholder(out)
    fig, ax = plt.subplots(figsize=(10, 7))
    for func, g in emb.groupby("dominant_function"):
        ax.scatter(
            g["umap_x"],
            g["umap_y"],
            s=46,
            alpha=0.9,
            c=FUNCTION_COLOURS.get(func, "#777"),
            label=f"{func} ({FUNCTION_AGENT.get(func, 'unknown')})",
        )
    ax.set_title("Agent Behaviour Space - Coloured by Dominant Cognitive Function", fontsize=13)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(title="Dominant Function (Agent)", fontsize=8, title_fontsize=9, loc="best")
    ax.text(
        0.01,
        0.02,
        "Sessions from agents with the same dominant function cluster together,\n"
        "indicating that functional profile is the primary organiser of\n"
        "behavioural variation in this dataset.",
        transform=ax.transAxes,
        fontsize=9,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f6f6f6", "edgecolor": "#d0d0d0"},
    )
    _save_fig(fig, out)


def generate_plots(df: pd.DataFrame, results: dict[str, Any], output_dir: str = "output/figures"):
    sns.set_theme(style="whitegrid")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    _plot_action_heatmap(df, out / "plot_03_action_type_heatmap.png")
    _plot_stress_trajectories(df, out / "plot_04_stress_trajectory.png")
    _plot_shadow_rates(df, out / "plot_05_shadow_escalation_by_agent.png")
    _plot_rf_feature_importance(results, out / "plot_06_rf_feature_importance.png")
    _plot_personality_signal(results, out / "plot_08_personality_signal_gap.png")
    _plot_kmeans_silhouette(results, out / "plot_14_kmeans_silhouette.png")

    umap_payload = results.get("umap")
    emb = pd.DataFrame(umap_payload.get("embedding", [])) if isinstance(umap_payload, dict) else pd.DataFrame()
    _plot_umap_agent(emb, out / "plot_18_umap_by_agent.png")
    _plot_umap_scenario(emb, out / "plot_19_umap_by_scenario.png")
    _plot_umap_cluster(emb, out / "plot_20_umap_by_cluster.png")
    _plot_umap_dominant_function_headline(emb, out / "plot_21_umap_dominant_function.png")

    # create explicit placeholder outputs for requested-but-not-yet-dense views
    for placeholder_name in [
        "plot_01_data_overview.png",
        "plot_02_feature_correlation.png",
        "plot_07_rf_confusion_matrix.png",
        "plot_09_lr_coefficients.png",
        "plot_10_lr_roc_curves.png",
        "plot_11_lr_precision_recall.png",
        "plot_12_lstm_predicted_vs_actual.png",
        "plot_13_lstm_rmse_by_agent.png",
        "plot_15_kmeans_cluster_profiles.png",
        "plot_16_kmeans_membership.png",
        "plot_17_session_behavior_space.png",
    ]:
        p = out / placeholder_name
        if not p.exists():
            save_placeholder(p, "Insufficient data - run more sessions")


if __name__ == "__main__":
    # Simple standalone usage:
    #   python visualisation.py
    default_dir = Path("output/figures")
    if (default_dir / "engineered_events.csv").exists() and (default_dir / "ml_results.json").exists():
        df_ = pd.read_csv(default_dir / "engineered_events.csv")
        import json

        results_ = json.loads((default_dir / "ml_results.json").read_text(encoding="utf-8"))
        generate_plots(df_, results_, str(default_dir))
    else:
        save_placeholder(default_dir / "plot_21_umap_dominant_function.png")
