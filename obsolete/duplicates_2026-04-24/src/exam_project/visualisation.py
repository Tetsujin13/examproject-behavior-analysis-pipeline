from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
try:
    import seaborn as sns
except Exception:  # pragma: no cover
    sns = None
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split


AGENT_COLORS = {
    "a_mediator": "#1f77b4",
    "a_enforcer": "#d62728",
    "a_strategist": "#9467bd",
    "a_catalyst": "#ff7f0e",
    "a_advocate": "#2ca02c",
}
SCENARIO_COLORS = {"adversarial": "#202020", "cooperative": "#6f6f6f", "competitive": "#b3b3b3"}


def _setup() -> None:
    if sns is not None:
        sns.set_theme(style="whitegrid", font_scale=1.0)
    else:
        plt.style.use("ggplot")
    plt.rcParams["axes.labelsize"] = 10
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10


def _save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / name, dpi=180)
    plt.close(fig)


def _safe_plot(fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except Exception:
        pass


def generate_all_figures(
    processed_csv: str | Path = "output/models/engineered_events.csv",
    ml_report_json: str | Path = "output/models/ml_pipeline_report.json",
    output_dir: str | Path = "output/figures",
) -> dict[str, Any]:
    _setup()
    out = Path(output_dir)
    df = pd.read_csv(processed_csv)
    report = json.loads(Path(ml_report_json).read_text(encoding="utf-8"))

    _safe_plot(_plot_corr_heatmap, df, out)
    _safe_plot(_plot_stress_distributions, df, out)
    _safe_plot(_plot_action_type_heatmap, df, out)
    _safe_plot(_plot_stress_trajectories, df, out)
    _safe_plot(_plot_shadow_escalation_by_agent, df, out)
    _safe_plot(_plot_rf_importance, report, out)
    _safe_plot(_plot_rf_confusion_placeholder, df, out)
    _safe_plot(_plot_rf_personality_signal, report, out)
    _safe_plot(_plot_lr_coefficients, report, out)
    _safe_plot(_plot_lr_roc_placeholder, df, out)
    _safe_plot(_plot_lr_precision_recall, report, out)
    _safe_plot(_plot_lstm_placeholders, out)
    _safe_plot(_plot_kmeans_silhouette, report, out)
    _safe_plot(_plot_kmeans_radar, report, out)
    _safe_plot(_plot_kmeans_membership, df, report, out)
    _safe_plot(_plot_umap_placeholders, report, out)
    return {"figures_dir": str(out)}


def _plot_corr_heatmap(df: pd.DataFrame, out: Path) -> None:
    num = df.select_dtypes(include=[np.number]).corr()
    fig, ax = plt.subplots(figsize=(12, 8))
    if sns is not None:
        sns.heatmap(num, ax=ax, cmap="mako", cbar=True)
    else:
        ax.imshow(num.fillna(0).to_numpy(), aspect="auto")
    _save(fig, out, "corr_heatmap.png")


def _plot_stress_distributions(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    if sns is not None:
        sns.violinplot(data=df, x="agent_id", y="stress_level", palette=AGENT_COLORS, ax=ax)
    else:
        for aid, g in df.groupby("agent_id"):
            ax.scatter([aid] * len(g), g["stress_level"], s=8, alpha=0.5)
    _save(fig, out, "stress_distributions.png")


def _plot_action_type_heatmap(df: pd.DataFrame, out: Path) -> None:
    if "scenario_id" not in df:
        df = df.assign(scenario_id="unknown")
    piv = (
        df.groupby(["agent_id", "scenario_id", "action_type"]).size()
        .groupby(level=[0, 1]).apply(lambda s: s / max(1, s.sum()))
        .reset_index(name="prop")
    )
    matrix = piv.pivot_table(index=["agent_id", "scenario_id"], columns="action_type", values="prop", fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 6))
    if sns is not None:
        sns.heatmap(matrix, cmap="crest", ax=ax)
    else:
        ax.imshow(matrix.to_numpy(), aspect="auto")
    _save(fig, out, "action_type_heatmap.png")


def _plot_stress_trajectories(df: pd.DataFrame, out: Path) -> None:
    agg = df.groupby(["agent_id", "turn_index"])["stress_level"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    for aid, g in agg.groupby("agent_id"):
        ax.plot(g["turn_index"], g["stress_level"], label=aid, color=AGENT_COLORS.get(aid))
    ax.legend(fontsize=8)
    _save(fig, out, "stress_trajectories.png")


def _plot_shadow_escalation_by_agent(df: pd.DataFrame, out: Path) -> None:
    if "scenario_id" not in df:
        df = df.assign(scenario_id="unknown")
    agg = df.groupby(["agent_id", "scenario_id"])["shadow_depth"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    if sns is not None:
        sns.barplot(data=agg, x="agent_id", y="shadow_depth", hue="scenario_id", ax=ax)
    else:
        for i, (sid, g) in enumerate(agg.groupby("scenario_id")):
            ax.bar(np.arange(len(g)) + i * 0.2, g["shadow_depth"], width=0.2, label=sid)
        ax.set_xticks(np.arange(len(agg["agent_id"].unique())))
        ax.set_xticklabels(sorted(agg["agent_id"].unique()))
        ax.legend()
    _save(fig, out, "shadow_escalation_by_agent.png")


def _plot_rf_importance(report: dict[str, Any], out: Path) -> None:
    imp = report["technique_1"]["feature_importance"]
    top = pd.Series(imp).sort_values(ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(8, 6))
    top.sort_values().plot(kind="barh", ax=ax, color="#4c78a8")
    _save(fig, out, "rf_feature_importance.png")


def _plot_rf_confusion_placeholder(df: pd.DataFrame, out: Path) -> None:
    x = df.select_dtypes(include=[np.number]).fillna(0)
    y = df["action_type"]
    if len(y.unique()) < 2:
        return
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    from sklearn.ensemble import RandomForestClassifier

    m = RandomForestClassifier(n_estimators=150, random_state=42).fit(x_train, y_train)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_estimator(m, x_test, y_test, ax=ax, xticks_rotation=45)
    _save(fig, out, "rf_confusion_matrix.png")


def _plot_rf_personality_signal(report: dict[str, Any], out: Path) -> None:
    vals = [report["technique_1"]["accuracy_with"], report["technique_1"]["accuracy_without"]]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["with_personality", "without_personality"], vals, color=["#4c78a8", "#f58518"])
    ax.set_ylim(0, 1)
    _save(fig, out, "rf_personality_signal.png")


def _plot_lr_coefficients(report: dict[str, Any], out: Path) -> None:
    coef = pd.Series(report["technique_2"].get("coefficients", {})).head(20)
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2ca02c" if v > 0 else "#d62728" for v in coef.values]
    coef.sort_values().plot(kind="barh", ax=ax, color=colors)
    _save(fig, out, "lr_coefficients.png")


def _plot_lr_roc_placeholder(df: pd.DataFrame, out: Path) -> None:
    if "shadow_escalation_5t" not in df:
        return
    frame = df.dropna(subset=["shadow_escalation_5t"])
    if frame.empty or frame["shadow_escalation_5t"].nunique() < 2:
        return
    x = frame.select_dtypes(include=[np.number]).drop(columns=["shadow_escalation_5t"], errors="ignore").fillna(0)
    y = frame["shadow_escalation_5t"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(max_iter=400).fit(x_train, y_train)
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(m, x_test, y_test, ax=ax)
    _save(fig, out, "lr_roc_curves.png")


def _plot_lr_precision_recall(report: dict[str, Any], out: Path) -> None:
    pr = report["technique_2"].get("precision_recall", {})
    p, r = pr.get("precision", []), pr.get("recall", [])
    if not p or not r:
        return
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(r, p, color="#4c78a8")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    _save(fig, out, "lr_precision_recall.png")


def _plot_lstm_placeholders(out: Path) -> None:
    for name in ["lstm_trajectories.png", "lstm_rmse_by_agent.png", "lstm_vs_baseline.png"]:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, name.replace(".png", ""), ha="center", va="center")
        ax.set_axis_off()
        _save(fig, out, name)


def _plot_kmeans_silhouette(report: dict[str, Any], out: Path) -> None:
    sil = report["technique_4"]["silhouette_scores"]
    keys = sorted(int(k) for k in sil.keys())
    vals = [sil[str(k)] if str(k) in sil else sil[k] for k in keys]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(keys, vals, marker="o")
    _save(fig, out, "kmeans_silhouette.png")


def _plot_kmeans_radar(report: dict[str, Any], out: Path) -> None:
    sf = pd.DataFrame(report["technique_4"]["session_features"])
    if sf.empty:
        return
    labels = [c for c in sf.columns if c != "session_id"][:6]
    vals = sf[labels].mean().to_numpy()
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    vals = np.concatenate([vals, vals[:1]])
    angles = np.concatenate([angles, angles[:1]])
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, polar=True)
    ax.plot(angles, vals)
    ax.fill(angles, vals, alpha=0.2)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    _save(fig, out, "kmeans_radar.png")


def _plot_kmeans_membership(df: pd.DataFrame, report: dict[str, Any], out: Path) -> None:
    sf = pd.DataFrame(report["technique_4"]["session_features"])
    labels = report["technique_4"]["cluster_labels"]
    if sf.empty:
        return
    sf["cluster"] = labels
    # fallback approximate join by session_id only
    meta = df[["session_id", "agent_id"]].drop_duplicates()
    merged = sf.merge(meta, on="session_id", how="left")
    table = pd.crosstab(merged["agent_id"], merged["cluster"], normalize="index")
    fig, ax = plt.subplots(figsize=(8, 5))
    table.plot(kind="bar", stacked=True, ax=ax)
    _save(fig, out, "kmeans_membership.png")


def _plot_umap_placeholders(report: dict[str, Any], out: Path) -> None:
    emb = report["technique_5"].get("embedding") if isinstance(report.get("technique_5"), dict) else None
    names = ["umap_by_agent.png", "umap_by_scenario.png", "umap_by_cluster.png", "umap_by_dominant_function.png"]
    for name in names:
        fig, ax = plt.subplots(figsize=(6, 5))
        if emb:
            arr = np.array(emb)
            ax.scatter(arr[:, 0], arr[:, 1], s=18)
        else:
            ax.text(0.5, 0.5, "UMAP unavailable", ha="center", va="center")
        _save(fig, out, name)
