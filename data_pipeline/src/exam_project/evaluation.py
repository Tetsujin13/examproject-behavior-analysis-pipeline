import json

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

# function that attempts to load matplotlib and returns none if it's not installed.
def load_pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ModuleNotFoundError:
        return None

# A function that returns the category column if it's stored raw or is one-hot encoded.
# If the column exists, it uses it directly. If not, it will look for the columns with the prefix "name_".
def resolve_categorical(df, name):
    if name in df.columns:
        return df[name].astype(str)

    prefix = name + "_"
    one_hot_cols = []
    for col in df.columns:
        if col.startswith(prefix):
            one_hot_cols.append(col)
    if not one_hot_cols:
        return None

    # idxmax is used to find the column that has values and is used to extract the category name.gives us the column name with the largest value (which is 1
    # axis=1 is used to search across rows and the str.replace removes whatever is in front of the name.
    return df[one_hot_cols].idxmax(axis=1).str.replace(prefix, "", regex=False)

# a function that works as a fallback system. It returns the story label for each row as
# this is the identifier for which story is run for the raw data and decides which plot gets produced for the data.
# If the story_label is missing, returns keyerror message.
def resolve_story(df):
    if "story_label" in df.columns:
        return df["story_label"].astype(str)

    raise KeyError(
        "'story_label' column in dataframe is missing. "
        "Available columns: " + str(list(df.columns))
    )

# Plot functions -------------------

# a function that creates a bar chart that shows how often each action type occurs.
# value_counts is used because only the frequency of the category is needed.
def save_decision_distribution(df_processed, out_path):
    plt = load_pyplot()
    if plt is None:
        return
    action = resolve_categorical(df_processed, "action_type")
    if action is None:
        return
    ax = action.value_counts().plot(kind="bar", figsize=(9, 5), color="#2a6f97")
    ax.set_title("Decision Distribution by Action Type")
    ax.set_xlabel("Action Type")
    ax.set_ylabel("Count")
    ax.figure.tight_layout()
    ax.figure.savefig(out_path, dpi=160)
    plt.close(ax.figure)

# a function that plots the archetype-level bravery, risk and cooperation.
# uses groupby().agg() to reduce many rows into one point for each archetype.
def save_personality_vs_behavior(df_raw, out_path):
    plt = load_pyplot()
    if plt is None:
        return

    archetype = resolve_categorical(df_raw, "archetype")
    if archetype is None:
        return

    temp = df_raw.copy()
    temp["archetype_resolved"] = archetype

    summary = (
        temp.groupby("archetype_resolved")
        .agg(
            mean_bravery=("bravery", "mean"),
            mean_risk=("risk_level", "mean"),
            mean_cooperation=("cooperation_level", "mean"),
        )
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    scatter = ax.scatter(
        summary["mean_bravery"],
        summary["mean_risk"],
        c=summary["mean_cooperation"],
        s=90,
        cmap="viridis",
        edgecolors="black",
        linewidth=0.5,
    )

    for _, row in summary.iterrows():
        ax.annotate(
            row["archetype_resolved"],
            (row["mean_bravery"], row["mean_risk"]),
            textcoords="offset points",
            xytext=(4, 4),
            ha="left",
            fontsize=8,
        )

    ax.set_title("Archetype Mean Bravery vs Mean Risk")
    ax.set_xlabel("Mean Bravery")
    ax.set_ylabel("Mean Risk Level")
    fig.colorbar(scatter, ax=ax, label="Mean Cooperation Level")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

# a function that plots the k-means clusters into a 2D PCA.
# a loop was used for cluster_id to handle the cluster count.
def save_cluster_plot(cluster_df, out_path):
    plt = load_pyplot()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for cluster_id, chunk in cluster_df.groupby("cluster_id"):
        ax.scatter(
            chunk["pca_x"],
            chunk["pca_y"],
            s=12,
            alpha=0.55,
            label="Cluster " + str(cluster_id),
        )
    ax.set_title("Cluster Visualization (PCA)")
    ax.set_xlabel("PCA X")
    ax.set_ylabel("PCA Y")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

# A function that plots the behavior trends against the turn index.
# groupby() is used to calculate the mean risk and cooperation per turn.
def save_behavior_drift(df_raw, out_path):
    plt = load_pyplot()
    if plt is None:
        return

    if "turn_index" not in df_raw.columns:
        return

    drift = (
        df_raw.groupby("turn_index")[["risk_level", "cooperation_level"]]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(drift["turn_index"], drift["risk_level"], label="Mean risk level")
    ax.plot(drift["turn_index"], drift["cooperation_level"], label="Mean cooperation level")

    ax.set_title("Behavior by Turn Index")
    ax.set_xlabel("Turn Index")
    ax.set_ylabel("Mean Level")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

# A function that compares the weighted F1 with the baseline and machine learning models.
def save_model_comparison(ml_summary, out_path):
    plt = load_pyplot()
    if plt is None:
        return

    honest = ml_summary.get("supervised_honest", {})
    proxy = ml_summary.get("supervised_with_proxy", {})

    labels = [
        "Baseline",
        "RF honest",
        "SVM honest",
        "RF with proxy",
        "SVM with proxy",
    ]

    values = [
        honest.get("baseline_f1_weighted"),
        honest.get("random_forest_f1_weighted"),
        honest.get("svm_f1_weighted"),
        proxy.get("random_forest_f1_weighted"),
        proxy.get("svm_f1_weighted"),
    ]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, values)
    ax.set_title("Model Comparison by Weighted F1")
    ax.set_ylabel("Weighted F1")
    ax.set_ylim(0, 1.05)

    for bar, value in zip(bars, values):
        if value is not None:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.02,
                format(value, ".3f"),
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

# A function that creates a heatmap of the action_type for each archetype.
# normalize="index" converts rows into percentages for comparison.
def save_archetype_action_heatmap(df_processed, out_path):
    plt = load_pyplot()
    if plt is None:
        return

    archetype = resolve_categorical(df_processed, "archetype")
    action = resolve_categorical(df_processed, "action_type")
    if archetype is None or action is None:
        return

    table = pd.crosstab(archetype, action, normalize="index") * 100

    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(table.values, aspect="auto")

    ax.set_title("Action Type Distribution by Archetype (%)")
    ax.set_xlabel("Action Type")
    ax.set_ylabel("Archetype")

    ax.set_xticks(range(len(table.columns)))
    ax.set_xticklabels(table.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(table.index)))
    ax.set_yticklabels(table.index)

    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.iloc[i, j]
            if value >= 5:
                ax.text(j, i, format(value, ".0f"), ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax, label="Percentage of archetype decisions")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

# a function that compares the mean of the behavior features between stories with side by side bars.
def save_story_behavior_comparison(df_raw, out_path):
    plt = load_pyplot()
    if plt is None:
        return

    temp = df_raw.copy()
    temp["story_resolved"] = resolve_story(temp)

    summary = (
        temp.groupby("story_resolved")
        .agg(
            mean_risk=("risk_level", "mean"),
            mean_cooperation=("cooperation_level", "mean"),
            mean_rule_violation=("rule_violation", "mean"),
            rows=("story_resolved", "size"),
        )
        .reset_index()
        .sort_values("story_resolved")
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(summary))
    width = 0.25

    ax.bar(x - width, summary["mean_risk"], width, label="Mean risk")
    ax.bar(x, summary["mean_cooperation"], width, label="Mean cooperation")
    ax.bar(x + width, summary["mean_rule_violation"], width, label="Mean rule violation")

    ax.set_title("Behavioral Feature Comparison by Story")
    ax.set_xlabel("Story")
    ax.set_ylabel("Mean Level")
    ax.set_xticks(x)
    ax.set_xticklabels(summary["story_resolved"])
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# A function that creates a plot for archetypes against bravery and risk levels for each story.
def save_story_personality_vs_behavior(df_raw, out_path):
    plt = load_pyplot()
    if plt is None:
        return

    archetype = resolve_categorical(df_raw, "archetype")
    if archetype is None:
        return

    temp = df_raw.copy()
    temp["archetype_resolved"] = archetype
    temp["story_resolved"] = resolve_story(temp)

    summary = (
        temp.groupby(["story_resolved", "archetype_resolved"])
        .agg(
            mean_bravery=("bravery", "mean"),
            mean_risk=("risk_level", "mean"),
            mean_cooperation=("cooperation_level", "mean"),
        )
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    for story, chunk in summary.groupby("story_resolved"):
        ax.scatter(
            chunk["mean_bravery"],
            chunk["mean_risk"],
            s=90,
            alpha=0.75,
            label=story,
            edgecolors="black",
            linewidth=0.5,
        )

        for _, row in chunk.iterrows():
            ax.annotate(
                row["archetype_resolved"],
                (row["mean_bravery"], row["mean_risk"]),
                textcoords="offset points",
                xytext=(4, 4),
                ha="left",
                fontsize=7,
            )

    ax.set_title("Archetype Mean Bravery vs Mean Risk by Story")
    ax.set_xlabel("Mean Bravery")
    ax.set_ylabel("Mean Risk Level")
    ax.legend(title="Story", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

# A function that creates a heatmap for archetype actions per story with subplots.
def save_story_archetype_action_heatmap(df_processed, out_path):
    plt = load_pyplot()
    if plt is None:
        return

    archetype = resolve_categorical(df_processed, "archetype")
    action = resolve_categorical(df_processed, "action_type")
    if archetype is None or action is None:
        return

    temp = df_processed.copy()
    temp["archetype_resolved"] = archetype
    temp["action_resolved"] = action
    temp["story_resolved"] = resolve_story(temp)

    stories = sorted(temp["story_resolved"].unique())
    fig, axes = plt.subplots(
        len(stories),
        1,
        figsize=(12, 4 * len(stories)),
        squeeze=False,
    )

    for i, story in enumerate(stories):
        ax = axes[i][0]
        chunk = temp[temp["story_resolved"] == story]

        table = pd.crosstab(
            chunk["archetype_resolved"],
            chunk["action_resolved"],
            normalize="index",
        ) * 100

        im = ax.imshow(table.values, aspect="auto")
        ax.set_title("Action Type Distribution by Archetype (%) — " + story)
        ax.set_xlabel("Action Type")
        ax.set_ylabel("Archetype")

        ax.set_xticks(range(len(table.columns)))
        ax.set_xticklabels(table.columns, rotation=35, ha="right")
        ax.set_yticks(range(len(table.index)))
        ax.set_yticklabels(table.index)

        for r in range(table.shape[0]):
            for c in range(table.shape[1]):
                value = table.iloc[r, c]
                if value >= 10:
                    ax.text(c, r, format(value, ".0f"), ha="center", va="center", fontsize=7)

        fig.colorbar(im, ax=ax, label="% of archetype decisions")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

# A function that plots the cluster story percentage to see the distribution.
def save_story_cluster_distribution(cluster_df, out_path):
    plt = load_pyplot()
    if plt is None:
        return

    temp = cluster_df.copy()
    temp["story_resolved"] = resolve_story(temp)

    table = pd.crosstab(
        temp["story_resolved"],
        temp["cluster_id"],
        normalize="index",
    ) * 100

    table = table.sort_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    table.plot(kind="bar", stacked=True, ax=ax)

    ax.set_title("Cluster Distribution by Story")
    ax.set_xlabel("Story")
    ax.set_ylabel("Percentage of story rows")
    ax.legend(title="Cluster", fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

# a function that plots the mean risk and cooperation by turn index for each story.
def save_story_behavior_by_turn(df_raw, out_path):
    plt = load_pyplot()
    if plt is None:
        return

    if "turn_index" not in df_raw.columns:
        return

    temp = df_raw.copy()
    temp["story_resolved"] = resolve_story(temp)

    summary = (
        temp.groupby(["story_resolved", "turn_index"])
        .agg(
            mean_risk=("risk_level", "mean"),
            mean_cooperation=("cooperation_level", "mean"),
        )
        .reset_index()
        .sort_values(["story_resolved", "turn_index"])
    )

    stories = sorted(summary["story_resolved"].unique())

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    for story in stories:
        chunk = summary[summary["story_resolved"] == story]

        axes[0].plot(
            chunk["turn_index"],
            chunk["mean_risk"],
            marker="o",
            label=story,
        )

        axes[1].plot(
            chunk["turn_index"],
            chunk["mean_cooperation"],
            marker="o",
            label=story,
        )

    axes[0].set_title("Mean Risk by Turn Index and Story")
    axes[0].set_ylabel("Mean Risk")
    axes[0].legend(title="Story", fontsize=8)

    axes[1].set_title("Mean Cooperation by Turn Index and Story")
    axes[1].set_xlabel("Turn Index")
    axes[1].set_ylabel("Mean Cooperation")
    axes[1].legend(title="Story", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

# a function that creates a boxplot showing the variability of the behavior between sessions within each story.
# The boxplot shows the spread, median and outliers.
def save_story_session_variability(df_raw, out_path):
    plt = load_pyplot()
    if plt is None:
        return

    temp = df_raw.copy()
    temp["story_resolved"] = resolve_story(temp)

    if "session_id" in temp.columns:
        session_col = "session_id"
    elif "run_id" in temp.columns:
        session_col = "run_id"
    else:
        return

    session_summary = (
        temp.groupby(["story_resolved", session_col])
        .agg(
            mean_risk=("risk_level", "mean"),
            mean_cooperation=("cooperation_level", "mean"),
        )
        .reset_index()
    )

    stories = sorted(session_summary["story_resolved"].unique())
    risk_data = [
        session_summary[session_summary["story_resolved"] == story]["mean_risk"].dropna()
        for story in stories
    ]
    coop_data = [
        session_summary[session_summary["story_resolved"] == story]["mean_cooperation"].dropna()
        for story in stories
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=False)

    axes[0].boxplot(risk_data, labels=stories)
    axes[0].set_title("Risk Variability Across Sessions")
    axes[0].set_xlabel("Story")
    axes[0].set_ylabel("Mean Risk per Session")

    axes[1].boxplot(coop_data, labels=stories)
    axes[1].set_title("Cooperation Variability Across Sessions")
    axes[1].set_xlabel("Story")
    axes[1].set_ylabel("Mean Cooperation per Session")

    fig.suptitle("Session-Level Behavioral Variability by Story")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

# a function that compares the standard deviation of the behaviors between stories.
def save_story_variance_summary(df_raw, out_path):
    plt = load_pyplot()
    if plt is None:
        return

    temp = df_raw.copy()
    temp["story_resolved"] = resolve_story(temp)

    summary = (
        temp.groupby("story_resolved")
        .agg(
            risk_std=("risk_level", "std"),
            cooperation_std=("cooperation_level", "std"),
            bravery_std=("bravery", "std"),
            caution_std=("caution", "std"),
        )
        .reset_index()
        .sort_values("story_resolved")
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(summary))
    width = 0.2

    ax.bar(x - 1.5 * width, summary["risk_std"], width, label="Risk std")
    ax.bar(x - 0.5 * width, summary["cooperation_std"], width, label="Cooperation std")
    ax.bar(x + 0.5 * width, summary["bravery_std"], width, label="Bravery std")
    ax.bar(x + 1.5 * width, summary["caution_std"], width, label="Caution std")

    ax.set_title("Behavioral Variability by Story")
    ax.set_xlabel("Story")
    ax.set_ylabel("Standard Deviation")
    ax.set_xticks(x)
    ax.set_xticklabels(summary["story_resolved"])
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

# Functions for finding ---------------

# a function that compares the best supervised model against a rule-based baseline and chooses it for reporting.
def find_model_vs_baseline(supervised):
    baseline = supervised.get("baseline_f1_weighted")
    rf = supervised.get("random_forest_f1_weighted")
    svm = supervised.get("svm_f1_weighted")
    if baseline is None or (rf is None and svm is None):
        return None

    if rf is not None and (svm is None or rf >= svm):
        best_name = "Random Forest"
        best_score = rf
    else:
        best_name = "SVM"
        best_score = svm

    delta = best_score - baseline
    if delta > 0:
        direction = "outperforms"
    else:
        direction = "underperforms"

    return (
        best_name + " " + direction + " the rule-based baseline on weighted F1 "
        + "(" + format(best_score, ".3f") + " vs " + format(baseline, ".3f")
        + ", delta " + format(delta, "+.3f") + "). "
        + "Reported on honest feature set (target-leaking columns excluded)."
    )

# A function that summarizes the distribution of outcome labels in the dataset.
# the value_counts(normalize=True) converts the counts into percentage.
def find_outcome_distribution(df):
    if "outcome_label" not in df.columns or len(df) == 0:
        return None
    counts = df["outcome_label"].value_counts(normalize=True)
    parts = []
    for label, pct in counts.items():
        parts.append(label + " " + format(pct, ".0%"))
    return "Outcome distribution across " + str(len(df)) + " turns: " + ", ".join(parts) + "."

# a function that calculates cramer's V effect size from chi-squared results.
# normalizes the results between 0 and 1.
def cramers_v(chi2, n, shape):
    rows, cols = shape
    k = min(rows, cols) - 1
    if k <= 0 or n <= 0:
        return 0.0
    return float(np.sqrt(chi2 / (n * k)))

# converts the cramer's V into a readable label with thresholds.
def interpret_cramers_v(v):
    if v < 0.1:
        return "negligibly"
    if v < 0.3:
        return "weakly"
    if v < 0.5:
        return "moderately"
    return "strongly"

# a function that tests archetype and action selection if they are statistically significant.
# uses the chi-squared and cramer's V to categorically find the relationship (which archetype picks which action type).
def find_archetype_action_association(df_processed):
    archetype = resolve_categorical(df_processed, "archetype")
    action = resolve_categorical(df_processed, "action_type")
    if archetype is None or action is None:
        return None

    contingency = pd.crosstab(archetype, action)
    if contingency.empty or contingency.shape[0] < 2 or contingency.shape[1] < 2:
        return None

    chi2, p_value, dof, expected = chi2_contingency(contingency.values)
    n = int(contingency.values.sum())
    v = cramers_v(chi2, n, contingency.shape)
    strength = interpret_cramers_v(v)

    # This finds the most over-represented archetype-action pair seen against the per-action average.
    pct = contingency.div(contingency.sum(axis=1), axis=0) * 100
    diff_from_mean = pct - pct.mean(axis=0)
    flat_idx = np.unravel_index(diff_from_mean.values.argmax(), diff_from_mean.shape)
    arch_label = pct.index[flat_idx[0]]
    act_label = pct.columns[flat_idx[1]]
    arch_pct = float(pct.iloc[flat_idx])
    avg_pct = float(pct[act_label].mean())

    if p_value < 0.001:
        p_str = "p < 0.001"
    else:
        p_str = "p = " + format(p_value, ".3f")

    return (
        "Archetype and action selection are " + strength + " associated "
        + "(chi2 = " + format(chi2, ".1f") + ", df = " + str(dof) + ", "
        + p_str + ", Cramer's V = " + format(v, ".2f") + "). "
        + "Most differentiated pair: " + arch_label + " picks " + act_label + " "
        + format(arch_pct, ".0f") + "% of decisions vs " + format(avg_pct, ".0f")
        + "% average across archetypes. "
        + "Personality reaches agents through action choice rather than continuous "
        + "behavioral measures."
    )


# A minimum threshold for over-representation for a cluster to be counted as meaningful.
MEANINGFUL_CLUSTER_RATIO = 1.5

# A minimum threshold for cluster fractions to avoid that rare false positives affect the results a lot.
MIN_CLUSTER_SHARE_PCT = 10.0

# a function that identifies the most over-represented feature value in a cluster.
# loops to test several category axes.
# Skips values that are too small of the cluster to be considered a label.
def get_cluster_dominant_axis(cluster_df, cluster_id, axis_columns):
    in_cluster = cluster_df[cluster_df["cluster_id"] == cluster_id]
    if in_cluster.empty:
        return None

    candidates = []
    for axis_name in axis_columns:
        col = resolve_categorical(cluster_df, axis_name)
        if col is None:
            continue
        cluster_col = col.loc[in_cluster.index]
        cluster_dist = cluster_col.value_counts(normalize=True) * 100
        overall_dist = col.value_counts(normalize=True) * 100
        if cluster_dist.empty:
            continue

        for value, cluster_pct in cluster_dist.items():
            if cluster_pct < MIN_CLUSTER_SHARE_PCT:
                continue
            baseline = float(overall_dist.get(value, 0.0))
            if baseline > 0:
                ratio = cluster_pct / baseline
            else:
                ratio = float("inf")
            candidates.append((axis_name, str(value), float(cluster_pct), baseline, float(ratio)))

    if not candidates:
        return None

    best = candidates[0]
    for c in candidates[1:]:
        if c[4] > best[4]:
            best = c
    return best

# a function that finds if clusters contain meaningful behavior structures.
# It searches within each cluster to find the most distinct feature (archetype, action or decision point).
# If the over-representation is above the threshold, the cluster is categorized as meaningful enough.
# reports in three different ways depending on the findings.
def find_cluster_composition(cluster_df, unsupervised):
    summary = unsupervised.get("cluster_summary") or []
    if not summary or "cluster_id" not in cluster_df.columns:
        return None

    axis_columns = ["archetype", "action_type", "decision_point"]
    cluster_ids = sorted(cluster_df["cluster_id"].unique())

    meaningful = []
    structural_count = 0

    for cid in cluster_ids:
        n = int((cluster_df["cluster_id"] == cid).sum())
        result = get_cluster_dominant_axis(cluster_df, cid, axis_columns)
        if result is None:
            structural_count += 1
            continue
        axis, value, pct, baseline, ratio = result
        if ratio >= MEANINGFUL_CLUSTER_RATIO:
            meaningful.append((cid, axis, value, pct, baseline, ratio, n))
        else:
            structural_count += 1

    total = len(cluster_ids)

    if not meaningful and structural_count == total:
        return (
            "All " + str(total) + " clusters reflect structural / simulation-run partitioning "
            + "rather than behavioral differentiation: no cluster shows >"
            + str(MEANINGFUL_CLUSTER_RATIO) + "x over-representation on archetype, action, or scene type."
        )

    parts = []
    for cid, axis, value, pct, baseline, ratio, n in meaningful:
        parts.append(
            "Cluster " + str(cid) + " (n=" + str(n) + ") is defined by "
            + axis + "=" + value + " ("
            + format(pct, ".0f") + "% of cluster vs "
            + format(baseline, ".0f") + "% baseline, "
            + format(ratio, ".1f") + "x)"
        )
    meaningful_str = "; ".join(parts)

    if structural_count > 0:
        if structural_count == 1:
            tail = "The remaining 1 cluster reflects simulation-run partitioning "
        else:
            tail = "The remaining " + str(structural_count) + " clusters reflect simulation-run partitioning "
        return (
            "K-Means surfaces " + str(len(meaningful)) + " of " + str(total)
            + " clusters as substantively meaningful: " + meaningful_str + ". "
            + tail + "with proportional archetype/action/scene composition."
        )

    return "All " + str(total) + " clusters are substantively meaningful: " + meaningful_str + "."


# summarizes how leakage changes the model performance.
# compares the honest and proxy random forest scores.
def find_leakage(leakage_analysis):
    if not leakage_analysis:
        return None
    rf_with = leakage_analysis.get("rf_f1_with_proxy")
    rf_honest = leakage_analysis.get("rf_f1_honest")
    delta = leakage_analysis.get("rf_f1_delta")
    leaked = leakage_analysis.get("leaked_features", [])
    if rf_with is None or rf_honest is None:
        return None
    return (
        "Target-leakage diagnostic: removing " + str(leaked) + " from features drops Random Forest "
        + "F1 from " + format(rf_with, ".3f") + " (with proxy) to "
        + format(rf_honest, ".3f") + " (honest), a delta of "
        + format(delta, "+.3f") + ". "
        + "The honest score is the defensible performance number."
    )

# Creates story-level behavior and clustering summaries.
def compute_story_level_diagnostics(df_raw, df_processed, cluster_df):
    diagnostics = {}

    raw = df_raw.copy()
    raw["story_resolved"] = resolve_story(raw)

    diagnostics["story_behavior_summary"] = (
        raw.groupby("story_resolved")
        .agg(
            rows=("story_resolved", "size"),
            mean_risk=("risk_level", "mean"),
            mean_cooperation=("cooperation_level", "mean"),
            mean_rule_violation=("rule_violation", "mean"),
        )
        .reset_index()
        .to_dict(orient="records")
    )

    archetype = resolve_categorical(df_processed, "archetype")
    action = resolve_categorical(df_processed, "action_type")

    if archetype is not None and action is not None:
        processed = df_processed.copy()
        processed["story_resolved"] = resolve_story(processed)
        processed["archetype_resolved"] = archetype
        processed["action_resolved"] = action

        counts = (
            processed.groupby(["story_resolved", "archetype_resolved", "action_resolved"])
            .size()
            .reset_index(name="count")
        )

        totals = (
            counts.groupby(["story_resolved", "archetype_resolved"])["count"]
            .transform("sum")
        )

        counts["percentage"] = 100 * counts["count"] / totals

        diagnostics["story_archetype_action_percent"] = counts.to_dict(orient="records")
    else:
        diagnostics["story_archetype_action_percent"] = []

    if "cluster_id" in cluster_df.columns:
        clusters = cluster_df.copy()
        clusters["story_resolved"] = resolve_story(clusters)

        diagnostics["story_cluster_distribution_percent"] = (
            pd.crosstab(
                clusters["story_resolved"],
                clusters["cluster_id"],
                normalize="index",
            ) * 100
        ).reset_index().to_dict(orient="records")

    return diagnostics

# generates the main findings list for the evaluation report.
# None values are filtered out so that failed checks are skipped.
def compute_key_patterns(df_raw, df_processed, cluster_df, ml_summary):
    if "supervised_honest" in ml_summary:
        supervised = ml_summary["supervised_honest"]
    elif "supervised" in ml_summary:
        supervised = ml_summary["supervised"]
    else:
        supervised = {}

    unsupervised = ml_summary.get("unsupervised", {}) or {}
    leakage = ml_summary.get("leakage_analysis", {}) or {}

    candidates = [
        find_model_vs_baseline(supervised),
        find_outcome_distribution(df_raw),
        find_archetype_action_association(df_processed),
        find_cluster_composition(cluster_df, unsupervised),
        find_leakage(leakage),
    ]
    return [c for c in candidates if c is not None]

# creates methodological limitations for the evaluation report.
def compute_limitations(df_raw, ml_summary, plots_generated):
    limitations = [
        "Rule matching is keyword-based and not semantic retrieval.",
        "Simulation behavior is synthetic and does not include live players.",
        "Outcome labels are generated from modeled probability, not human annotations.",
        "Continuous behavioral measures (risk_level, cooperation_level) are derived from "
        "DM narrative tone rather than agent decisions, so they reflect scene mood rather "
        "than personality. Personality differentiation is measured via action selection "
        "(chi-squared / Cramer's V) instead of continuous-trait correlation.",
        "K-Means clustering operates on a feature matrix dominated by one-hot-encoded "
        "categorical columns (archetype, decision_point, action_type), which produces "
        "geometrically tight clusters (silhouette ~0.74) but tends to surface structural "
        "groupings (simulation-run / scenario partitioning) rather than behavioral ones. "
        "Cluster composition is diagnosed in `key_patterns` to distinguish meaningful "
        "clusters from structural ones.",
    ]

    # adds a limitation if this run shows target leakage.
    # A delta above 0.05 means proxy features noticeably inflated the models performance.
    leakage = ml_summary.get("leakage_analysis", {}) or {}
    delta = leakage.get("rf_f1_delta")
    if delta is not None and delta > 0.05:
        leaked = leakage.get("leaked_features", [])
        limitations.append(
            "Identified target leakage in feature(s) " + str(leaked) + ": included version "
            + "inflates F1 by " + format(delta, "+.3f") + ". Honest metrics reported separately under "
            + "`supervised_honest`. Inflated metrics retained under `supervised_with_proxy` "
            + "for transparency."
        )

    # adds additional limitations based on the current evaluation results.
    if "supervised_honest" in ml_summary:
        supervised = ml_summary["supervised_honest"]
    elif "supervised" in ml_summary:
        supervised = ml_summary["supervised"]
    else:
        supervised = {}

    all_none = True
    for v in supervised.values():
        if v is not None:
            all_none = False
            break
    if all_none and supervised:
        limitations.append("Supervised metrics unavailable — dataset too small or single-class.")

    silhouette = (ml_summary.get("unsupervised") or {}).get("silhouette_score")
    if silhouette is not None and silhouette < 0.2:
        limitations.append("Cluster separation is weak (silhouette = " + format(silhouette, ".2f") + ").")

    if "outcome_label" in df_raw.columns and len(df_raw) > 0:
        rarest = int(df_raw["outcome_label"].value_counts().min())
        if rarest < 30:
            limitations.append("Class imbalance — rarest outcome class has only " + str(rarest) + " samples.")

    if not plots_generated:
        limitations.append("Plot generation skipped because matplotlib is not installed.")

    return limitations

# performs the full evaluation and report-generation pipeline.
# loads the raw events, clustering outputs and ML summary metrics from the report.
def run_evaluation(raw_csv, ml_summary_json, cluster_csv, plot_dir, report_dir, processed_csv=None):
    df_raw = pd.read_csv(raw_csv, low_memory=False)
    cluster_df = pd.read_csv(cluster_csv, low_memory=False)
    with open(ml_summary_json, "r", encoding="utf-8") as f:
        ml_summary = json.load(f)

    # Default location for processed CSV (matches what is produced by
    # processing.py): data/input/raw/raw_events.csv -> data/processed/processed_events.csv
    if processed_csv is None:
        processed_csv = raw_csv.parent.parent.parent / "processed" / "processed_events.csv"
    df_processed = pd.read_csv(processed_csv, low_memory=False)

    # Creates output directories before exporting plots.
    plot_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # predefines the plot output paths so they can be referenced in the json report.
    decision_plot = plot_dir / "decision_distribution.png"
    cluster_plot = plot_dir / "clusters_pca.png"
    model_plot = plot_dir / "model_comparison.png"
    story_behavior_plot = plot_dir / "story_behavior_comparison.png"
    story_personality_plot = plot_dir / "story_personality_vs_behavior.png"
    story_heatmap_plot = plot_dir / "story_archetype_action_heatmap.png"
    story_turn_plot = plot_dir / "story_behavior_by_turn.png"
    story_variance_summary_plot = plot_dir / "story_variance_summary.png"
    story_session_variability_plot = plot_dir / "story_session_variability.png"

    # plot generation
    plt = load_pyplot()
    plots = []
    if plt is not None:
        save_decision_distribution(df_processed, decision_plot)
        save_cluster_plot(cluster_df, cluster_plot)
        save_model_comparison(ml_summary, model_plot)
        save_story_behavior_comparison(df_raw, story_behavior_plot)
        save_story_personality_vs_behavior(df_raw, story_personality_plot)
        save_story_archetype_action_heatmap(df_processed, story_heatmap_plot)
        save_story_behavior_by_turn(df_raw, story_turn_plot)
        save_story_variance_summary(df_raw, story_variance_summary_plot)
        save_story_session_variability(df_raw, story_session_variability_plot)

        # stores the plot paths so they can be referenced.
        plots = [
            str(decision_plot),
            str(model_plot),
            str(cluster_plot),
            str(story_heatmap_plot),
            str(story_personality_plot),
            str(story_turn_plot),
            str(story_behavior_plot),
            str(story_variance_summary_plot),
            str(story_session_variability_plot),
        ]

    # computes the narrative findings and limitations for the final report.
    key_patterns = compute_key_patterns(df_raw, df_processed, cluster_df, ml_summary)
    limitations = compute_limitations(df_raw, ml_summary, plots_generated=(plt is not None))

    story_level_diagnostics = compute_story_level_diagnostics(
        df_raw,
        df_processed,
        cluster_df,
    )

    report_payload = {
        "metrics": ml_summary,
        "key_patterns": key_patterns,
        "story_level_diagnostics": story_level_diagnostics,
        "limitations": limitations,
        "plots": plots,
    }

    # exports the final report as a json.
    report_path = report_dir / "evaluation_summary.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    return report_payload
