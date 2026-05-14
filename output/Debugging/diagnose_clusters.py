"""
Cluster composition diagnostic.

The pipeline reports a high silhouette (~0.74) — clusters are well-separated.
But the cluster summary shows nearly identical means on the three behavioral
columns (risk_level, cooperation_level, rule_violation). This script answers
the obvious next question: what are the clusters ACTUALLY grouping on?

Hypotheses tested:
  - archetype membership (clusters = "who you are")
  - action_type preference (clusters = "what you do")
  - decision_point / scene (clusters = "what scenario you're in")

For each, we compute the composition of each cluster and compare it to the
overall population. A cluster that is, say, 80% catalysts when catalysts are
12% of the dataset, is identifying archetype as its primary axis.

Usage:
    python diagnose_clusters.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


CLUSTER_CSV = Path(
    r"C:\Users\steff\PycharmProjects\ExamProject\data_pipeline\data\models\cluster_assignments.csv"
)


def reverse_one_hot(df: pd.DataFrame, prefix: str) -> pd.Series | None:
    cols = [c for c in df.columns if c.startswith(prefix + "_")]
    if not cols:
        return None
    return df[cols].idxmax(axis=1).str.replace(prefix + "_", "", regex=False)


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def composition_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Cross-tab of cluster_id vs `by`, normalized so each row sums to 100%."""
    return pd.crosstab(df["cluster_id"], df[by], normalize="index") * 100


def baseline_distribution(df: pd.DataFrame, by: str) -> pd.Series:
    return df[by].value_counts(normalize=True) * 100


def dominant_value(row: pd.Series) -> tuple[str, float]:
    """Return (label, percentage) of the largest entry in a row."""
    label = row.idxmax()
    return label, float(row[label])


def main() -> None:
    print(f"Loading {CLUSTER_CSV}...")
    df = pd.read_csv(CLUSTER_CSV, low_memory=False)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns.")
    print(f"Cluster sizes: {df['cluster_id'].value_counts().sort_index().to_dict()}")

    df["archetype"] = reverse_one_hot(df, "archetype")
    df["action_type"] = reverse_one_hot(df, "action_type")
    df["decision_point"] = reverse_one_hot(df, "decision_point")

    # ----- ARCHETYPE composition -----
    section("CLUSTER vs ARCHETYPE — % of each cluster that is each archetype")
    arch_table = composition_table(df, "archetype")
    print(arch_table.round(1).to_string())

    print("\nOverall archetype distribution (for reference):")
    print(baseline_distribution(df, "archetype").round(1).to_string())

    print("\nMost-dominant archetype per cluster:")
    for cluster_id, row in arch_table.iterrows():
        label, pct = dominant_value(row)
        baseline = float(baseline_distribution(df, "archetype").get(label, 0))
        ratio = pct / baseline if baseline > 0 else float("inf")
        print(f"  Cluster {cluster_id}: {label:<12} {pct:5.1f}%  (baseline {baseline:5.1f}%, {ratio:.1f}x over-represented)")

    # ----- ACTION composition -----
    section("CLUSTER vs ACTION_TYPE — % of each cluster that picks each action")
    act_table = composition_table(df, "action_type")
    print(act_table.round(1).to_string())

    print("\nOverall action distribution (for reference):")
    print(baseline_distribution(df, "action_type").round(1).to_string())

    print("\nMost-dominant action per cluster:")
    for cluster_id, row in act_table.iterrows():
        label, pct = dominant_value(row)
        baseline = float(baseline_distribution(df, "action_type").get(label, 0))
        ratio = pct / baseline if baseline > 0 else float("inf")
        print(f"  Cluster {cluster_id}: {label:<22} {pct:5.1f}%  (baseline {baseline:5.1f}%, {ratio:.1f}x)")

    # ----- DECISION POINT composition -----
    section("CLUSTER vs DECISION_POINT — top 5 scenes per cluster")
    dp_table = composition_table(df, "decision_point")
    for cluster_id in sorted(df["cluster_id"].unique()):
        top5 = dp_table.loc[cluster_id].sort_values(ascending=False).head(5)
        print(f"\nCluster {cluster_id}:")
        for scene, pct in top5.items():
            print(f"  {scene:<50} {pct:5.1f}%")

    # ----- DIAGNOSIS -----
    section("DIAGNOSIS — what each cluster most distinctly represents")
    print(
        "\nA cluster's defining axis is the dimension on which it is most over-represented\n"
        "vs the overall baseline. Higher ratio = more distinctive."
    )
    print()

    for cluster_id in sorted(df["cluster_id"].unique()):
        # Best signal across the three dimensions.
        candidates = []
        for dim, table in [("archetype", arch_table), ("action_type", act_table), ("decision_point", dp_table)]:
            row = table.loc[cluster_id]
            label, pct = dominant_value(row)
            baseline = float(baseline_distribution(df, dim).get(label, 0))
            ratio = pct / baseline if baseline > 0 else float("inf")
            candidates.append((dim, label, pct, baseline, ratio))
        # Pick the dimension with the highest over-representation ratio.
        best = max(candidates, key=lambda x: x[4])
        dim, label, pct, baseline, ratio = best
        n = int((df["cluster_id"] == cluster_id).sum())
        print(f"Cluster {cluster_id} (n={n}):")
        print(f"  Defining axis : {dim}")
        print(f"  Dominant value: {label}")
        print(f"  Cluster share : {pct:.1f}%   (overall baseline: {baseline:.1f}%)")
        print(f"  Over-rep      : {ratio:.1f}x")
        print()

    print("Done.")


if __name__ == "__main__":
    main()