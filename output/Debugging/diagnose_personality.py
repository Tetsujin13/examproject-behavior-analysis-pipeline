"""
Personality propagation diagnostic.

Tests whether agent personality reaches decision-making by examining:
  1. Action choice distribution by archetype (categorical -> categorical)
  2. Continuous behavior means by archetype (categorical -> continuous)
  3. Trait variance within vs between archetypes (does the simulator
     actually assign different traits to different archetypes?)
  4. Overall trait spread (are traits varied at all, or did everyone
     get the same values?)

The original r = 0.03 finding only tested pairwise continuous-vs-continuous
correlations — this script covers what that test couldn't see.

Usage:
    python diagnose_personality.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROCESSED_CSV = Path(
    r"C:\Users\steff\PycharmProjects\ExamProject\data_pipeline\data\processed\processed_events.csv"
)

TRAIT_COLS = ["bravery", "caution", "cooperation", "curiosity", "discipline", "deception"]
BEHAVIOR_COLS = ["risk_level", "cooperation_level", "rule_violation"]


def reverse_one_hot(df: pd.DataFrame, prefix: str) -> pd.Series:
    """Reverse the one-hot encoding for columns matching `prefix_*`."""
    cols = [c for c in df.columns if c.startswith(prefix + "_")]
    if not cols:
        return pd.Series([None] * len(df), index=df.index)
    # idxmax returns the column name where the row's value is largest (1).
    return df[cols].idxmax(axis=1).str.replace(prefix + "_", "", regex=False)


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def main() -> None:
    print(f"Loading {PROCESSED_CSV}...")
    df = pd.read_csv(PROCESSED_CSV, low_memory=False)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns.")

    # Reverse one-hot columns we need.
    df["archetype"] = reverse_one_hot(df, "archetype")
    df["action_type"] = reverse_one_hot(df, "action_type")

    # ----- CHECK 4 (run first because it's foundational): trait spread -----
    section("CHECK 4 — Are traits varied at all? (overall spread)")
    spread = df[TRAIT_COLS].agg(["min", "max", "mean", "std"]).T
    print(spread.to_string())
    if (spread["std"] < 0.05).all():
        print("\n!! All trait std-devs are < 0.05. Traits are essentially constant.")
        print("   This alone explains a flat correlation — there's no variance to correlate against.")
    elif (spread["std"] < 0.15).all():
        print("\n!! Trait std-devs are low (<0.15). Limited variance to drive behavior differences.")
    else:
        print("\n   Trait variance looks reasonable. Continuing diagnostics.")

    # ----- CHECK 3: trait values per archetype -----
    section("CHECK 3 — Trait means by archetype (do archetypes have distinct profiles?)")
    by_arch_traits = df.groupby("archetype")[TRAIT_COLS].mean().round(3)
    print(by_arch_traits.to_string())
    # Per-trait spread across archetypes — flat columns mean every archetype has the same trait values.
    cross_arch_std = by_arch_traits.std()
    print("\nStd-dev across archetypes (per trait):")
    print(cross_arch_std.round(4).to_string())
    if (cross_arch_std < 0.05).all():
        print("\n!! Archetypes have nearly identical trait profiles.")
        print("   The labels differ but the underlying numeric traits don't — generator may not")
        print("   be assigning archetype-specific trait distributions.")

    # ----- CHECK 2: continuous behavior per archetype -----
    section("CHECK 2 — Continuous behavior means by archetype")
    by_arch_behavior = df.groupby("archetype")[BEHAVIOR_COLS].mean().round(3)
    print(by_arch_behavior.to_string())
    behavior_std = by_arch_behavior.std()
    print("\nStd-dev across archetypes (per behavior):")
    print(behavior_std.round(4).to_string())
    if (behavior_std < 0.02).all():
        print("\n!! Archetypes show essentially the same continuous behavior.")
    else:
        print("\n   Some behavioral differentiation across archetypes.")

    # ----- CHECK 1: action choice per archetype -----
    section("CHECK 1 — Action type distribution by archetype (% of rows)")
    crosstab = pd.crosstab(df["archetype"], df["action_type"], normalize="index") * 100
    print(crosstab.round(1).to_string())

    # Quantify how different archetypes' action distributions are.
    # If every archetype has the same column percentages, the std across rows is 0.
    print("\nVariation in action-type usage across archetypes (std of column percentages):")
    print(crosstab.std().round(2).to_string())
    if crosstab.std().max() < 2:
        print("\n!! Archetypes pick actions in nearly identical proportions.")
        print("   Personality is not reaching action selection.")
    elif crosstab.std().max() < 5:
        print("\n   Mild differentiation in action choice across archetypes.")
    else:
        print("\n   Clear differentiation — archetypes prefer different action types.")

    # ----- Bonus: a "least-flat" pair to highlight -----
    section("HIGHLIGHT — Most differentiated archetype/action pair")
    diff_from_mean = (crosstab - crosstab.mean(axis=0)).abs()
    if diff_from_mean.values.size:
        flat_idx = np.unravel_index(diff_from_mean.values.argmax(), diff_from_mean.shape)
        arch = crosstab.index[flat_idx[0]]
        act = crosstab.columns[flat_idx[1]]
        actual = crosstab.iloc[flat_idx]
        avg = crosstab[act].mean()
        print(f"  {arch:<14} picks {act:<22} {actual:.1f}% of the time (avg across archetypes: {avg:.1f}%)")

    print("\nDone.")


if __name__ == "__main__":
    main()