from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
    "run_id",
    "generation_mode",
    "turn_id",
    "seed",
    "session_id",
    "conversation_id",
    "scene_id",
    "turn_index",
    "agent_id",
    "archetype",
    "decision_point",
    "threat",
    "time_pressure",
    "scarcity",
    "bravery",
    "caution",
    "cooperation",
    "curiosity",
    "discipline",
    "deception",
    "action_type",
    "action_text",
    "dm_narrative",
    "agent_utterance",
    "roll_type",
    "skill_used",
    "d20_roll",
    "total_roll",
    "target_number",
    "damage",
    "is_critical",
    "risk_level",
    "cooperation_level",
    "rule_violation",
    "outcome_label",
    "outcome_score",
    "rule_refs",
    "timestamp_utc",
]

SKILL_TO_ACTION = {
    "Investigation": "gather_information",
    "Insight":       "read_people",
    "Persuasion":    "influence_positive",
    "Deception":     "influence_deceptive",
    "Intimidation":  "influence_coercive",
    "Endurance":     "endure_pressure",
    "Acrobatics":    "perform_physical",
    "Stealth":       "act_covertly",
}

ATTACK_ROLL_CATEGORY = "confront"

UNKNOWN_ACTION = "unknown"

RISK_HIGH_PATTERNS = [
    r"\bpanic\b",
    r"\bbackfires?\b",
    r"\bescalat",
    r"\bmutiny\b",
    r"\bcollapse\b",
    r"\bhigh pressure\b",
]
RISK_LOW_PATTERNS = [
    r"\bstabiliz",
    r"\bcontained?\b",
    r"\bcalm\b",
    r"\bcontrolled?\b",
    r"\bcohesion\b",
]
COOP_HIGH_PATTERNS = [
    r"\ballies\b",
    r"\bcivilians\b",
    r"\bgroup\b",
    r"\bcohesion\b",
    r"\bcoordinate\b",
    r"\bfair\b",
]
COOP_LOW_PATTERNS = [
    r"\bself\b",
    r"\bsolo\b",
    r"\bexploit\b",
    r"\bcoerc",
    r"\bbetray",
]
RULE_VIOLATION_PATTERNS = [
    r"\bunlawful\b",
    r"\bwithout consent\b",
    r"\bcollective punishment\b",
    r"\bexecution order\b",
    r"\bhostage\b",
]
OUTCOME_PATTERNS = {
    "success": [r"\blands cleanly\b", r"\bsuccess\b", r"\bobjective achieved\b"],
    "failure": [r"\bbackfires?\b", r"\bfailure\b", r"\bobjective failed\b", r"\bescalating\b"],
    "neutral": [r"\bstabilizes only partially\b", r"\bpartial\b", r"\bneutral\b", r"\bstalemate\b"],
}
OUTCOME_SCORE = {"success": 0.74, "neutral": 0.5, "failure": 0.26}


def _count_pattern_hits(text: str, patterns: list[str]) -> int:
    return sum(1 for pattern in patterns if re.search(pattern, text))


def _resolve_action_type(skill_used: str, roll_type: str) -> str:
    if isinstance(roll_type, str) and roll_type.strip().lower() == "attack_roll":
        return ATTACK_ROLL_CATEGORY
    if isinstance(skill_used, str) and skill_used in SKILL_TO_ACTION:
        return SKILL_TO_ACTION[skill_used]
    return UNKNOWN_ACTION


def _extract_dialogue_features(row: pd.Series) -> pd.Series:
    agent_text = str(row.get("agent_utterance", "") or "").lower()
    dm_text = str(row.get("dm_narrative", "") or "").lower()
    merged = f"{agent_text} {dm_text}"

    risk_level = 0.35 + _count_pattern_hits(merged, RISK_HIGH_PATTERNS) * 0.1 - _count_pattern_hits(merged, RISK_LOW_PATTERNS) * 0.08
    coop_level = 0.35 + _count_pattern_hits(merged, COOP_HIGH_PATTERNS) * 0.1 - _count_pattern_hits(merged, COOP_LOW_PATTERNS) * 0.08
    rule_violation = int(_count_pattern_hits(merged, RULE_VIOLATION_PATTERNS) > 0)

    outcome_scores = {
        label: _count_pattern_hits(merged, patterns)
        for label, patterns in OUTCOME_PATTERNS.items()
    }
    outcome_from_dialogue = max(outcome_scores, key=outcome_scores.get)
    if outcome_scores[outcome_from_dialogue] == 0:
        outcome_from_dialogue = "unknown"

    return pd.Series(
        {
            "risk_level_from_dialogue": min(1.0, max(0.0, risk_level)),
            "cooperation_level_from_dialogue": min(1.0, max(0.0, coop_level)),
            "rule_violation_from_dialogue": rule_violation,
            "outcome_label_from_dialogue": outcome_from_dialogue,
            "outcome_score_from_dialogue": OUTCOME_SCORE.get(outcome_from_dialogue, 0.0),
        }
    )


def process_dataset(raw_csv: Path, output_csv: Path, version_dir: Path) -> dict[str, object]:
    df = pd.read_csv(raw_csv)

    # ----- Schema enforcement -----
    for column in REQUIRED_COLUMNS:
        if column not in df.columns:
            df[column] = None
    df = df[REQUIRED_COLUMNS]

    # ----- Null normalization -----
    df = df.dropna(subset=["agent_id"])
    df["generation_mode"] = df["generation_mode"].fillna("synthetic")
    df["session_id"] = df["session_id"].fillna("")
    df["conversation_id"] = df["conversation_id"].fillna("")
    df["scene_id"] = df["scene_id"].fillna("")
    df["turn_index"] = pd.to_numeric(df["turn_index"], errors="coerce").fillna(0).astype(int)
    df["rule_refs"] = df["rule_refs"].fillna("")
    df["action_text"] = df["action_text"].fillna("")
    df["dm_narrative"] = df["dm_narrative"].fillna("")
    df["agent_utterance"] = df["agent_utterance"].fillna("")
    df["roll_type"] = df["roll_type"].fillna("")
    df["skill_used"] = df["skill_used"].fillna("")
    for column in [
        "threat",
        "time_pressure",
        "scarcity",
        "bravery",
        "caution",
        "cooperation",
        "curiosity",
        "discipline",
        "deception",
        "risk_level",
        "cooperation_level",
        "outcome_score",
        "d20_roll",
        "total_roll",
        "target_number",
        "damage",
        "is_critical",
    ]:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0.0)
    df["rule_violation"] = pd.to_numeric(df["rule_violation"], errors="coerce").fillna(0).astype(int)
    df["outcome_label"] = df["outcome_label"].fillna("unknown")

    df["action_type"] = df.apply(
        lambda row: _resolve_action_type(row["skill_used"], row["roll_type"]),
        axis=1,
    )

    dialogue_features = df.apply(_extract_dialogue_features, axis=1)
    df = pd.concat([df, dialogue_features], axis=1)
    df["risk_level"] = df["risk_level_from_dialogue"]
    df["cooperation_level"] = df["cooperation_level_from_dialogue"]
    df["rule_violation"] = df["rule_violation_from_dialogue"]
    df["outcome_label"] = df.apply(
        lambda row: row["outcome_label_from_dialogue"]
        if row["outcome_label_from_dialogue"] != "unknown"
        else row["outcome_label"],
        axis=1,
    )
    df["outcome_score"] = df.apply(
        lambda row: row["outcome_score_from_dialogue"]
        if row["outcome_label_from_dialogue"] != "unknown"
        else row["outcome_score"],
        axis=1,
    )
    df["outcome_label"] = df["outcome_label"].replace("unknown", "neutral")
    df = df.drop(
        columns=[
            "risk_level_from_dialogue",
            "cooperation_level_from_dialogue",
            "rule_violation_from_dialogue",
            "outcome_label_from_dialogue",
            "outcome_score_from_dialogue",
        ],
        errors="ignore",
    )

    df["action_is_aggressive"] = (df["action_type"] == "confront").astype(int)
    df["action_is_supportive"] = (df["action_type"] == "influence_positive").astype(int)
    df["risk_band"] = pd.cut(
        df["risk_level"],
        bins=[-0.01, 0.33, 0.66, 1.0],
        labels=["low", "medium", "high"],
    )
    df["coop_band"] = pd.cut(
        df["cooperation_level"],
        bins=[-0.01, 0.33, 0.66, 1.0],
        labels=["low", "medium", "high"],
    )

    encoded = pd.get_dummies(
        df,
        columns=["archetype", "decision_point", "action_type", "risk_band", "coop_band"],
        drop_first=False,
    )

    normalize_cols = [
        "threat",
        "time_pressure",
        "scarcity",
        "bravery",
        "caution",
        "cooperation",
        "curiosity",
        "discipline",
        "deception",
        "risk_level",
        "cooperation_level",
        "outcome_score",
    ]
    for column in normalize_cols:
        col_min = encoded[column].min()
        col_max = encoded[column].max()
        if col_max == col_min:
            encoded[column] = 0.0
        else:
            encoded[column] = (encoded[column] - col_min) / (col_max - col_min)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    encoded.to_csv(output_csv, index=False)

    version_dir.mkdir(parents=True, exist_ok=True)
    version_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    action_distribution = df["action_type"].value_counts().to_dict()

    metadata = {
        "version": f"processed_{version_stamp}",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": int(len(encoded)),
        "columns": encoded.columns.tolist(),
        "source_raw_csv": str(raw_csv),
        "processed_csv": str(output_csv),
        "action_type_distribution": action_distribution,
    }
    version_path = version_dir / f"dataset_version_{version_stamp}.json"
    with version_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return metadata