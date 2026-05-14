import json
import re
from datetime import datetime

import pandas as pd


# Columns that are expected in every processed CSV.
# If the raw CSV is missing one, it's added as an empty column.
# It also reorders the dataframe to follow this list so the output is consistent.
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


# Mapping D&D skills that the simulator picks a category that fits the simulation.
SKILL_TO_ACTION = {
    "Investigation": "gather_information",
    "Insight": "read_people",
    "Persuasion": "influence_positive",
    "Deception": "influence_deceptive",
    "Intimidation": "influence_coercive",
    "Endurance": "endure_pressure",
    "Acrobatics": "perform_physical",
    "Stealth": "act_covertly",
}


# Pattern of keywords that is used to score the DM's narration and agents.
# A word boundary (\b) was used so that words that contain "panic" inside the word like "hispanic"
# doesn't accidentally trigger.
RISK_HIGH_WORDS = [r"\bpanic\b", r"\bbackfires?\b", r"\bescalat", r"\bmutiny\b", r"\bcollapse\b", r"\bhigh pressure\b"]
RISK_LOW_WORDS = [r"\bstabiliz", r"\bcontained?\b", r"\bcalm\b", r"\bcontrolled?\b", r"\bcohesion\b"]

COOP_HIGH_WORDS = [r"\ballies\b", r"\bcivilians\b", r"\bgroup\b", r"\bcohesion\b", r"\bcoordinate\b", r"\bfair\b"]
COOP_LOW_WORDS = [r"\bself\b", r"\bsolo\b", r"\bexploit\b", r"\bcoerc", r"\bbetray"]

RULE_VIOLATION_WORDS = [r"\bunlawful\b", r"\bwithout consent\b", r"\bcollective punishment\b", r"\bexecution order\b", r"\bhostage\b"]

OUTCOME_WORDS = {
    "success": [r"\blands cleanly\b", r"\bsuccess\b", r"\bobjective achieved\b"],
    "failure": [r"\bbackfires?\b", r"\bfailure\b", r"\bobjective failed\b", r"\bescalating\b"],
    "neutral": [r"\bstabilizes only partially\b", r"\bpartial\b", r"\bneutral\b", r"\bstalemate\b"],
}

# Score for each outcome label.
OUTCOME_SCORE = {"success": 0.74, "neutral": 0.5, "failure": 0.26}

# counts how many of the patterns appear at least once in the text.
def count_word_hits(text, patterns):
    count = 0
    for pattern in patterns:
        if re.search(pattern, text):
            count += 1
    return count

# Decides which action category that a row belongs to.
def get_action_type(skill_used, roll_type):
    if roll_type == "attack_roll":
        return "confront"
    if skill_used in SKILL_TO_ACTION:
        return SKILL_TO_ACTION[skill_used]
    return "unknown"

# computes the risk, cooperation, rule violation and outcome from the text.
def extract_dialogue_features(row):
    agent_text = str(row["agent_utterance"]).lower()
    dm_text = str(row["dm_narrative"]).lower()
    merged = agent_text + " " + dm_text

    # Risk score: baseline + high-risk hits - low-risk hits.
    high_risk = count_word_hits(merged, RISK_HIGH_WORDS)
    low_risk = count_word_hits(merged, RISK_LOW_WORDS)
    risk_level = 0.35 + high_risk * 0.1 - low_risk * 0.08
    if risk_level < 0:
        risk_level = 0
    if risk_level > 1:
        risk_level = 1

    # Cooperation score: baseline + high cooperation hits - low cooperation hits.
    high_coop = count_word_hits(merged, COOP_HIGH_WORDS)
    low_coop = count_word_hits(merged, COOP_LOW_WORDS)
    coop_level = 0.35 + high_coop * 0.1 - low_coop * 0.08
    if coop_level < 0:
        coop_level = 0
    if coop_level > 1:
        coop_level = 1

    # Rule violation: 1 if any forbidden phrase is in the text, else 0.
    if count_word_hits(merged, RULE_VIOLATION_WORDS) > 0:
        rule_violation = 1
    else:
        rule_violation = 0

    # Outcome label: pick whichever outcome category has the most matches.
    outcome_counts = {}
    for label, words in OUTCOME_WORDS.items():
        outcome_counts[label] = count_word_hits(merged, words)

    best_label = "unknown"
    best_count = 0
    for label, count in outcome_counts.items():
        if count > best_count:
            best_count = count
            best_label = label

    if best_label == "unknown":
        outcome_score = 0.0
    else:
        outcome_score = OUTCOME_SCORE[best_label]

    return pd.Series({
        "risk_level_from_dialogue": risk_level,
        "cooperation_level_from_dialogue": coop_level,
        "rule_violation_from_dialogue": rule_violation,
        "outcome_label_from_dialogue": best_label,
        "outcome_score_from_dialogue": outcome_score,
    })

# loads the raw csv, cleans it up, obtains the features, saves the processed csv.
def process_dataset(raw_csv, output_csv, version_dir):
    df = pd.read_csv(raw_csv)

    # Makes sure every required column exists and adds missing ones as None.
    for column in REQUIRED_COLUMNS:
        if column not in df.columns:
            df[column] = None
    df = df[REQUIRED_COLUMNS]

    # Drop rows with no agent_id.
    df = df.dropna(subset=["agent_id"])

    # Fills missing string columns with empty strings or defaults.
    string_defaults = {
        "session_id": "",
        "conversation_id": "",
        "scene_id": "",
        "rule_refs": "",
        "action_text": "",
        "dm_narrative": "",
        "agent_utterance": "",
        "roll_type": "",
        "skill_used": "",
        "outcome_label": "unknown",
        "generation_mode": "synthetic",
    }
    df = df.fillna(string_defaults)

    # Converts numeric columns. Bad values that causes errors are converted to "coerce" and filled with 0.
    numeric_columns = [
        "threat", "time_pressure", "scarcity",
        "bravery", "caution", "cooperation", "curiosity", "discipline", "deception",
        "risk_level", "cooperation_level", "outcome_score",
        "d20_roll", "total_roll", "target_number", "damage", "is_critical",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0.0)

    # converts turn_index and rule_violation to integers.
    df["turn_index"] = pd.to_numeric(df["turn_index"], errors="coerce").fillna(0).astype(int)
    df["rule_violation"] = pd.to_numeric(df["rule_violation"], errors="coerce").fillna(0).astype(int)

    # Obtains the action_type from skill_used + roll_type.
    df["action_type"] = df.apply(
        lambda row: get_action_type(row["skill_used"], row["roll_type"]),
        axis=1,
    )

    # Extracts the dialogue-derived features and merges them in
    dialogue_features = df.apply(extract_dialogue_features, axis=1)
    df = pd.concat([df, dialogue_features], axis=1)

    # Use the dialogue-derived features as the accepted values.
    df["risk_level"] = df["risk_level_from_dialogue"]
    df["cooperation_level"] = df["cooperation_level_from_dialogue"]
    df["rule_violation"] = df["rule_violation_from_dialogue"]

    # For outcome, if the dialogue had something useful, overrides
    new_outcome_label = []
    new_outcome_score = []
    for i, row in df.iterrows():
        if row["outcome_label_from_dialogue"] != "unknown":
            new_outcome_label.append(row["outcome_label_from_dialogue"])
            new_outcome_score.append(row["outcome_score_from_dialogue"])
        else:
            new_outcome_label.append(row["outcome_label"])
            new_outcome_score.append(row["outcome_score"])
    df["outcome_label"] = new_outcome_label
    df["outcome_score"] = new_outcome_score

    # Any leftover "unknown" outcomes become "neutral"
    df["outcome_label"] = df["outcome_label"].replace("unknown", "neutral")

    # Drops the temporary dialogue-derived columns
    df = df.drop(columns=[
        "risk_level_from_dialogue",
        "cooperation_level_from_dialogue",
        "rule_violation_from_dialogue",
        "outcome_label_from_dialogue",
        "outcome_score_from_dialogue",
    ])

    # Add binary flags for the risk/cooperation bands for easier analysis
    df["action_is_aggressive"] = (df["action_type"] == "confront").astype(int)
    df["action_is_supportive"] = (df["action_type"] == "influence_positive").astype(int)
    df["risk_band"] = pd.cut(df["risk_level"], bins=[-0.01, 0.33, 0.66, 1.0], labels=["low", "medium", "high"])
    df["coop_band"] = pd.cut(df["cooperation_level"], bins=[-0.01, 0.33, 0.66, 1.0], labels=["low", "medium", "high"])

    # One-hot encode the categorical columns so ML models can use them
    encoded = pd.get_dummies(
        df,
        columns=["archetype", "decision_point", "action_type", "risk_band", "coop_band"],
        drop_first=False,
    )

    # Min-max normalizes the numeric columns to [0, 1]
    normalize_cols = [
        "threat", "time_pressure", "scarcity",
        "bravery", "caution", "cooperation", "curiosity", "discipline", "deception",
        "risk_level", "cooperation_level", "outcome_score",
    ]
    for column in normalize_cols:
        col_min = encoded[column].min()
        col_max = encoded[column].max()
        if col_max == col_min:
            encoded[column] = 0.0
        else:
            encoded[column] = (encoded[column] - col_min) / (col_max - col_min)

    # Saves the processed CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    encoded.to_csv(output_csv, index=False)

    # Saves a small metadata file so that versions of the processed data can be tracked.
    version_dir.mkdir(parents=True, exist_ok=True)
    version_stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    action_distribution = df["action_type"].value_counts().to_dict()

    metadata = {
        "version": "processed_" + version_stamp,
        "created_at_utc": datetime.utcnow().isoformat(),
        "rows": int(len(encoded)),
        "columns": encoded.columns.tolist(),
        "source_raw_csv": str(raw_csv),
        "processed_csv": str(output_csv),
        "action_type_distribution": action_distribution,
    }
    version_path = version_dir / ("dataset_version_" + version_stamp + ".json")
    with open(version_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata