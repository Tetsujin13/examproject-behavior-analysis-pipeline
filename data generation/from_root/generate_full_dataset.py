from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.exam_project.agentic_simulation import run_agentic_simulation
from src.exam_project.multi_agent_simulation import run_multi_agent_session
from src.exam_project.rules import Dnd5eRuleCorpus


ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs"
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_CSV = OUTPUT_DIR / "raw_events.csv"
RAW_DB = OUTPUT_DIR / "raw_events.sqlite"
NARRATIVES_JSONL = OUTPUT_DIR / "narratives.jsonl"
MULTI_CSV = OUTPUT_DIR / "multi_agent_events.csv"
RULES_DIR = ROOT / "resources" / "rules_5e"

ORIGINAL_FIVE = ["a_mediator", "a_enforcer", "a_strategist", "a_catalyst", "a_advocate"]
ALL_EIGHT = [
    "a_mediator",
    "a_enforcer",
    "a_strategist",
    "a_catalyst",
    "a_advocate",
    "a_operator",
    "a_connector",
    "a_steward",
]


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as h:
        return json.load(h)


def _load_master_solo() -> pd.DataFrame:
    if RAW_CSV.exists():
        return pd.read_csv(RAW_CSV)
    return pd.DataFrame()


def _load_master_multi() -> pd.DataFrame:
    if MULTI_CSV.exists():
        return pd.read_csv(MULTI_CSV)
    return pd.DataFrame()


def _append_rows(master: Path, new_file: Path):
    if not new_file.exists():
        return
    new_df = pd.read_csv(new_file)
    if master.exists():
        old_df = pd.read_csv(master)
        merged = pd.concat([old_df, new_df], ignore_index=True)
        subset = [c for c in ["session_id", "agent_id", "turn_index"] if c in merged.columns]
        if subset:
            merged = merged.drop_duplicates(subset=subset, keep="last")
        merged.to_csv(master, index=False)
    else:
        new_df.to_csv(master, index=False)


def _solo_session_counts(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=int)
    grouped = df.groupby(["agent_id", "scenario_id"])["session_id"].nunique()
    return grouped


def _scenario_fixed_data() -> dict[str, Any]:
    base = _load_json(CONFIG_DIR / "scenario.json")
    base["scenario_id"] = "fixed_scenario"
    return base


def run_batch_a(rule_corpus: Dnd5eRuleCorpus):
    print("\n[BATCH A] Solo adversarial (fixed_scenario)")
    current = _load_master_solo()
    counts = _solo_session_counts(current)
    scenario_data = _scenario_fixed_data()
    for agent_id in ORIGINAL_FIVE:
        have = int(counts.get((agent_id, "fixed_scenario"), 0))
        need = max(0, 5 - have)
        print(f"  {agent_id}: have={have} need={need}")
        if need <= 0:
            continue
        for i in range(need):
            tmp_csv = OUTPUT_DIR / f"_tmp_batch_a_{agent_id}_{i}.csv"
            tmp_db = OUTPUT_DIR / f"_tmp_batch_a_{agent_id}_{i}.sqlite"
            tmp_jsonl = OUTPUT_DIR / f"_tmp_batch_a_{agent_id}_{i}.jsonl"
            run_agentic_simulation(
                config_dir=CONFIG_DIR,
                output_csv=tmp_csv,
                output_db=tmp_db,
                output_narratives_jsonl=tmp_jsonl,
                rule_corpus=rule_corpus,
                num_seeds=1,
                agent_ids=[agent_id],
                scenario_data=scenario_data,
            )
            _append_rows(RAW_CSV, tmp_csv)
            if tmp_csv.exists():
                tmp_csv.unlink()
            if tmp_db.exists():
                tmp_db.unlink()
            if tmp_jsonl.exists():
                tmp_jsonl.unlink()


def run_batch_b(rule_corpus: Dnd5eRuleCorpus):
    print("\n[BATCH B] Solo cooperative (scenario_project)")
    current = _load_master_solo()
    counts = _solo_session_counts(current)
    scenario_data = _load_json(CONFIG_DIR / "scenarios" / "scenario_project.json")
    for agent_id in ORIGINAL_FIVE:
        have = int(counts.get((agent_id, "scenario_project"), 0))
        need = max(0, 3 - have)
        print(f"  {agent_id}: have={have} need={need}")
        if need <= 0:
            continue
        for i in range(need):
            tmp_csv = OUTPUT_DIR / f"_tmp_batch_b_{agent_id}_{i}.csv"
            tmp_db = OUTPUT_DIR / f"_tmp_batch_b_{agent_id}_{i}.sqlite"
            tmp_jsonl = OUTPUT_DIR / f"_tmp_batch_b_{agent_id}_{i}.jsonl"
            run_agentic_simulation(
                config_dir=CONFIG_DIR,
                output_csv=tmp_csv,
                output_db=tmp_db,
                output_narratives_jsonl=tmp_jsonl,
                rule_corpus=rule_corpus,
                num_seeds=1,
                agent_ids=[agent_id],
                scenario_data=scenario_data,
            )
            _append_rows(RAW_CSV, tmp_csv)
            if tmp_csv.exists():
                tmp_csv.unlink()
            if tmp_db.exists():
                tmp_db.unlink()
            if tmp_jsonl.exists():
                tmp_jsonl.unlink()


def run_batch_c():
    print("\n[BATCH C] Group competitive (scenario_game)")
    current = _load_master_multi()
    existing = set()
    if not current.empty and {"scenario_id", "session_type", "seed"}.issubset(current.columns):
        subset = current[(current["scenario_id"] == "scenario_game") & (current["session_type"] == "group_competitive")]
        existing = set(int(s) for s in subset["seed"].dropna().astype(int).unique())
    for seed in [0, 1, 2]:
        if seed in existing:
            print(f"  seed={seed}: already exists, skipping")
            continue
        print(f"  seed={seed}: running")
        run_multi_agent_session(
            config_dir=CONFIG_DIR,
            agent_ids=ALL_EIGHT,
            scenario_id="scenario_game",
            session_type="group_competitive",
            designated_leader=None,
            seed=seed,
            output_dir=OUTPUT_DIR,
        )


def run_batch_d():
    print("\n[BATCH D] Group cooperative (scenario_project)")
    runs = [
        ("a_mediator", 0),
        ("a_enforcer", 1),
        ("a_strategist", 2),
    ]
    current = _load_master_multi()
    existing_keys = set()
    if not current.empty and {"scenario_id", "session_type", "seed", "designated_leader"}.issubset(current.columns):
        subset = current[(current["scenario_id"] == "scenario_project") & (current["session_type"] == "group_cooperative")]
        for _, row in subset[["seed", "designated_leader"]].dropna().drop_duplicates().iterrows():
            existing_keys.add((str(row["designated_leader"]), int(row["seed"])))
    for leader, seed in runs:
        if (leader, seed) in existing_keys:
            print(f"  leader={leader} seed={seed}: already exists, skipping")
            continue
        print(f"  leader={leader} seed={seed}: running")
        run_multi_agent_session(
            config_dir=CONFIG_DIR,
            agent_ids=ORIGINAL_FIVE,
            scenario_id="scenario_project",
            session_type="group_cooperative",
            designated_leader=leader,
            seed=seed,
            output_dir=OUTPUT_DIR,
        )


def print_status():
    solo = _load_master_solo()
    multi = _load_master_multi()
    print("\n=== DATASET STATUS ===")
    if solo.empty:
        print("Solo rows: 0")
    else:
        print(f"Solo rows: {len(solo)}")
        if {"agent_id", "scenario_id", "session_id"}.issubset(solo.columns):
            print(solo.groupby(["agent_id", "scenario_id"])["session_id"].nunique().to_string())
    if multi.empty:
        print("Multi rows: 0")
    else:
        print(f"Multi rows: {len(multi)}")
        if {"scenario_id", "session_type", "session_id"}.issubset(multi.columns):
            print(multi.groupby(["scenario_id", "session_type"])["session_id"].nunique().to_string())


def main():
    rule_corpus = Dnd5eRuleCorpus(RULES_DIR)
    print_status()
    run_batch_a(rule_corpus)
    run_batch_b(rule_corpus)
    run_batch_c()
    run_batch_d()
    print_status()


if __name__ == "__main__":
    main()
