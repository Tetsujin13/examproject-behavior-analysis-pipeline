"""
simulation.py
-------------
Deterministic synthetic data generator used when `EXAM_DATA_MODE=synthetic`.

This module intentionally keeps a simple, auditable ruleset:
- score actions from trait/context signals,
- sample coarse outcomes,
- emit raw events in CSV + SQLite with stable schema fields.
"""
from __future__ import annotations

import csv
import json
import random
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .rules import Dnd5eRuleCorpus, format_rule_refs


@dataclass(frozen=True)
class Context:
    threat: float
    time_pressure: float
    scarcity: float


ACTION_TYPES = [
    "attack",
    "defend",
    "investigate",
    "support",
    "deceive",
    "retreat",
]


def _bounded(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _score_actions(traits: dict[str, float], context: Context, rng: random.Random) -> dict[str, float]:
    """Compute action preference scores from trait/context signals plus bounded noise."""
    bravery = traits["bravery"]
    caution = traits["caution"]
    cooperation = traits["cooperation"]
    curiosity = traits["curiosity"]
    discipline = traits["discipline"]
    deception = traits["deception"]

    noise = lambda: rng.uniform(-0.12, 0.12)
    return {
        "attack": bravery * 0.7 + context.threat * 0.4 - caution * 0.2 + noise(),
        "defend": caution * 0.5 + discipline * 0.6 + context.threat * 0.3 + noise(),
        "investigate": curiosity * 0.8 + discipline * 0.2 - context.time_pressure * 0.2 + noise(),
        "support": cooperation * 0.9 + discipline * 0.3 + context.time_pressure * 0.1 + noise(),
        "deceive": deception * 1.0 + curiosity * 0.2 - cooperation * 0.15 + noise(),
        "retreat": caution * 0.7 + context.threat * 0.3 - bravery * 0.2 + noise(),
    }


def _decide_outcome(
    action: str,
    traits: dict[str, float],
    context: Context,
    rng: random.Random,
) -> tuple[str, float]:
    """Sample outcome label from action-specific success probability."""
    bravery = traits["bravery"]
    caution = traits["caution"]
    cooperation = traits["cooperation"]
    discipline = traits["discipline"]

    success_probability = {
        "attack": 0.45 + bravery * 0.25 + discipline * 0.10 - context.threat * 0.18,
        "defend": 0.52 + caution * 0.20 + discipline * 0.18 - context.scarcity * 0.15,
        "investigate": 0.47 + discipline * 0.20 + bravery * 0.08 - context.time_pressure * 0.20,
        "support": 0.50 + cooperation * 0.30 - context.scarcity * 0.18,
        "deceive": 0.40 + traits["deception"] * 0.35 - discipline * 0.12,
        "retreat": 0.49 + caution * 0.25 - cooperation * 0.08,
    }[action]
    success_probability = _bounded(success_probability)
    draw = rng.random()
    if draw <= success_probability:
        return "success", round(success_probability, 4)
    if draw <= success_probability + 0.18:
        return "neutral", round(success_probability, 4)
    return "failure", round(success_probability, 4)


def _risk_level(action: str, context: Context) -> float:
    base = {
        "attack": 0.82,
        "defend": 0.52,
        "investigate": 0.61,
        "support": 0.43,
        "deceive": 0.68,
        "retreat": 0.35,
    }[action]
    return round(_bounded(base + (context.threat - 0.5) * 0.25), 4)


def _cooperation_level(action: str, traits: dict[str, float]) -> float:
    base = {
        "attack": 0.35,
        "defend": 0.52,
        "investigate": 0.44,
        "support": 0.88,
        "deceive": 0.22,
        "retreat": 0.40,
    }[action]
    return round(_bounded(base * 0.7 + traits["cooperation"] * 0.3), 4)


def _rule_violation(action: str, risk_level: float, traits: dict[str, float], rng: random.Random) -> int:
    chance = 0.02
    if action == "attack" and risk_level > 0.85 and traits["discipline"] < 0.35:
        chance += 0.12
    if action == "deceive" and traits["deception"] > 0.8 and traits["cooperation"] < 0.4:
        chance += 0.08
    return int(rng.random() <= chance)


def _action_text(action: str, decision_point: str, rule_refs: str) -> str:
    return (
        f"At {decision_point}, the agent chooses to {action} while accounting for initiative, action economy, "
        f"and tactical positioning. Rule context: {rule_refs}."
    )


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def run_simulation(
    config_dir: Path,
    output_csv: Path,
    output_db: Path,
    rule_corpus: Dnd5eRuleCorpus,
    num_seeds: int = 80,
    agent_ids: list[str] | None = None,
    scenario_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run synthetic event generation and persist raw artifacts."""
    agents = _load_json(config_dir / "agents.json")
    if agent_ids:
        selected = set(agent_ids)
        agents = [agent for agent in agents if agent.get("agent_id") in selected]
        if not agents:
            raise ValueError(f"No matching agents found for filter: {sorted(selected)}")
    scenario = scenario_data or _load_json(config_dir / "scenario.json")
    contexts = scenario["contexts"]
    decision_points = scenario["decision_points"]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_db.parent.mkdir(parents=True, exist_ok=True)

    # Create/prepare backing SQLite table used by downstream tooling.
    conn = sqlite3.connect(output_db, timeout=30)
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS raw_events (
            run_id TEXT,
            generation_mode TEXT,
            turn_id INTEGER,
            seed INTEGER,
            session_id TEXT,
            conversation_id TEXT,
            scene_id TEXT,
            turn_index INTEGER,
            agent_id TEXT,
            archetype TEXT,
            decision_point TEXT,
            threat REAL,
            time_pressure REAL,
            scarcity REAL,
            bravery REAL,
            caution REAL,
            cooperation REAL,
            curiosity REAL,
            discipline REAL,
            deception REAL,
            action_type TEXT,
            action_text TEXT,
            dm_narrative TEXT,
            agent_utterance TEXT,
            roll_type TEXT,
            d20_roll INTEGER,
            total_roll INTEGER,
            target_number INTEGER,
            damage INTEGER,
            is_critical INTEGER,
            risk_level REAL,
            cooperation_level REAL,
            rule_violation INTEGER,
            outcome_label TEXT,
            outcome_score REAL,
            rule_refs TEXT,
            timestamp_utc TEXT
        )
        """
    )
    conn.commit()

    columns = [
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

    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    total_rows = 0

    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()

        # Iterate reproducible seeds and emit one row per (agent, decision_point).
        for seed in range(num_seeds):
            rng = random.Random(seed)
            for agent in agents:
                traits = agent["traits"]
                for decision_point in decision_points:
                    context = Context(**contexts[decision_point])
                    scores = _score_actions(traits, context, rng)
                    action = max(ACTION_TYPES, key=lambda action_key: scores[action_key])
                    snippets = rule_corpus.find(f"{action} {decision_point} initiative action saving throw")
                    refs = format_rule_refs(snippets)
                    risk_level = _risk_level(action, context)
                    cooperation_level = _cooperation_level(action, traits)
                    violation = _rule_violation(action, risk_level, traits, rng)
                    outcome_label, outcome_score = _decide_outcome(action, traits, context, rng)

                    row = {
                        "run_id": run_id,
                        "generation_mode": "synthetic",
                        "turn_id": total_rows + 1,
                        "seed": seed,
                        "session_id": f"s_{run_id}_{agent['agent_id']}_{seed:03d}",
                        "conversation_id": f"{run_id}_{agent['agent_id']}_{seed}",
                        "scene_id": "",
                        "turn_index": decision_points.index(decision_point) + 1,
                        "agent_id": agent["agent_id"],
                        "archetype": agent["archetype"],
                        "decision_point": decision_point,
                        "threat": context.threat,
                        "time_pressure": context.time_pressure,
                        "scarcity": context.scarcity,
                        "bravery": traits["bravery"],
                        "caution": traits["caution"],
                        "cooperation": traits["cooperation"],
                        "curiosity": traits["curiosity"],
                        "discipline": traits["discipline"],
                        "deception": traits["deception"],
                        "action_type": action,
                        "action_text": _action_text(action, decision_point, refs),
                        "dm_narrative": "",
                        "agent_utterance": "",
                        "roll_type": "",
                        "d20_roll": 0,
                        "total_roll": 0,
                        "target_number": 0,
                        "damage": 0,
                        "is_critical": 0,
                        "risk_level": risk_level,
                        "cooperation_level": cooperation_level,
                        "rule_violation": violation,
                        "outcome_label": outcome_label,
                        "outcome_score": outcome_score,
                        "rule_refs": refs,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }

                    writer.writerow(row)
                    cur.execute(
                        """
                        INSERT INTO raw_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        tuple(row[column] for column in columns),
                    )
                    total_rows += 1

    conn.commit()
    conn.close()

    return {
        "run_id": run_id,
        "rows": total_rows,
        "num_agents": len(agents),
        "num_decision_points": len(decision_points),
        "num_seeds": num_seeds,
    }
