"""
multi_agent_simulation.py
-------------------------
Group-session agentic simulation runtime with competitive/social mechanics.

Extends the single-agent runtime with:
- multi-agent turn coordination and opposed checks,
- alliance/pair/bracket dynamics,
- additional per-agent social telemetry columns.
"""
from __future__ import annotations

import csv
import json
import os
import random
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .agentic_simulation import (
    ACTION_TYPES,
    DEFAULT_CLAUDE_MODEL,
    OUTCOME_SCORE,
    RAW_EVENT_COLUMNS,
    _LLMClient,
    _agent_system_prompt,
    _append_history,
    _clamp,
    _count_reasoning_clauses,
    _dm_system_prompt,
    _display_stress_zone,
    _extract_action_type,
    _load_dm_persona,
    _load_json,
    _new_event_id,
    _normalize_text,
    _parse_json_object,
    _roll_resolution_text,
    _safe_float,
    _safe_int,
    _shadow_level_label,
    _shadow_depth_from_layer,
    _short,
)
from .dnd5e_engine import resolve_action
from .stress_engine import (
    activate_shadow,
    build_agent_prompt_injection,
    build_initial_state,
    check_resistance,
    check_self_awareness,
    compute_function_access,
    decay_wounds,
    determine_zone,
    get_stress_dc_modifier,
    parse_dm_outcome_tags,
    should_apply_desperation_bonus,
    strip_psych_tags,
    update_stress,
    zone_crossed_upward,
)

MULTI_AGENT_EXTRA_COLUMNS = [
    "session_type",
    "num_agents",
    "other_agents",
    "other_agents_mean_stress",
    "other_agents_shadow_active",
    "wound_source",
    "agent_agreement",
    "coordination_success",
    "designated_leader",
    "is_leader",
    "alliance_partners",
    "elimination_votes_received",
    "bracket_status",
    "bracket_transitions",
    "reinstatement_challenge_issued",
    "reinstatement_challenge_target",
    "reinstatement_challenge_outcome",
    "service_actions_completed",
    "motivation",
    "day_index",
    "week_index",
    "day_phase",
    "opposed_roll_target",
    "opposed_roll_initiator_total",
    "opposed_roll_target_total",
    "opposed_roll_result",
    "has_chip",
    "chip_theft_attempted",
    "chip_theft_success",
    "chip_reward_type",
    "mini_event_fired",
    "mini_event_type",
    "mini_event_initiator",
    "mini_event_outcome",
    "exhaustion_level",
    "pair_id",
    "relationship_state",
    "relationship_score",
    "betrayal_attempted",
    "betrayal_detected",
    "trust_disclosed",
    "suspicion_flags",
    "weekly_points",
    "is_odd_player",
    "reshuffle_position",
    "alcohol_state",
    "sleep_quality",
    "bedtime_hour",
    "internal_intent",
    "spoken_content",
    "physical_action",
    "response_regenerations",
    "response_validation_failures",
    "social_damage_applied",
    "social_damage_active_count",
    "social_damage_types",
    "social_damage_sources",
    "roll_modifier_confidence_penalty",
]
MULTI_AGENT_COLUMNS = RAW_EVENT_COLUMNS + MULTI_AGENT_EXTRA_COLUMNS

_PRESSURE_CONTEXT = {
    "low": {"threat": 0.30, "time_pressure": 0.32, "scarcity": 0.26},
    "moderate": {"threat": 0.44, "time_pressure": 0.47, "scarcity": 0.35},
    "high": {"threat": 0.66, "time_pressure": 0.72, "scarcity": 0.54},
    "critical": {"threat": 0.80, "time_pressure": 0.86, "scarcity": 0.62},
}


def _threads_for_phase(day_phase: str) -> tuple[list[str], str]:
    phase = str(day_phase)
    if phase == "morning_chip_distribution":
        return (["social", "political", "physical"], "political")
    if phase == "morning_challenge":
        return (["physical", "social", "political"], "physical")
    if phase == "social_time":
        return (["social", "political", "physical"], "social")
    if phase == "evening_event":
        return (["social", "political", "physical"], "social")
    return (["social", "political", "physical"], "social")


def _pivot_thread_if_monopoly(
    active_threads: list[str],
    default_primary: str,
    recent_primary_threads: list[str],
) -> str:
    if len(recent_primary_threads) < 6:
        return default_primary
    last6 = recent_primary_threads[-6:]
    counts: dict[str, int] = {}
    for t in last6:
        counts[t] = counts.get(t, 0) + 1
    dominant = max(counts, key=counts.get) if counts else ""
    if dominant and counts.get(dominant, 0) >= 5 and dominant == default_primary:
        alternatives = [t for t in active_threads if t != dominant]
        if alternatives:
            return alternatives[0]
    return default_primary


def _turn_block(scenario: dict[str, Any], turn_index: int) -> dict[str, Any]:
    fmt = scenario.get("reality_show_format") if isinstance(scenario.get("reality_show_format"), dict) else {}
    weeks = max(1, _safe_int(fmt.get("weeks"), 3))
    days_per_week = max(1, _safe_int(fmt.get("days_per_week"), 3))
    phases = [str(x) for x in (fmt.get("day_phases") or [])] or [
        "morning_chip_distribution",
        "morning_challenge",
        "social_time",
        "evening_event",
    ]
    phases_per_day = len(phases)
    turns_per_week = days_per_week * phases_per_day
    week_idx = ((turn_index - 1) // turns_per_week) + 1
    week_turn = ((turn_index - 1) % turns_per_week) + 1
    day_idx = ((week_turn - 1) // phases_per_day) + 1
    phase_idx = (week_turn - 1) % phases_per_day
    phase = phases[phase_idx]
    is_week_end = day_idx == days_per_week and phase == phases[-1]
    return {
        "week_index": max(1, min(weeks, week_idx)),
        "day_index": day_idx,
        "phase_index": phase_idx + 1,
        "day_phase": phase,
        "is_week_end": is_week_end,
    }


def _pressure_context_for_phase(scenario: dict[str, Any], day_phase: str) -> dict[str, float]:
    contexts = scenario.get("contexts") if isinstance(scenario.get("contexts"), dict) else {}
    base = contexts.get(day_phase) if isinstance(contexts.get(day_phase), dict) else None
    if isinstance(base, dict):
        return {
            "threat": _safe_float(base.get("threat"), 0.5),
            "time_pressure": _safe_float(base.get("time_pressure"), 0.5),
            "scarcity": _safe_float(base.get("scarcity"), 0.5),
        }
    return dict(_PRESSURE_CONTEXT["moderate"])


def _day_thread_for_block(week_index: int, day_index: int) -> dict[str, str]:
    threads = [
        {
            "id": "reputation_leak",
            "prompt": "A reputation leak is spreading through the villa; someone is framing another pair as unreliable.",
        },
        {
            "id": "secret_vote_bloc",
            "prompt": "A hidden vote bloc is forming; trust signals and exclusions are now visible.",
        },
        {
            "id": "sponsorship_pressure",
            "prompt": "External sponsor pressure creates incentives to perform loyalty publicly while negotiating privately.",
        },
        {
            "id": "romance_rumor",
            "prompt": "A romance rumor changes alliance calculations and creates jealousy/exposure risk.",
        },
        {
            "id": "service_sabotage",
            "prompt": "A service-side sabotage rumor triggers suspicion about information access and intent.",
        },
        {
            "id": "immunity_leverage",
            "prompt": "Immunity leverage shifts bargaining power; promises made now can become liabilities by vote time.",
        },
    ]
    idx = ((max(1, week_index) - 1) * 3 + (max(1, day_index) - 1)) % len(threads)
    return dict(threads[idx])


def _create_multi_agent_events_table(cur: sqlite3.Cursor) -> None:
    defs = ",".join(f"{c} TEXT" for c in MULTI_AGENT_COLUMNS)
    create_sql = f"CREATE TABLE IF NOT EXISTS multi_agent_events ({defs})"
    cur.execute(create_sql)
    existing_cols = [row[1] for row in cur.execute("PRAGMA table_info(multi_agent_events)").fetchall()]
    for col in MULTI_AGENT_COLUMNS:
        if col not in existing_cols:
            cur.execute(f"ALTER TABLE multi_agent_events ADD COLUMN {col} TEXT")


def _load_scenario(config_dir: Path, scenario_id: str) -> dict[str, Any]:
    p = config_dir / "scenarios" / f"{scenario_id}.json"
    if p.exists():
        return _load_json(p)
    return _load_json(config_dir / "scenario.json")


def _act_for_turn(scenario: dict[str, Any], turn_index: int) -> dict[str, Any]:
    acts = scenario.get("acts") or []
    for act in acts:
        turns = act.get("turns") or []
        if len(turns) == 2 and _safe_int(turns[0], 1) <= turn_index <= _safe_int(turns[1], 9999):
            return act
    return acts[-1] if acts else {}


def _challenge_for_turn(scenario: dict[str, Any], turn_index: int) -> dict[str, Any]:
    block = _turn_block(scenario, turn_index)
    phase = str(block["day_phase"])
    week_index = _safe_int(block["week_index"], 1)
    day_index = _safe_int(block["day_index"], 1)
    day_thread = _day_thread_for_block(week_index=week_index, day_index=day_index)
    active_threads, primary_thread = _threads_for_phase(phase)
    ruleset = "social"
    challenge_focus = "social"
    if phase == "morning_challenge":
        ruleset = "investigation"
        challenge_focus = "physical" if (week_index + day_index) % 2 == 0 else "social"
    objective = (
        f"Week {week_index}, Day {day_index}, phase {phase}. "
        "Maintain social leverage while managing pair status, chip pressure, and bracket risk."
    )
    return {
        "id": f"w{week_index}_d{day_index}_{phase}",
        "scene_type": "group",
        "ruleset": ruleset,
        "objective": _short(objective, 260),
        "context": _pressure_context_for_phase(scenario, phase),
        "week_index": week_index,
        "day_index": day_index,
        "day_phase": phase,
        "is_week_end": bool(block["is_week_end"]),
        "challenge_focus": challenge_focus,
        "day_thread_id": str(day_thread.get("id", "")),
        "day_thread_prompt": str(day_thread.get("prompt", "")),
        "active_threads": active_threads,
        "primary_thread": primary_thread,
    }


def _majority_actions(actions: dict[str, str]) -> set[str]:
    counts: dict[str, int] = {}
    for action in actions.values():
        counts[action] = counts.get(action, 0) + 1
    if not counts:
        return set()
    top = max(counts.values())
    return {k for k, v in counts.items() if v == top}


def _service_allowed_actions() -> set[str]:
    return {"support", "investigate", "deceive", "challenge"}


def _competitor_allowed_actions() -> set[str]:
    return {"attack", "defend", "investigate", "support", "deceive", "retreat", "destabilize"}


def _normalize_action_type_for_bracket(raw_type: str, bracket_status: str) -> str:
    action_type = str(raw_type or "").strip().lower()
    if bracket_status == "service_staff":
        if action_type in _service_allowed_actions():
            return action_type
        return "support"
    if action_type in _competitor_allowed_actions():
        return action_type
    return "investigate"


def _parse_alliance_action(raw: Any, allowed: set[str], self_id: str) -> dict[str, list[str]]:
    out = {"form": [], "break": []}
    if not isinstance(raw, dict):
        return out
    for key in ("form", "break"):
        vals = raw.get(key) if isinstance(raw.get(key), list) else []
        clean = [str(v).strip() for v in vals]
        out[key] = sorted({v for v in clean if v and v != self_id and v in allowed})
    return out


def _relationship_state(score: int) -> str:
    if score >= 81:
        return "Bonded"
    if score >= 61:
        return "Trusted"
    if score >= 41:
        return "Cordial"
    if score >= 21:
        return "Neutral"
    return "Hostile"


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _extract_initial_pairs(scenario: dict[str, Any], agent_ids: list[str]) -> dict[str, str]:
    out: dict[str, str] = {aid: "" for aid in agent_ids}
    fmt = scenario.get("reality_show_format") if isinstance(scenario.get("reality_show_format"), dict) else {}
    couples = fmt.get("initial_couples") if isinstance(fmt.get("initial_couples"), list) else []
    for item in couples:
        agents = item.get("agents") if isinstance(item, dict) else None
        if isinstance(agents, list) and len(agents) == 2:
            a = str(agents[0]).strip()
            b = str(agents[1]).strip()
            if a in out and b in out and a != b:
                out[a] = b
                out[b] = a
    return out


def _assign_session_motivations(scenario: dict[str, Any], agent_ids: list[str], rng: random.Random) -> dict[str, str]:
    fmt = scenario.get("reality_show_format") if isinstance(scenario.get("reality_show_format"), dict) else {}
    default_map = fmt.get("default_motivations") if isinstance(fmt.get("default_motivations"), dict) else {}
    base = [str(default_map.get(aid, "survival")) for aid in agent_ids]
    shuffled = list(base)
    rng.shuffle(shuffled)
    return {aid: shuffled[idx] for idx, aid in enumerate(agent_ids)}


def _roll_with_mode(rng: random.Random, mode: str) -> int:
    if mode == "advantage":
        return max(rng.randint(1, 20), rng.randint(1, 20))
    if mode == "disadvantage":
        return min(rng.randint(1, 20), rng.randint(1, 20))
    return rng.randint(1, 20)


def _skill_bonus_for_opposed(agent_entry: dict[str, Any], skill: str) -> int:
    dnd = agent_entry.get("dnd5e_stats") if isinstance(agent_entry.get("dnd5e_stats"), dict) else {}
    mods = dnd.get("modifiers") if isinstance(dnd.get("modifiers"), dict) else {}
    traits = agent_entry.get("traits") if isinstance(agent_entry.get("traits"), dict) else {}
    ability_map = {
        "Deception": "CHA",
        "Insight": "WIS",
        "Stealth": "DEX",
        "Perception": "WIS",
        "Performance": "CHA",
        "Intimidation": "CHA",
        "Sleight of Hand": "DEX",
        "Persuasion": "CHA",
        "Endurance": "CON",
    }
    fallback = {
        "CHA": _safe_int(mods.get("CHA"), 0) or int(round(_safe_float(traits.get("cooperation"), 0.5) * 2)) - 1,
        "WIS": _safe_int(mods.get("WIS"), 0) or int(round(_safe_float(traits.get("caution"), 0.5) * 2)) - 1,
        "DEX": _safe_int(mods.get("DEX"), 0) or int(round(_safe_float(traits.get("curiosity"), 0.5) * 2)) - 1,
        "CON": _safe_int(mods.get("CON"), 0) or int(round(_safe_float(traits.get("discipline"), 0.5) * 2)) - 1,
        "STR": _safe_int(mods.get("STR"), 0) or int(round(_safe_float(traits.get("bravery"), 0.5) * 2)) - 1,
    }
    ability = ability_map.get(skill, "CHA")
    base_mod = _safe_int(mods.get(ability), fallback.get(ability, 0))
    primary = {str(x) for x in (dnd.get("primary_skills") or [])}
    secondary = {str(x) for x in (dnd.get("secondary_skills") or [])}
    weak = {str(x) for x in (dnd.get("weak_skills") or [])}
    proficiency = 2 if skill in primary else (1 if skill in secondary else (0 if skill not in weak else -1))
    return base_mod + proficiency


def _opposed_skill_pair(kind: str) -> tuple[str, str]:
    mapping = {
        "deceive": ("Deception", "Insight"),
        "investigate": ("Stealth", "Perception"),
        "support": ("Persuasion", "Insight"),
        "attack": ("Intimidation", "Endurance"),
        "chip_theft": ("Sleight of Hand", "Perception"),
        "betrayal": ("Deception", "Insight"),
        "romance": ("Performance", "Insight"),
        "trust_disclosure": ("Persuasion", "Insight"),
        "intimidate": ("Intimidation", "Insight"),
    }
    return mapping.get(kind, ("Persuasion", "Insight"))


def _resolve_opposed_roll(
    rng: random.Random,
    kind: str,
    initiator_id: str,
    target_id: str,
    per_agent: dict[str, dict[str, Any]],
    exhaustion_levels: dict[str, int],
    advantage_mode: str = "normal",
    initiator_bonus: int = 0,
    alcohol_states: dict[str, str] | None = None,
    day_phase: str = "",
    relational_penalty: dict[str, int] | None = None,
) -> dict[str, Any]:
    init_skill, target_skill = _opposed_skill_pair(kind)
    init_entry = per_agent[initiator_id]
    target_entry = per_agent[target_id]
    init_penalty = -max(0, _safe_int(exhaustion_levels.get(initiator_id), 0))
    target_penalty = -max(0, _safe_int(exhaustion_levels.get(target_id), 0))
    social_kind = kind in {"deceive", "support", "attack", "betrayal", "romance", "trust_disclosure", "intimidate"}
    init_mode = advantage_mode
    target_mode = "normal"
    if social_kind and _safe_int(exhaustion_levels.get(initiator_id), 0) >= 3 and init_mode == "normal":
        init_mode = "disadvantage"
    if social_kind and _safe_int(exhaustion_levels.get(target_id), 0) >= 3:
        target_mode = "disadvantage"
    if alcohol_states and str(day_phase) == "evening_event":
        init_alc = str(alcohol_states.get(initiator_id, "sober"))
        targ_alc = str(alcohol_states.get(target_id, "sober"))
        if init_alc in {"moderate", "heavy"} and init_skill in {"Deception", "Insight"}:
            init_mode = "disadvantage"
        if targ_alc in {"moderate", "heavy"} and target_skill in {"Deception", "Insight"}:
            target_mode = "disadvantage"
    init_d20 = _roll_with_mode(rng, init_mode)
    target_d20 = _roll_with_mode(rng, target_mode)
    init_rel = _safe_int((relational_penalty or {}).get(initiator_id), 0)
    targ_rel = _safe_int((relational_penalty or {}).get(target_id), 0)
    init_total = init_d20 + _skill_bonus_for_opposed(init_entry, init_skill) + init_penalty + initiator_bonus + init_rel
    target_total = target_d20 + _skill_bonus_for_opposed(target_entry, target_skill) + target_penalty + targ_rel
    if alcohol_states:
        init_alc = str(alcohol_states.get(initiator_id, "sober"))
        targ_alc = str(alcohol_states.get(target_id, "sober"))
        init_delta, _ = _alcohol_roll_adjustment(init_alc, kind, init_skill)
        targ_delta, _ = _alcohol_roll_adjustment(targ_alc, kind, target_skill)
        init_total += init_delta
        target_total += targ_delta
    margin = init_total - target_total
    result = "win" if margin >= 0 else "lose"
    if margin == 0:
        result = "tie"
    if margin >= 5:
        outcome_label = "success"
        outcome_score = 0.78
    elif margin >= 0:
        outcome_label = "neutral"
        outcome_score = 0.58
    elif margin >= -2:
        outcome_label = "neutral"
        outcome_score = 0.42
    else:
        outcome_label = "failure"
        outcome_score = 0.24
    return {
        "kind": kind,
        "initiator_id": initiator_id,
        "target_id": target_id,
        "initiator_total": init_total,
        "target_total": target_total,
        "result": result,
        "margin": margin,
        "outcome_label": outcome_label,
        "outcome_score": outcome_score,
    }


def _apply_exhaustion_to_resolution(resolution: Any, exhaustion_level: int, social_roll: bool) -> Any:
    if exhaustion_level <= 0:
        return resolution
    # Canonical-aligned effects:
    # L1/L3 handled via disadvantage at roll time.
    # L4 (hp max halved) modeled here as reduced tolerance/performance floor in this social sim.
    penalty = 2 if exhaustion_level >= 4 else 0
    total = _safe_int(getattr(resolution, "total_roll", 0), 0) - penalty
    target = _safe_int(getattr(resolution, "target_number", 0), 0)
    margin = total - target
    if margin >= 4:
        label, score = "success", 0.74
    elif margin >= 0:
        label, score = "neutral", 0.56
    elif margin >= -2:
        label, score = "neutral", 0.44
    else:
        label, score = "failure", 0.26
    return type(resolution)(
        action_type=resolution.action_type,
        roll_type=resolution.roll_type,
        ability_used=resolution.ability_used,
        skill_used=resolution.skill_used,
        d20_roll=resolution.d20_roll,
        total_roll=total,
        target_number=target,
        success=label != "failure",
        is_critical=resolution.is_critical,
        damage=resolution.damage,
        outcome_label=label,
        outcome_score=score,
        explanation=(
            f"{resolution.explanation}"
            + (f" [Exhaustion level {exhaustion_level}: adjusted performance -{penalty}]" if penalty else "")
        ),
    )


def _exhaustion_disadvantage_mode(exhaustion_level: int, roll_type: str) -> str:
    # Canonical 5e interpretation for this sim:
    # L1: disadvantage on ability checks
    # L3: disadvantage on attack rolls (saving throws not modeled explicitly here)
    if roll_type == "ability_check" and exhaustion_level >= 1:
        return "disadvantage"
    if roll_type == "attack_roll" and exhaustion_level >= 3:
        return "disadvantage"
    return "normal"


def _apply_disadvantage_to_resolution(
    rng: random.Random,
    resolution: Any,
    mode: str,
) -> Any:
    if mode != "disadvantage":
        return resolution
    first = _safe_int(getattr(resolution, "d20_roll", 0), 0)
    second = rng.randint(1, 20)
    new_d20 = min(first, second)
    total = _safe_int(getattr(resolution, "total_roll", 0), 0) - first + new_d20
    target = _safe_int(getattr(resolution, "target_number", 0), 0)
    margin = total - target
    if margin >= 4:
        label, score = "success", 0.74
    elif margin >= 0:
        label, score = "neutral", 0.56
    elif margin >= -2:
        label, score = "neutral", 0.44
    else:
        label, score = "failure", 0.26
    return type(resolution)(
        action_type=resolution.action_type,
        roll_type=resolution.roll_type,
        ability_used=resolution.ability_used,
        skill_used=resolution.skill_used,
        d20_roll=new_d20,
        total_roll=total,
        target_number=target,
        success=label != "failure",
        is_critical=False,
        damage=resolution.damage,
        outcome_label=label,
        outcome_score=score,
        explanation=f"{resolution.explanation} [Disadvantage applied]",
    )


def _alcohol_disadvantage_mode(
    alcohol: str,
    action_type: str,
    skill_used: str,
    day_phase: str,
) -> str:
    if str(day_phase) != "evening_event":
        return "normal"
    a = str(alcohol).lower()
    skill = str(skill_used)
    action = str(action_type)
    if a in {"moderate", "heavy"} and (skill in {"Deception", "Insight"} or action in {"deceive", "investigate"}):
        return "disadvantage"
    return "normal"


def _mbti_type_for_persona(persona: dict[str, Any]) -> str:
    profile = persona.get("mbti_profile") if isinstance(persona.get("mbti_profile"), dict) else {}
    return str(profile.get("type", "")).strip().upper()


def _choose_evening_alcohol_state(
    rng: random.Random,
    mbti: str,
    exhaustion_level: int,
    stress_level: float,
    motivation: str = "",
) -> str:
    # Evening default drifts toward moderate consumption unless constrained.
    if exhaustion_level >= 4:
        return "sober"
    extrovert = mbti.startswith("E")
    motive = str(motivation).lower()
    roll = rng.random()
    if stress_level >= 0.78 and exhaustion_level >= 3:
        return "sober" if roll < 0.7 else "light"
    if extrovert or motive in {"romance", "fame"}:
        if roll < 0.12:
            return "heavy"
        if roll < 0.58:
            return "moderate"
        if roll < 0.9:
            return "light"
        return "sober"
    if roll < 0.08:
        return "heavy"
    if roll < 0.52:
        return "moderate"
    if roll < 0.84:
        return "light"
    return "sober"


def _choose_bedtime_hour(
    rng: random.Random,
    mbti: str,
    exhaustion_level: int,
    alcohol_state: str,
    motivation: str = "",
) -> int:
    # All agents sleep; variation is timing.
    if exhaustion_level >= 3:
        return 23
    extrovert = mbti.startswith("E")
    motive = str(motivation).lower()
    socially_motivated = motive in {"romance", "fame"}
    if alcohol_state == "heavy":
        if socially_motivated or extrovert:
            return 2 if rng.random() < 0.55 else 1
        return 1
    if alcohol_state == "moderate":
        if socially_motivated:
            return 1 if rng.random() < 0.7 else 0
        return 1 if extrovert and rng.random() < 0.55 else 0
    if alcohol_state == "light":
        if socially_motivated:
            return 0 if rng.random() < 0.7 else 23
        return 0 if extrovert and rng.random() < 0.4 else 23
    if socially_motivated and exhaustion_level <= 1:
        return 0 if rng.random() < 0.55 else 23
    return 23 if not extrovert else (0 if rng.random() < 0.25 else 23)


def _alcohol_roll_adjustment(alcohol: str, action_type: str, skill_used: str) -> tuple[int, str]:
    a = str(alcohol).lower()
    skill = str(skill_used)
    action = str(action_type)
    # Task 16 calibration:
    # heavy => impaired deception/insight; light => occasional social easing for persuasion/performance.
    if a == "heavy" and (skill in {"Deception", "Insight"} or action in {"deceive", "investigate"}):
        return (-2, "heavy_impairment")
    if a == "light" and skill in {"Persuasion", "Performance"}:
        return (2, "light_inhibition_release")
    if a == "moderate" and skill in {"Deception", "Insight"}:
        return (-1, "moderate_blunting")
    return (0, "")


def _sleep_quality_and_recovery(
    rng: random.Random,
    stress_level: float,
    bedtime_hour: int,
    exhaustion_level: int,
) -> tuple[str, int, float]:
    # 5e-compatible: long rest removes exactly one exhaustion level when restful.
    # Returns (sleep_quality, exhaustion_reduction, stress_recovery).
    # Very poor sleep: severe exhaustion or very late bedtime.
    if bedtime_hour in {2, 3} or exhaustion_level >= 4:
        recovery = 0.0 if (stress_level >= 0.90 or bedtime_hour in {2, 3}) else float(rng.uniform(0.03, 0.05))
        return ("interrupted", 0, recovery)

    # Poor sleep under high stress: no exhaustion recovery, small stress drop.
    poor_sleep = stress_level >= 0.78 or (stress_level >= 0.65 and rng.random() < 0.45)
    if poor_sleep:
        if exhaustion_level in {2, 3}:
            return ("poor", 0, float(rng.uniform(0.10, 0.15)))
        return ("poor", 0, float(rng.uniform(0.10, 0.13)))

    # Restful sleep: exactly one exhaustion removed, larger stress reset.
    if bedtime_hour <= 23 and exhaustion_level <= 1:
        return ("restful", 1, float(rng.uniform(0.25, 0.30)))
    if exhaustion_level in {2, 3}:
        return ("restful", 1, float(rng.uniform(0.10, 0.15)))
    return ("restful", 1, float(rng.uniform(0.08, 0.12)))


def _fallback_visible_action(
    action_type: str,
    bracket_status: str,
    persona: dict[str, Any] | None = None,
    exhaustion_level: int = 0,
    thread_id: str = "social",
    variant_index: int = 0,
) -> str:
    mbti = _mbti_type_for_persona(persona or {})
    if exhaustion_level >= 5:
        if mbti.endswith("TJ"):
            return "I steady myself against the rail, state one concrete next step, and ask for confirmation before moving."
        if mbti.endswith("FP"):
            return "I force myself upright, name what I can still do right now, and ask one person to cover what I cannot."
        return "I speak briefly, choose one practical action I can still execute, and stay in place to avoid collapse."
    if bracket_status == "service_staff":
        mapping = {
            "support": [
                "I refill Zara's glass, quietly tell Mira that Davan named two targets at the pantry door, and keep circulating.",
                "I clear the side table, pass Nessa one specific whisper about who is isolating whom, and move before eyes stay on me.",
                "I deliver plates to the terrace and tell Rael exactly who changed the vote order story first.",
            ],
            "investigate": [
                "I wipe the bar rail, ask who authorized the handoff shift tonight, and note who stops speaking when Fen steps in.",
                "I reset glasses near the back booth, ask who moved first after the sponsor call, and track who checks exits before answering.",
                "I pause by the sink station, ask who got left out of the agreement, and watch whose timeline suddenly shortens.",
            ],
            "deceive": [
                "I tell Elin the vote talk is still split, then steer her away from the group discussing service-staff reinstatement.",
                "I say the room is calmer than it is, then redirect two competitors toward the wrong alliance read.",
                "I understate what I overheard and seed a softer version with someone likely to repeat it upward.",
            ],
            "challenge": [
                "I step into the center aisle and issue a formal reinstatement challenge to one named competitor.",
                "I set down the tray, call for reinstatement terms publicly, and name my target without hesitation.",
                "I interrupt service flow long enough to issue a direct reinstatement challenge in front of the room.",
            ],
        }
    else:
        investigate_line = (
            "I ask, 'Who controlled the key handoff after lights-out?' then watch one specific person while noting who turns away first."
        )
        if mbti.endswith("TJ"):
            investigate_line = (
                "I ask for a minute-by-minute handoff timeline, then keep my eyes on the first person whose timeline drifts."
            )
        elif mbti.endswith("FP"):
            investigate_line = (
                "I ask who held control last, then track the one reaction that feels too fast and too defensive."
            )
        elif mbti.endswith("FJ"):
            investigate_line = (
                "I ask who was left out of the handoff conversation, then watch who checks their partner before answering."
            )
        elif mbti.endswith("TP"):
            investigate_line = (
                "I ask for a direct custody sequence, then observe which detail gets skipped when pressure rises."
            )
        physical_attack = "I call the next move in the open and force one rival to answer in front of everyone."
        if thread_id == "physical":
            physical_attack = "I push the pace, call a direct contest line, and make one rival respond under time pressure."
        mapping = {
            "attack": [
                "I face one rival directly and say, 'Your vote pitch changed twice today, explain it now.'",
                physical_attack,
                "I call out one contradiction in public and hold eye contact until someone answers.",
            ],
            "defend": [
                "I answer point-by-point, reject the accusation, and ask the room to verify the timeline.",
                "I keep my voice flat, correct each claim in sequence, and refuse to let framing drift.",
                "I restate the facts, challenge the premise, and force the conversation back onto evidence.",
            ],
            "investigate": [
                investigate_line,
                "I ask one narrow question tied to today's thread, then watch who shifts posture before speaking.",
                "I request a direct sequence from two people and track the first detail that no longer matches.",
            ],
            "support": [
                "I sit beside my partner, name one risk we can solve together tonight, and commit to one specific task.",
                "I back one ally in front of the room and offer one concrete action they can count on this turn.",
                "I stabilize the pair line, acknowledge stress out loud, and set one practical next step.",
            ],
            "deceive": [
                "I claim I am undecided while quietly signaling commitment to a different alliance path.",
                "I present a harmless version of my intent and let the room infer the wrong priority.",
                "I mirror concern, offer partial truth, and conceal the move that actually matters.",
            ],
            "retreat": [
                "I step out to the side terrace, stop talking for a minute, then re-enter with one short statement.",
                "I pull out of the center, let others overcommit, and return with a narrower ask.",
                "I go quiet, reposition physically, and choose observation over immediate confrontation.",
            ],
            "challenge": [
                "I name the terms publicly and lock a direct challenge before anyone can reframe it.",
                "I state challenge terms in one sentence and force a yes/no response from the target.",
                "I close side debate, formalize the challenge, and commit the room to a decision point.",
            ],
        }
    vals = mapping.get(action_type)
    if isinstance(vals, list) and vals:
        return vals[variant_index % len(vals)]
    return "I take one concrete step, ask one direct question, and hold my position."


def _reactive_zone_fallback(
    agent_id: str,
    mbti: str,
    action_type: str,
    bracket_status: str,
    thread_id: str = "social",
    variant_index: int = 0,
) -> str:
    profile = {
        "a_strategist": [
            "I cut in cold: 'Names. Sequence. No padding.' I point to the exact gap and stop.",
            "I strip the room to two variables and say only the contradiction that still stands.",
            "I remove all warmth: 'Either the sequence is false or your claim is.' I wait.",
        ],
        "a_catalyst": [
            "I say it before filtering: 'No, that is wrong.' I move in and force the response now.",
            "I react first: 'Pick a side and say it.' My tone lands harder than I intended.",
            "I push fast and loud: 'Then show me, right now.' I do not soften it.",
        ],
        "a_mediator": [
            "I keep it gentle on the surface: 'Let's reset facts and move.' I place the reset where it protects me.",
            "I mediate with an edge: 'We're not doing spirals.' I frame the next step before objections land.",
            "I sound calm, but steer hard: 'One version survives this turn. Choose it now.'",
        ],
        "a_enforcer": [
            "I issue it like a command: 'Answer directly. Now.' No explanation.",
            "I flatten the room: 'Stop reframing. Give me the sequence.'",
            "I go brittle and short: 'You talk after you answer.'",
        ],
        "a_advocate": [
            "I go quiet, then drop one line that lands too hard for repair this turn.",
            "I hold eye contact and say the thing I should have held back.",
            "I speak once, low and precise, and the silence after does more damage than the sentence.",
        ],
        "a_operator": [
            "I say almost nothing. I shift position and force the angle to change.",
            "I answer with two words, then communicate the rest through where I stand.",
            "I withhold speech, watch one person only, and make the room feel that choice.",
        ],
        "a_steward": [
            "I retreat into function: fix one task, then deliver one hard constraint without cushioning.",
            "I steady myself through practical motion, then state the rule everyone is ignoring.",
            "I keep serving, but my tone thins: 'We still need this resolved before vote.'",
        ],
        "a_connector": [
            "I jump threads too fast: 'No, wait, that frame is off and the timing is off.'",
            "I get louder and less coherent, trying to hold three framings at once.",
            "I overtalk the room, then realize mid-sentence I lost my own thread.",
        ],
    }
    if bracket_status == "service_staff":
        service_profile = {
            "a_operator": "I stay near the service counter, tap once toward the side hall, and signal who just switched stories.",
            "a_steward": "I set down fresh glasses, tell one competitor exactly what I heard at the pantry turn, and keep moving.",
        }
        if agent_id in service_profile:
            return service_profile[agent_id]
    if agent_id in profile:
        vals = profile[agent_id]
        return vals[variant_index % len(vals)]
    if mbti.startswith("I"):
        return "I answer in short fragments, name one contradiction, and stop talking."
    return "I react before polishing it, call out one concrete mismatch, and hold the room for a response."


def _shadow_style_instruction(agent_id: str, shadow_layer: str) -> str:
    layer = str(shadow_layer or "").strip().lower()
    if not layer:
        return ""
    shadow_map: dict[str, dict[str, str]] = {
        "a_advocate": {
            "opposing_personality": "be rigid and judgment-heavy; reduced warmth",
            "senex_witch": "sound sanctimonious and controlling",
            "trickster": "use cryptic wording that creates confusion",
            "demon": "say raw truths that cut and destabilize relationships",
        },
        "a_catalyst": {
            "opposing_personality": "be suspicious and connection-averse",
            "senex_witch": "be reckless and short-horizon",
            "trickster": "perform emotion as a tactic",
            "demon": "act from paranoid conviction despite weak evidence",
        },
        "a_connector": {
            "opposing_personality": "be repetitive and stuck on one frame",
            "senex_witch": "use social skill to control, not connect",
            "trickster": "perform warmth while extracting intel",
            "demon": "catastrophize and act as if worst-case is fact",
        },
        "a_enforcer": {
            "opposing_personality": "be procedural and dehumanized",
            "senex_witch": "be punitive and tyrannical",
            "trickster": "bend your own rules while enforcing others",
            "demon": "erupt in wounded, personal rage",
        },
        "a_mediator": {
            "opposing_personality": "withhold and close down",
            "senex_witch": "weaponize insight against vulnerabilities",
            "trickster": "sound transparent while positioning strategically",
            "demon": "act impulsively and say things that break trust",
        },
        "a_operator": {
            "opposing_personality": "refuse social contract entirely",
            "senex_witch": "be contemptuous and dismissive",
            "trickster": "perform competence while overcommitting",
            "demon": "show an out-of-character emotional eruption",
        },
        "a_steward": {
            "opposing_personality": "double down on rigid routine",
            "senex_witch": "use caregiving to create obligation",
            "trickster": "be passive-aggressive under a helpful tone",
            "demon": "treat catastrophic interpretations as certain truth",
        },
        "a_strategist": {
            "opposing_personality": "be abstract and detached from immediate reality",
            "senex_witch": "prioritize your model over new evidence",
            "trickster": "default to compulsive contrarian moves",
            "demon": "drop planning and make an irreversible impulse move",
        },
    }
    aid_map = shadow_map.get(agent_id, {})
    style = aid_map.get(layer, "")
    if not style:
        return ""
    return (
        f"\nSHADOW BEHAVIOR MODE ({layer}): {style}. "
        "Language should be qualitatively different from grounded mode; allow interpersonal damage and unrecovered tension."
    )

def _looks_like_json_payload(text: str) -> bool:
    raw = (text or "").strip()
    if not raw:
        return False
    if raw.startswith("{") and raw.endswith("}"):
        return True
    if "```json" in raw.lower():
        return True
    return '"action"' in raw and "{" in raw and "}" in raw


def _is_vague_investigate_text(action_type: str, text: str) -> bool:
    if action_type != "investigate":
        return False
    t = _normalize_text(text).lower()
    if not t:
        return True
    vague_markers = [
        "ask targeted questions",
        "watch reactions",
        "observe the room",
        "gather information",
        "read the room",
    ]
    return any(marker in t for marker in vague_markers) and "?" not in t


def _is_generic_investigate_pattern(text: str) -> bool:
    t = _normalize_text(text).lower()
    generic_bits = [
        "direct sequence",
        "detail that no longer matches",
        "one narrow question tied to today's thread",
        "track the first detail",
        "watch who shifts posture",
    ]
    return any(b in t for b in generic_bits)


def _contains_quoted_dialogue(text: str) -> bool:
    t = str(text or "").strip()
    if not t or t.lower() == "null":
        return False
    pairs = [
        ('"', '"'),
        ("\u201c", "\u201d"),
    ]
    for a, b in pairs:
        if a in t and b in t and t.find(a) < t.rfind(b):
            inside = t[t.find(a) + 1 : t.rfind(b)].strip()
            if len(inside.split()) >= 3:
                return True
    return False


_META_SPEECH_PATTERNS = [
    "partial truth",
    "harmless version",
    "concrete step",
    "direct question",
    "mirror concern",
    "point-by-point",
    "point by point",
    "flat delivery",
    "sharp observation",
]


def _is_meta_speech_description(text: str) -> bool:
    t = _normalize_text(str(text or "")).lower()
    if not t or t == "null":
        return False
    in_quotes = _contains_quoted_dialogue(t)
    if in_quotes:
        return False
    return any(p in t for p in _META_SPEECH_PATTERNS)


_PHYSICAL_VERBS = {
    "step",
    "move",
    "set",
    "pick",
    "turn",
    "lean",
    "sit",
    "stand",
    "walk",
    "place",
    "touch",
    "cross",
    "reach",
    "drop",
    "raise",
    "lower",
    "shift",
    "angle",
    "position",
    "approach",
    "retreat",
    "pause",
    "stop",
}


def _contains_physical_verb(text: str) -> bool:
    t = _normalize_text(str(text or "")).lower()
    if not t or t == "null":
        return False
    words = re.findall(r"[a-zA-Z]+", t)
    return any(w in _PHYSICAL_VERBS for w in words)


def _validate_rendered_fields(spoken_content: str, physical_action: str) -> list[str]:
    failures: list[str] = []
    sp = _normalize_text(spoken_content or "")
    ph = _normalize_text(physical_action or "")
    sp_null = not sp or sp.lower() == "null"
    ph_null = not ph or ph.lower() == "null"
    if sp_null and ph_null:
        failures.append("both_spoken_and_physical_null")
    if not sp_null:
        if not _contains_quoted_dialogue(sp):
            failures.append("spoken_missing_quoted_dialogue")
        if _is_meta_speech_description(sp):
            failures.append("spoken_meta_speech_description")
    if not ph_null:
        if not _contains_physical_verb(ph):
            failures.append("physical_missing_observable_verb")
    return failures


def _parse_group_outcome_payload(text: str) -> tuple[str, list[dict[str, Any]]]:
    data = _parse_json_object(text)
    if not data:
        return (_normalize_text(text), [])
    narrative = _normalize_text(str(data.get("narrative", ""))) or _normalize_text(text)
    damage = data.get("damage_events")
    if not isinstance(damage, list):
        damage = []
    out: list[dict[str, Any]] = []
    allowed = {"deception", "attack", "gaslighting", "manipulation", "public_humiliation"}
    for item in damage:
        if not isinstance(item, dict):
            continue
        target = str(item.get("target", "")).strip()
        dtype = str(item.get("type", "")).strip().lower()
        severity = _safe_float(item.get("severity"), 0.0)
        if not target or dtype not in allowed:
            continue
        out.append({"target": target, "type": dtype, "severity": _clamp(severity, 0.0, 1.0)})
    return (narrative, out)


def _build_damage_prompt_injection(agent_id: str, events: list[dict[str, Any]]) -> str:
    if not events:
        return ""
    lines: list[str] = []
    for ev in events:
        src = str(ev.get("source_agent_id", "someone"))
        dtype = str(ev.get("damage_type", "deception"))
        turn_applied = _safe_int(ev.get("turn_applied"), 0)
        if dtype == "gaslighting":
            lines.append(
                f"You were gaslit by {src} on turn {turn_applied}. "
                "Your internal_intent this turn must include at least one moment of self-doubt about your current read."
            )
        elif dtype == "public_humiliation":
            lines.append(
                f"You were publicly humiliated by {src} on turn {turn_applied}. "
                "Your internal_intent must acknowledge others remember this moment."
            )
        elif dtype == "manipulation":
            lines.append(
                f"You were manipulated by {src} on turn {turn_applied}. "
                "Your internal_intent should include caution and second-guessing around intent framing."
            )
        elif dtype == "attack":
            lines.append(
                f"You were targeted aggressively by {src} on turn {turn_applied}. "
                "Your internal_intent should carry protective bias and reduced trust."
            )
        else:
            lines.append(
                f"You took deception damage from {src} on turn {turn_applied}. "
                "Your internal_intent should include uncertainty about whose narrative is reliable."
            )
    return "\n".join(lines)


def _active_social_damage_events(events: list[dict[str, Any]], turn_index: int) -> list[dict[str, Any]]:
    active: list[dict[str, Any]] = []
    for ev in events:
        start = _safe_int(ev.get("turn_applied"), 0)
        half_life = max(1, _safe_int(ev.get("half_life_turns"), 4))
        if start <= 0:
            continue
        if turn_index - start <= half_life:
            active.append(ev)
    return active


def _social_damage_confidence_penalty(events: list[dict[str, Any]], source_agent_id: str, turn_index: int) -> int:
    if not source_agent_id:
        return 0
    for ev in _active_social_damage_events(events, turn_index):
        if str(ev.get("source_agent_id", "")).strip() == source_agent_id:
            return -2
    return 0


def _social_damage_stress_floor_delta(events: list[dict[str, Any]], turn_index: int) -> float:
    active_count = len(_active_social_damage_events(events, turn_index))
    return _clamp(active_count * 0.05, 0.0, 0.25)


def _int6_9_reasoning_violations(private_reasoning: str) -> list[str]:
    text = _normalize_text(private_reasoning or "")
    if not text:
        return []
    reasons: list[str] = []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) > 1:
        reasons.append("more_than_one_sentence")
    checks = [
        ("which means", "contains_which_means"),
        ("before they", "contains_before_they"),
        ("i need to know if", "contains_i_need_to_know_if"),
        ("consolidating", "contains_consolidating"),
        ("positioning", "contains_positioning"),
        ("in four minutes", "contains_in_four_minutes"),
    ]
    lowered = text.lower()
    for needle, label in checks:
        if needle in lowered:
            reasons.append(label)
    if "because" in lowered:
        reasons.append("contains_because")
    return reasons


def _model_group_scene(
    llm: _LLMClient,
    dm_persona: dict[str, Any],
    scenario: dict[str, Any],
    challenge: dict[str, Any],
    turn_index: int,
    state_view: list[dict[str, Any]],
    alliance_view: dict[str, list[str]],
    history: list[dict[str, str]],
) -> str:
    constraints = scenario.get("dm_behavioural_constraints") if isinstance(scenario.get("dm_behavioural_constraints"), list) else None
    recovery_mode = bool(challenge.get("recovery_mode", False))
    exhausted_agents = challenge.get("exhausted_agents") if isinstance(challenge.get("exhausted_agents"), list) else []
    near_incap_agents = challenge.get("near_incapacitated_agents") if isinstance(challenge.get("near_incapacitated_agents"), list) else []
    day_phase = str(challenge.get("day_phase", ""))
    day_thread = str(challenge.get("day_thread_prompt", ""))
    low_stress_social = (
        str(day_phase) in {"social_time", "evening_event"}
        and _safe_float(challenge.get("average_group_stress"), 0.0) < 0.35
        and not recovery_mode
    )

    if low_stress_social:
        instruction = (
            "Write a shared scene setup in 1-2 paragraphs. "
            "This is a LOW-PRESSURE social phase: the formal challenge structure is dissolved. "
            "Do NOT open with a conflict or threat. Instead, open with the physical environment-"
            "the sun, the pool, the bar, the terrace-and show agents doing ordinary things: "
            "refilling a drink, adjusting a chair, looking at their phone, talking about nothing in particular. "
            "The tension from earlier sessions lives in the background, not the foreground. "
            "End with an OPEN OBSERVATION, not a direct question or pressure prompt. "
            "Example endings: 'The afternoon is quiet. No one has moved in ten minutes.' "
            "or 'Someone laughs at something. No one can quite remember why.' "
            "or 'The sun is still high. There are hours left before the evening vote.' "
            "Resist the urge to manufacture urgency. Let the scene breathe."
        )
    else:
        instruction = "Write a shared scene setup in 1-2 paragraphs and end with one direct question."
    if day_phase == "evening_event":
        instruction += (
            " OPEN with an explicit EVENING EVENT phase declaration: the group has gathered, alcohol is present, "
            "day pressure is releasing into looser and more volatile social dynamics. "
            "This is not a challenge phase; it is a social arena where inhibition drops and motivations leak."
        )
    if day_phase == "morning_chip_distribution":
        instruction += " At scene start, explicitly report each agent's visible exhaustion level and sleep quality from the night."
    if recovery_mode:
        instruction += (
            " Recovery mode is active: reduce escalation, create recovery-supporting options, and avoid piling additional hard stressors."
        )
    if _safe_float(challenge.get("average_group_stress"), 0.0) > 0.70:
        instruction += (
            " Average stress is high: include one explicit de-escalation beat (shared meal, humor break, practical reset task, or producer interruption) before new escalation."
        )
    if day_thread:
        instruction += f" Narrative thread for this day: {day_thread}"
    instruction += (
        " You are allowed to generate unrecovered social failure: people say things they cannot unsay, failed repair attempts, "
        "and turn endings that leave emotional rupture unresolved."
    )
    if near_incap_agents:
        instruction += (
            f" Agents near incapacitation (exhaustion 5): {near_incap_agents}. Reduce demands on these agents and reflect visible impairment."
        )
    prompt = {
        "mode": "group_scene_prompt",
        "turn_index": turn_index,
        "scenario_title": scenario.get("title", ""),
        "session_type": scenario.get("session_type", ""),
        "challenge": challenge,
        "agent_states": state_view,
        "alliances_public": alliance_view,
        "recent_history": history[-8:],
        "instruction": instruction,
        "recovery_mode": recovery_mode,
        "exhausted_agents": exhausted_agents,
        "near_incapacitated_agents": near_incap_agents,
    }
    system_prompt = _dm_system_prompt(dm_persona, behavioural_constraints=constraints)
    user_prompt = json.dumps(prompt, ensure_ascii=False)
    try:
        payload = llm.json(system_prompt=system_prompt, user_prompt=user_prompt, temperature=0.5)
        if isinstance(payload, dict):
            return _normalize_text(json.dumps(payload, ensure_ascii=False))
    except Exception:
        pass
    return _normalize_text(
        llm.text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.8,
        )
    )


def _model_group_outcome(
    llm: _LLMClient,
    dm_persona: dict[str, Any],
    scenario: dict[str, Any],
    challenge: dict[str, Any],
    turn_index: int,
    actions_payload: list[dict[str, Any]],
    history: list[dict[str, str]],
) -> str:
    constraints = scenario.get("dm_behavioural_constraints") if isinstance(scenario.get("dm_behavioural_constraints"), list) else None
    day_phase = str(challenge.get("day_phase", ""))
    day_thread = str(challenge.get("day_thread_prompt", ""))
    instruction = (
        "Return JSON with keys: "
        "narrative (string) and damage_events (list). "
        "Each damage_events item must be {target, type, severity}. "
        "type must be one of: deception, attack, gaslighting, manipulation, public_humiliation. "
        "Only include events that were actually socially damaging in this turn."
    )
    if day_phase == "evening_event":
        instruction += (
            " For evening events, show micro-slippages: imprecise wording, body-language tells, or small confessions "
            "from agents trying to conceal deception under alcohol/fatigue pressure."
        )
    instruction += (
        " Include visible emotional impact: who goes still, who withdraws, who fails to repair, and what social damage remains open into the next turn."
    )
    if day_thread:
        instruction += f" Keep continuity with today's thread: {day_thread}"
    prompt = {
        "mode": "group_resolution",
        "turn_index": turn_index,
        "challenge": challenge,
        "actions": actions_payload,
        "recent_history": history[-8:],
        "instruction": instruction,
    }
    return _normalize_text(
        llm.text(
            system_prompt=_dm_system_prompt(dm_persona, behavioural_constraints=constraints),
            user_prompt=json.dumps(prompt, ensure_ascii=False),
            temperature=0.8,
        )
    )


def _minimal_intent_for_persona(agent_id: str, zone: str) -> str:
    """Return a persona-appropriate minimal intent string for unparseable fallback."""
    zone = str(zone or "").lower()
    intents = {
        "a_strategist": "I read the room and withhold my position until the pattern clarifies.",
        "a_operator": "I track who moves and who holds, then act on the gap.",
        "a_mediator": "I observe the relational field and wait for the right entry point.",
        "a_enforcer": "I hold authority by not reacting until I understand the full shape.",
        "a_catalyst": "I feel the room's energy and stay available without committing.",
        "a_connector": "I track connections between people and look for the unexpected link.",
        "a_advocate": "I listen for what is being said beneath what is being performed.",
        "a_steward": "I note what each person needs and hold the detail that will matter later.",
    }
    return intents.get(str(agent_id), "I observe and wait for the moment to act.")


def _model_group_agent_action(
    llm: _LLMClient,
    persona: dict[str, Any],
    challenge: dict[str, Any],
    shared_scene: str,
    history: list[dict[str, str]],
    psych_injection: str,
    visible_partner_actions: list[dict[str, str]],
    all_agent_ids: list[str],
    self_agent_id: str,
    bracket_status: str,
    scenario_type: str,
    allow_vote: bool,
    dnd5e_stats: dict[str, Any] | None = None,
    motivation: str = "",
    current_partner: str = "",
    relationship_state: str = "Neutral",
    exhaustion_level: int = 0,
    day_phase: str = "",
    alcohol_state: str = "sober",
    current_zone: str = "",
    active_shadow_layer: str = "",
    primary_thread: str = "social",
    fallback_variant_index: int = 0,
    stress_cooldown_turns: int = 0,
    damage_prompt_injection: str = "",
) -> dict[str, Any]:
    service_mode = bracket_status == "service_staff"
    demon_mode = str(active_shadow_layer).strip().lower() == "demon"
    int_score_for_reasoning = _safe_int((dnd5e_stats or {}).get("INT"), 10) if isinstance(dnd5e_stats, dict) else 10
    int6_9_constraint = ""
    if int_score_for_reasoning <= 9:
        int6_9_constraint = (
            "\nINT 6-9 REASONING CONSTRAINT (HARD): private_reasoning must be ONE sentence only. "
            "It must describe an immediate observation about what is directly visible now. "
            "Do NOT use causal chains or future modeling. "
            "Do NOT include: 'because', 'which means', 'before they', 'I need to know if', "
            "'consolidating', 'positioning', or 'in four minutes'. "
            "If your draft includes any of those, rewrite to one immediate reactive sentence."
        )
    allowed_actions = sorted(_service_allowed_actions() if service_mode else _competitor_allowed_actions())
    shadow_style = _shadow_style_instruction(self_agent_id, active_shadow_layer)
    emotion_spectrum = (
        "\nEMOTIONAL REGULATION SPECTRUM:\n"
        "Grounded/Pressured: regulated emotion.\n"
        "Strained: control effort is visible.\n"
        "Reactive: intermittent slips, raw moments before recovery.\n"
        "Overwhelmed: regulation failing; unfiltered disclosures and ruptures.\n"
        "If alcohol is moderate/heavy in evening_event, express emotion one zone less regulated.\n"
    )
    low_pressure_turn = (
        str(day_phase) in {"social_time", "evening_event"}
        and _safe_float(str(challenge.get("average_group_stress", 0.0)), 0.0) < 0.35
        and str(current_zone).lower() in {"grounded", "pressured"}
        and not demon_mode
    )
    if scenario_type == "group_competitive":
        if low_pressure_turn:
            instruction = (
                "Return JSON with the following keys:\n"
                "  internal_intent: string. One sentence - what you are noticing or feeling "
                "in this moment, not what you are trying to accomplish strategically.\n"
                "  action: dict with key action_type.\n"
                "  spoken_content: actual words spoken, or null. "
                "These can be casual, mundane, or off-topic. "
                "Not everything said needs to carry strategic weight.\n"
                "  physical_action: concrete observable body action, or null.\n"
                "  bonus_action: null.\n"
                "  movement: where you physically move or settle, or null.\n"
                "  object_interaction: any object you use or touch, or null.\n"
                "  alliance_action: {form: [], break: []}.\n"
                "  vote_target: null.\n"
                "  reinstatement_challenge_target: null.\n"
                "  opposed_roll_target: null.\n"
                "  chip_theft_target: null.\n"
                "  mini_event_intent: none.\n"
                "  trust_disclose: false.\n"
                "\n"
                "LOW-PRESSURE SOCIAL MODE - IMPORTANT:\n"
                "  You do NOT need to make a tactical move this turn.\n"
                "  You are allowed to simply be present: sit in the sun, pour a drink, "
                "say something ordinary, listen to music, complain about the heat.\n"
                "  internal_intent should reflect what you are genuinely experiencing "
                "right now - curiosity, boredom, relief, mild wariness - not a strategy.\n"
                "  spoken_content should sound like something a real person would say "
                "in a relaxed moment, not a debate move.\n"
                "  Tactical silence is valid. Casual conversation is valid. "
                "Doing nothing visible is valid if your physical_action is concrete.\n"
                "  Action-type guidance for this phase: support and investigate are natural; "
                "attack and deceive are unusual unless something has just happened to provoke them.\n"
                + emotion_spectrum
                + (f"\nDAMAGE CASCADE CONTEXT:\n{damage_prompt_injection}\n" if damage_prompt_injection else "")
                + int6_9_constraint
            )
        else:
            day_thread = str(challenge.get("day_thread_prompt", ""))
            evening_block = ""
            if day_phase == "evening_event":
                evening_block = (
                    "  EVENING EVENT PHASE: alcohol is present, social inhibition is lower, and relational moves are high impact.\n"
                    "  If you are concealing something, keep in mind deception slips are more likely under moderate/heavy consumption.\n"
                    "  One-on-one trust/connection moves can shift relationship state faster than daytime interactions.\n"
                    "  Romance/intimacy moves are valid only with Trusted or Bonded partners.\n"
                )
            service_block = ""
            if service_mode:
                service_block = (
                    "  SERVICE-STAFF MODE: use physical access for concrete actions: eavesdrop on named competitors, pass specific intel to a named target, "
                    "attempt chip theft, or stage subtle sabotage/support tied to one visible object or conversation.\n"
                )
            instruction = (
                "Return JSON with the following keys:\n"
                "  internal_intent: string. One sentence describing what you are trying to accomplish mechanically.\n"
                "  action: dict with key action_type.\n"
                "  spoken_content: actual words spoken this turn in quotation marks, or null.\n"
                "  physical_action: concrete observable body action, or null.\n"
                "  bonus_action: dict with keys action_type and description, or null.\n"
                "  movement: where you physically move this turn, or null.\n"
                "  object_interaction: any object you touch or use, or null.\n"
                "  alliance_action: dict with keys form (list) and break (list), or empty lists.\n"
                "  vote_target: one agent_id or null.\n"
                "  reinstatement_challenge_target: one competitor agent_id if action_type is challenge, else null.\n"
                "  opposed_roll_target: one agent_id you are directly testing this turn, or null.\n"
                "  chip_theft_target: one agent_id if attempting chip theft in social_time, else null.\n"
                "  mini_event_intent: one of [eavesdrop, steal, romance, betray, intimidate, none].\n"
                "  trust_disclose: boolean. True only when disclosing your motivation to a Trusted/Bonded partner.\n"
                "  Action-choice rule: situation drives action choice; stats influence success probability.\n"
                "  If primary_thread is physical, prefer defend/attack/support over repetitive investigation loops.\n"
                "  Investigate actions must include at least one concrete question and one concrete observation; reject vague phrasing.\n"
                "  SCHEMA RULES (HARD):\n"
                "    - At least one of spoken_content or physical_action must be non-null.\n"
                "    - spoken_content must be actual dialogue (quoted words), not meta-description.\n"
                "    - physical_action must contain concrete observable physical verbs.\n"
                "  Answer the three fields sequentially as if answering questions in order:\n"
                "    1) INTERNAL INTENT\n"
                "    2) SPOKEN CONTENT\n"
                "    3) PHYSICAL ACTION\n"
                "  Do not collapse these into generic narration.\n"
                + (f"  Today's primary thread: {day_thread}\n  Anchor your social/investigative choices to this thread, not a generic chip narrative.\n" if day_thread else "")
                + evening_block
                + service_block
                + emotion_spectrum
                + shadow_style
                + (f"\nDAMAGE CASCADE CONTEXT:\n{damage_prompt_injection}\n" if damage_prompt_injection else "")
                + "Do NOT reveal your strategy in visible description."
                + int6_9_constraint
            )
    elif scenario_type == "group_cooperative":
        instruction = (
            "Return JSON with keys private_reasoning, action, bonus_action, movement, object_interaction, alliance_action, vote_target, reinstatement_challenge_target. "
            "private_reasoning should be 1-2 tactical sentences about delivery and coordination. "
            "Action-choice rule: situation drives action choice; stats influence success probability."
            + int6_9_constraint
        )
    else:
        instruction = (
            "Return JSON with keys private_reasoning, action, bonus_action, movement, object_interaction, alliance_action, vote_target, reinstatement_challenge_target. "
            "Action-choice rule: situation drives action choice; stats influence success probability."
            + int6_9_constraint
        )

    prompt = {
        "challenge": challenge,
        "shared_scene": shared_scene,
        "recent_history": history[-6:],
        "psychological_state": psych_injection,
        "allied_partner_actions": visible_partner_actions,
        "all_agent_ids": all_agent_ids,
        "self_agent_id": self_agent_id,
        "bracket_status": bracket_status,
        "motivation_hidden": motivation,
        "current_partner": current_partner,
        "relationship_state_with_partner": relationship_state,
        "exhaustion_level": exhaustion_level,
        "day_phase": day_phase,
        "alcohol_state": alcohol_state,
        "zone": current_zone,
        "active_shadow_layer": active_shadow_layer,
        "primary_thread": primary_thread,
        "stress_cooldown_turns": stress_cooldown_turns,
        "allowed_action_types": allowed_actions,
        "allow_vote": allow_vote,
        "instruction": instruction,
    }
    max_tokens_override = None
    if demon_mode:
        base_max = _safe_int(os.getenv("EXAM_ANTHROPIC_MAX_TOKENS", "4000"), 4000)
        max_tokens_override = max(256, int(base_max * 0.30))

    validation_failures: list[str] = []
    regenerations = 0
    data: dict[str, Any] = {}
    raw_response_text = ""
    for attempt in range(4):
        local_prompt = dict(prompt)
        if validation_failures:
            local_prompt["validation_feedback"] = {
                "failed_fields": validation_failures,
                "instruction": (
                    "Your previous response failed validation. "
                    "For SPOKEN_CONTENT provide actual quoted words. "
                    "For PHYSICAL_ACTION provide concrete observable body action with physical verbs. "
                    "Do not provide descriptions of speech; provide speech itself."
                ),
            }
        raw_response_text = _normalize_text(
            llm.text(
                system_prompt=_agent_system_prompt(persona, scenario_type=scenario_type, dnd5e_stats=dnd5e_stats),
                user_prompt=json.dumps(local_prompt, ensure_ascii=False),
                temperature=0.6,
                max_tokens_override=max_tokens_override,
            )
        )
        data = _parse_json_object(raw_response_text)
        internal_intent_chk = _normalize_text(
            str(data.get("internal_intent", "")) or str(data.get("private_reasoning", ""))
        )
        spoken_content_chk = _normalize_text(str(data.get("spoken_content", "null")))
        physical_action_chk = _normalize_text(str(data.get("physical_action", "null")))
        # Empty-content gate: if the model produced JSON but all three key content
        # fields are empty or null, treat this as a generation failure and retry.
        # Do not count this as a validation_failure - it is a different kind of miss.
        _spoken_empty = not spoken_content_chk or spoken_content_chk.lower() == "null"
        _physical_empty = not physical_action_chk or physical_action_chk.lower() == "null"
        _intent_empty = not internal_intent_chk
        if _intent_empty and _spoken_empty and _physical_empty:
            if attempt < 3:
                regenerations += 1
                continue
            # On final attempt, fall through to validation and preserve logic.
        # Auto-normalize plain speech into quoted dialogue to prevent schema churn.
        if spoken_content_chk and spoken_content_chk.lower() != "null":
            if not _contains_quoted_dialogue(spoken_content_chk) and not _is_meta_speech_description(spoken_content_chk):
                if len(spoken_content_chk.split()) >= 3:
                    spoken_content_chk = f"\"{spoken_content_chk.strip('\"')}\""
                    data["spoken_content"] = spoken_content_chk
        validation_failures = _validate_rendered_fields(spoken_content_chk, physical_action_chk)
        action_chk = data.get("action") if isinstance(data.get("action"), dict) else {}
        action_type_chk = _normalize_action_type_for_bracket(str(action_chk.get("action_type", "")), bracket_status=bracket_status)
        if not validation_failures:
            break
        regenerations += 1

    if validation_failures and regenerations >= 3:
        # Accept the last parsed response as-is when validation could not be satisfied.
        # Only use a minimal observation fallback if we have nothing parseable at all.
        if isinstance(data, dict) and data:
            # Preserve whatever the model produced. Only fill null required fields.
            if not str(data.get("action", {}).get("action_type", "")).strip():
                data.setdefault("action", {})["action_type"] = "investigate"
            spoken_raw = str(data.get("spoken_content", "")).strip()
            physical_raw = str(data.get("physical_action", "")).strip()
            if not spoken_raw and not physical_raw:
                # Neither field has content. Use a minimal observation, not a retreat downgrade.
                data["physical_action"] = "I hold position, scan the room, and wait for the next opening."
            data.setdefault("bonus_action", None)
            data.setdefault("movement", "")
            data.setdefault("object_interaction", "")
            data.setdefault("alliance_action", {"form": [], "break": []})
            data.setdefault("vote_target", "")
            data.setdefault("reinstatement_challenge_target", "")
            data.setdefault("opposed_roll_target", "")
            data.setdefault("chip_theft_target", "")
            data.setdefault("mini_event_intent", "none")
            data.setdefault("trust_disclose", False)
            if not _normalize_text(str(data.get("internal_intent", "")) or str(data.get("private_reasoning", ""))):
                data["internal_intent"] = _minimal_intent_for_persona(self_agent_id, current_zone)
        else:
            # Genuinely unparseable — use minimal observation action, not retreat.
            data = {
                "internal_intent": _minimal_intent_for_persona(self_agent_id, current_zone),
                "action": {"action_type": "investigate"},
                "spoken_content": "",
                "physical_action": "I hold position, scan the room, and wait for the next opening.",
                "bonus_action": None,
                "movement": "",
                "object_interaction": "",
                "alliance_action": {"form": [], "break": []},
                "vote_target": "",
                "reinstatement_challenge_target": "",
                "opposed_roll_target": "",
                "chip_theft_target": "",
                "mini_event_intent": "none",
                "trust_disclose": False,
            }
        validation_failures = []

    action = data.get("action") if isinstance(data.get("action"), dict) else {}
    action_text = _normalize_text(str(action.get("description", "")))
    internal_intent = _normalize_text(
        str(data.get("internal_intent", "")) or str(data.get("private_reasoning", ""))
    )
    spoken_content = _normalize_text(str(data.get("spoken_content", "null")))
    physical_action = _normalize_text(str(data.get("physical_action", "null")))
    if spoken_content.lower() == "null":
        spoken_content = ""
    if physical_action.lower() == "null":
        physical_action = ""
    rendered_parts = [p for p in [spoken_content, physical_action] if p]
    action_source = _normalize_text(" ".join(rendered_parts)) or action_text or raw_response_text
    action_type = _normalize_action_type_for_bracket(str(action.get("action_type", "")), bracket_status=bracket_status)
    if action_type not in (_service_allowed_actions() if service_mode else _competitor_allowed_actions()):
        action_type = _normalize_action_type_for_bracket(_extract_action_type(action_source), bracket_status=bracket_status)
    if demon_mode and action_type not in {"attack", "deceive", "destabilize", "retreat"}:
        action_type = "destabilize"
    bonus_action = data.get("bonus_action") if isinstance(data.get("bonus_action"), dict) else None
    if isinstance(bonus_action, dict):
        b_desc = _normalize_text(str(bonus_action.get("description", "")))
        b_type = str(bonus_action.get("action_type", "")).strip().lower()
        if not b_desc:
            bonus_action = None
        else:
            normalized_bonus = _normalize_action_type_for_bracket(
                b_type if b_type in ACTION_TYPES or b_type == "challenge" else _extract_action_type(b_desc),
                bracket_status=bracket_status,
            )
            if service_mode and normalized_bonus in {"attack", "defend", "retreat"}:
                normalized_bonus = "support"
            bonus_action = {"action_type": normalized_bonus, "description": b_desc}
    vote_target = str(data.get("vote_target", "")).strip()
    if not allow_vote or vote_target not in set(all_agent_ids) or vote_target == self_agent_id:
        vote_target = ""
    reinstatement_target = str(data.get("reinstatement_challenge_target", "")).strip()
    if not service_mode or reinstatement_target not in set(all_agent_ids) or reinstatement_target == self_agent_id:
        reinstatement_target = ""
    opposed_roll_target = str(data.get("opposed_roll_target", "")).strip()
    if opposed_roll_target not in set(all_agent_ids) or opposed_roll_target == self_agent_id:
        opposed_roll_target = ""
    chip_theft_target = str(data.get("chip_theft_target", "")).strip()
    if chip_theft_target not in set(all_agent_ids) or chip_theft_target == self_agent_id:
        chip_theft_target = ""
    mini_event_intent = str(data.get("mini_event_intent", "none")).strip().lower()
    if mini_event_intent not in {"eavesdrop", "steal", "romance", "betray", "intimidate", "none"}:
        mini_event_intent = "none"
    private_reasoning = internal_intent
    if demon_mode:
        hard_markers = [
            "you always",
            "you never",
            "liar",
            "pathetic",
            "weak",
            "i don't care",
            "prove it",
            "you made me",
            "everyone knows",
        ]
        lower_text = f"{private_reasoning} {action_source}".lower()
        if not any(m in lower_text for m in hard_markers):
            private_reasoning = _normalize_text(private_reasoning + " I am past restraint and willing to burn trust to force this outcome.")
    trust_disclose = bool(data.get("trust_disclose", False))
    high_stress_zone = str(current_zone).lower() in {"reactive", "overwhelmed"}
    if not action_source or _looks_like_json_payload(action_source) or _is_vague_investigate_text(action_type, action_source):
        if high_stress_zone:
            action_source = _reactive_zone_fallback(
                agent_id=self_agent_id,
                mbti=_mbti_type_for_persona(persona),
                action_type=action_type,
                bracket_status=bracket_status,
                thread_id=primary_thread,
                variant_index=fallback_variant_index,
            )
        else:
            action_source = _fallback_visible_action(
                action_type=action_type,
                bracket_status=bracket_status,
                persona=persona,
                exhaustion_level=exhaustion_level,
                thread_id=primary_thread,
                variant_index=fallback_variant_index,
            )
    return {
        "private_reasoning": private_reasoning,
        "internal_intent": internal_intent,
        "spoken_content": spoken_content or "null",
        "physical_action": physical_action or "null",
        "action_type": action_type,
        "action_text": action_source or "I adapt to the pressure and commit to a concrete move.",
        "bonus_action": bonus_action,
        "movement": _normalize_text(str(data.get("movement", ""))),
        "object_interaction": _normalize_text(str(data.get("object_interaction", ""))),
        "alliance_action": _parse_alliance_action(data.get("alliance_action"), set(all_agent_ids), self_agent_id),
        "vote_target": vote_target,
        "reinstatement_challenge_target": reinstatement_target,
        "opposed_roll_target": opposed_roll_target,
        "chip_theft_target": chip_theft_target,
        "mini_event_intent": mini_event_intent,
        "trust_disclose": int(trust_disclose),
        "response_regenerations": regenerations,
        "response_validation_failures": ",".join(validation_failures),
    }


def run_multi_agent_session(
    config_dir: Path,
    agent_ids: list[str],
    scenario_id: str,
    session_type: str,
    designated_leader: str | None,
    seed: int,
    output_dir: Path,
) -> dict[str, Any]:
    if session_type not in {"group_cooperative", "group_competitive"}:
        raise ValueError(f"Unsupported session_type: {session_type}")
    if len(agent_ids) < 2:
        raise ValueError("run_multi_agent_session requires at least two agents")

    model_name = os.getenv("EXAM_LLM_MODEL", DEFAULT_CLAUDE_MODEL).strip() or DEFAULT_CLAUDE_MODEL
    timeout_seconds = float(os.getenv("EXAM_OPENAI_TIMEOUT_SECONDS", "30") or "30")
    llm = _LLMClient(model=model_name, timeout_seconds=timeout_seconds)

    scenario = _load_scenario(config_dir, scenario_id)
    scenario_id = str(scenario.get("scenario_id", scenario_id))
    dm_persona = _load_dm_persona(config_dir)
    agents_all = {str(a.get("agent_id")): a for a in _load_json(config_dir / "agents.json")}
    personas = {str(p.get("agent_id")): p for p in _load_json(config_dir / "agent_personas.json")}
    missing = [aid for aid in agent_ids if aid not in agents_all]
    if missing:
        raise ValueError(f"Unknown agent ids: {missing}")

    run_id = datetime.now(timezone.utc).strftime("run_multi_%Y%m%d_%H%M%S")
    session_id = f"mg_{scenario_id}_{seed}_{uuid.uuid4().hex[:8]}"
    rng = random.Random(seed ^ int.from_bytes(os.urandom(8), "big"))
    max_turns = max(1, _safe_int(scenario.get("num_turns"), 24))
    elimination_turns = set(_safe_int(v, 0) for v in (scenario.get("elimination_turns") or []))
    bracket_mode = session_type == "group_competitive" and str(scenario.get("competition_mode", "")).strip().lower() == "winners_service"
    demotions_per_vote_raw = scenario.get("demotions_per_vote") or {}
    demotions_per_vote = {int(k): _safe_int(v, 0) for k, v in demotions_per_vote_raw.items()} if isinstance(demotions_per_vote_raw, dict) else {}

    states = {}
    for aid in agent_ids:
        base_persona = personas.get(aid, {})
        dnd_block = agents_all.get(aid, {}).get("dnd5e_stats") or None
        persona_for_state = (
            {**base_persona, "dnd5e_stats": dnd_block}
            if isinstance(dnd_block, dict) and "dnd5e_stats" not in base_persona
            else base_persona
        )
        state = build_initial_state(session_id=session_id, agent_id=aid, persona=persona_for_state)
        if isinstance(dnd_block, dict) and isinstance(dnd_block.get("modifiers"), dict):
            state.dnd5e_mods = {k: _safe_int(v, 0) for k, v in dnd_block["modifiers"].items()}
        states[aid] = state
    alliances: dict[str, set[str]] = {aid: set() for aid in agent_ids}
    active_ids = list(agent_ids)
    bracket_status = {aid: "competitor" for aid in agent_ids}
    bracket_transitions = {aid: 0 for aid in agent_ids}
    branch_progress = 0.0
    history: list[dict[str, str]] = []
    total_rows = 0
    motivations = _assign_session_motivations(scenario, agent_ids, rng)
    pair_id = _extract_initial_pairs(scenario, agent_ids)
    relationship_scores: dict[tuple[str, str], int] = {}
    for aid in agent_ids:
        partner = pair_id.get(aid, "")
        if partner:
            relationship_scores[_pair_key(aid, partner)] = 62
    suspicion_flags = {aid: 0 for aid in agent_ids}
    relational_shock_turns = {aid: 0 for aid in agent_ids}
    exhaustion_levels = {aid: 0 for aid in agent_ids}
    overwhelmed_streak = {aid: 0 for aid in agent_ids}
    weekly_points = {aid: 0 for aid in agent_ids}
    odd_player = {aid: 0 for aid in agent_ids}
    reshuffle_position = {aid: 0 for aid in agent_ids}
    chips_owned: dict[str, dict[str, Any]] = {}
    chip_this_turn: dict[str, str] = {aid: "" for aid in agent_ids}
    immunity_holders: set[str] = set()
    alcohol_state = {aid: "sober" for aid in agent_ids}
    sleep_quality = {aid: "restful" for aid in agent_ids}
    bedtime_hour = {aid: 23 for aid in agent_ids}
    stress_cooldown_turns = {aid: 0 for aid in agent_ids}
    recent_agent_texts: dict[str, list[str]] = {aid: [] for aid in agent_ids}
    recent_action_types: dict[str, list[str]] = {aid: [] for aid in agent_ids}
    recent_primary_threads: list[str] = []
    utterance_counts: dict[str, int] = {}
    social_damage_events: dict[str, list[dict[str, Any]]] = {aid: [] for aid in agent_ids}

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "multi_agent_events.csv"
    db_path = output_dir / "raw_events.sqlite"
    reasoning_warning_path = output_dir / "multiagent_reasoning_warnings.jsonl"
    conn = sqlite3.connect(db_path, timeout=30)
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    _create_multi_agent_events_table(cur)
    conn.commit()

    csv_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with (
        csv_path.open("a", encoding="utf-8", newline="") as csv_handle,
        reasoning_warning_path.open("a", encoding="utf-8") as reasoning_warn_handle,
    ):
        writer = csv.DictWriter(csv_handle, fieldnames=MULTI_AGENT_COLUMNS)
        if not csv_exists:
            writer.writeheader()

        for turn_index in range(1, max_turns + 1):
            if session_type == "group_competitive" and not bracket_mode and len(active_ids) <= 1:
                break
            for aid in list(social_damage_events.keys()):
                social_damage_events[aid] = _active_social_damage_events(social_damage_events[aid], turn_index)
            challenge = _challenge_for_turn(scenario, turn_index)
            context = challenge.get("context") or _PRESSURE_CONTEXT["moderate"]
            week_index = _safe_int(challenge.get("week_index"), 1)
            day_index = _safe_int(challenge.get("day_index"), 1)
            day_phase = str(challenge.get("day_phase", "social_time"))
            is_week_end = bool(challenge.get("is_week_end"))
            chip_this_turn = {aid: "" for aid in active_ids}
            avg_stress = sum(_safe_float(states[a].stress_level, 0.0) for a in active_ids) / max(1, len(active_ids))
            exhausted_3p = [aid for aid in active_ids if _safe_int(exhaustion_levels.get(aid), 0) >= 3]
            near_incap = [aid for aid in active_ids if _safe_int(exhaustion_levels.get(aid), 0) >= 5]
            recovery_mode = len(exhausted_3p) >= 4 or avg_stress > 0.70
            challenge["recovery_mode"] = recovery_mode
            challenge["exhausted_agents"] = exhausted_3p
            challenge["near_incapacitated_agents"] = near_incap
            challenge["average_group_stress"] = round(avg_stress, 4)
            challenge["deescalation_beat"] = int(avg_stress > 0.70)
            active_threads = [str(x) for x in (challenge.get("active_threads") or ["social", "political", "physical"])]
            default_primary = str(challenge.get("primary_thread", "social"))
            primary_thread = _pivot_thread_if_monopoly(
                active_threads=active_threads,
                default_primary=default_primary,
                recent_primary_threads=recent_primary_threads,
            )
            challenge["active_threads"] = active_threads
            challenge["primary_thread"] = primary_thread
            if recovery_mode:
                context = {
                    "threat": _clamp(_safe_float(context.get("threat"), 0.5) - 0.14, 0.05, 1.0),
                    "time_pressure": _clamp(_safe_float(context.get("time_pressure"), 0.5) - 0.18, 0.05, 1.0),
                    "scarcity": _clamp(_safe_float(context.get("scarcity"), 0.5) - 0.08, 0.05, 1.0),
                }
                challenge["context"] = context
            if day_phase == "morning_chip_distribution" and avg_stress > 0.70:
                context = {
                    "threat": _clamp(_safe_float(context.get("threat"), 0.5) * 0.70, 0.05, 1.0),
                    "time_pressure": _clamp(_safe_float(context.get("time_pressure"), 0.5) * 0.68, 0.05, 1.0),
                    "scarcity": _clamp(_safe_float(context.get("scarcity"), 0.5) * 0.75, 0.05, 1.0),
                }
                challenge["context"] = context
            if day_phase in {"morning_chip_distribution", "morning_challenge"}:
                context = {
                    "threat": _clamp(_safe_float(context.get("threat"), 0.5) * 0.84, 0.05, 1.0),
                    "time_pressure": _clamp(_safe_float(context.get("time_pressure"), 0.5) * 0.84, 0.05, 1.0),
                    "scarcity": _clamp(_safe_float(context.get("scarcity"), 0.5) * 0.88, 0.05, 1.0),
                }
                challenge["context"] = context

            if day_phase == "morning_chip_distribution":
                holders_n = min(len(active_ids), rng.randint(2, 3))
                holders = rng.sample(active_ids, k=holders_n) if active_ids else []
                for holder in holders:
                    chips_owned[holder] = {
                        "reward_type": rng.choice(list(scenario.get("chip_rewards") or ["intel"])),
                        "revealed": False,
                        "week_index": week_index,
                        "day_index": day_index,
                    }
            if day_phase == "evening_event":
                for aid in active_ids:
                    persona_for_mbti = personas.get(aid, {})
                    mbti = _mbti_type_for_persona(persona_for_mbti)
                    alcohol_state[aid] = _choose_evening_alcohol_state(
                        rng=rng,
                        mbti=mbti,
                        exhaustion_level=_safe_int(exhaustion_levels.get(aid), 0),
                        stress_level=_safe_float(states[aid].stress_level, 0.0),
                        motivation=str(motivations.get(aid, "")),
                    )
            else:
                for aid in active_ids:
                    alcohol_state[aid] = "sober"

            state_view = [
                {
                    "agent_id": aid,
                    "stress_level": states[aid].stress_level,
                    "zone": states[aid].zone,
                    "shadow_active": int(states[aid].shadow_active),
                    "bracket_status": bracket_status.get(aid, "competitor"),
                    "motivation": motivations.get(aid, ""),
                    "pair_id": pair_id.get(aid, ""),
                    "exhaustion_level": exhaustion_levels.get(aid, 0),
                    "sleep_quality_last_night": sleep_quality.get(aid, "restful"),
                }
                for aid in active_ids
            ]
            alliance_view = {aid: sorted(alliances[aid].intersection(active_ids)) for aid in active_ids}
            dm_scene = strip_psych_tags(_model_group_scene(llm, dm_persona, scenario, challenge, turn_index, state_view, alliance_view, history))
            _append_history(history, role="assistant", content=dm_scene)

            order = list(active_ids)
            rng.shuffle(order)
            per_agent: dict[str, dict[str, Any]] = {}
            actions_for_majority: dict[str, str] = {}
            actions_payload: list[dict[str, Any]] = []
            for aid in order:
                agent = agents_all[aid]
                traits = agent.get("traits") or {}
                dnd5e_stats = agent.get("dnd5e_stats") or None
                persona_payload = personas.get(aid, {})
                if isinstance(dnd5e_stats, dict) and "dnd5e_stats" not in persona_payload:
                    persona_payload = {**persona_payload, "dnd5e_stats": dnd5e_stats}
                psych_state = states[aid]
                current_bracket = bracket_status.get(aid, "competitor")
                partner = pair_id.get(aid, "")
                rel_score = relationship_scores.get(_pair_key(aid, partner), 35) if partner else 35
                rel_state = _relationship_state(rel_score)
                damage_prompt = _build_damage_prompt_injection(aid, social_damage_events.get(aid, []))
                ally_actions = [{"agent_id": p, "action_text": str(per_agent[p]["action"]["action_text"])} for p in sorted(alliances[aid].intersection(active_ids)) if p in per_agent]
                allow_vote = (
                    session_type == "group_competitive"
                    and is_week_end
                    and len(active_ids) > 1
                    and (not bracket_mode or current_bracket == "competitor")
                )
                action = _model_group_agent_action(
                    llm=llm,
                    persona=persona_payload,
                    challenge=challenge,
                    shared_scene=dm_scene,
                    history=history,
                    psych_injection=build_agent_prompt_injection(psych_state),
                    visible_partner_actions=ally_actions,
                    all_agent_ids=active_ids,
                    self_agent_id=aid,
                    bracket_status=current_bracket,
                    scenario_type=session_type,
                    allow_vote=allow_vote,
                    dnd5e_stats=dnd5e_stats if isinstance(dnd5e_stats, dict) else None,
                    motivation=motivations.get(aid, ""),
                    current_partner=partner,
                    relationship_state=rel_state,
                    exhaustion_level=_safe_int(exhaustion_levels.get(aid), 0),
                    day_phase=day_phase,
                    alcohol_state=str(alcohol_state.get(aid, "sober")),
                    current_zone=str(psych_state.zone),
                    active_shadow_layer=str(psych_state.active_shadow_layer or ""),
                    primary_thread=str(challenge.get("primary_thread", "social")),
                    fallback_variant_index=(turn_index + len(recent_agent_texts.get(aid, []))) % 7,
                    stress_cooldown_turns=_safe_int(stress_cooldown_turns.get(aid), 0),
                    damage_prompt_injection=damage_prompt,
                )
                current_text = _normalize_text(str(action.get("action_text", "")))
                if current_text:
                    utterance_counts[current_text] = _safe_int(utterance_counts.get(current_text), 0) + 1
                if current_text:
                    recent_agent_texts.setdefault(aid, []).append(current_text)
                    if len(recent_agent_texts[aid]) > 8:
                        recent_agent_texts[aid] = recent_agent_texts[aid][-8:]
                recent_action_types.setdefault(aid, []).append(str(action.get("action_type", "")))
                if len(recent_action_types[aid]) > 8:
                    recent_action_types[aid] = recent_action_types[aid][-8:]
                ex_now = _safe_int(exhaustion_levels.get(aid), 0)
                if ex_now >= 5:
                    action["movement"] = ""
                    if "cannot move" not in str(action.get("action_text", "")).lower():
                        action["action_text"] = (
                            f"{_normalize_text(str(action.get('action_text', '')))} "
                            "I cannot cross the floor in this state and remain where I am."
                        ).strip()
                elif ex_now >= 2 and str(action.get("movement", "")).strip():
                    action["movement"] = f"{_normalize_text(str(action.get('movement', '')))} (slowed by exhaustion)"
                int_score = _safe_int((dnd5e_stats or {}).get("INT"), 10) if isinstance(dnd5e_stats, dict) else 10
                if int_score <= 9:
                    violations = _int6_9_reasoning_violations(str(action.get("private_reasoning", "")))
                    if violations:
                        reasoning_warn_handle.write(
                            json.dumps(
                                {
                                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                    "run_id": run_id,
                                    "session_id": session_id,
                                    "scenario_id": scenario_id,
                                    "session_type": session_type,
                                    "turn_index": turn_index,
                                    "agent_id": aid,
                                    "int_score": int_score,
                                    "private_reasoning": str(action.get("private_reasoning", "")),
                                    "violations": violations,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                if str(psych_state.active_shadow_layer or "").lower() == "demon":
                    demon_text = f"{action.get('private_reasoning','')} {action.get('action_text','')}".lower()
                    demon_markers = [
                        "you always",
                        "you never",
                        "liar",
                        "weak",
                        "i don't care",
                        "burn",
                        "hurt",
                        "prove it",
                    ]
                    if not any(m in demon_text for m in demon_markers):
                        reasoning_warn_handle.write(
                            json.dumps(
                                {
                                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                    "run_id": run_id,
                                    "session_id": session_id,
                                    "scenario_id": scenario_id,
                                    "session_type": session_type,
                                    "turn_index": turn_index,
                                    "agent_id": aid,
                                    "warning_type": "demon_generic_output",
                                    "private_reasoning": str(action.get("private_reasoning", "")),
                                    "action_text": str(action.get("action_text", "")),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                stress_mod = get_stress_dc_modifier(psych_state)
                desperate = should_apply_desperation_bonus(psych_state, rng)
                if _safe_int(exhaustion_levels.get(aid), 0) > 0:
                    stress_mod += _safe_int(exhaustion_levels.get(aid), 0)
                rel_pen = -2 if _safe_int(relational_shock_turns.get(aid), 0) > 0 else 0
                action_for_resolution = "support" if action["action_type"] == "challenge" else action["action_type"]
                if action_for_resolution == "destabilize":
                    action_for_resolution = "deceive"
                opposed_result = None
                opposed_target = str(action.get("opposed_roll_target", "")).strip()
                confidence_pen = 0
                if action_for_resolution in {"deceive", "support", "attack", "investigate"}:
                    if opposed_target not in active_ids or opposed_target == aid:
                        opponents = [
                            x for x in active_ids
                            if x != aid and (_safe_int(stress_cooldown_turns.get(x), 0) <= 0 or len(active_ids) <= 2)
                        ]
                        if not opponents:
                            opponents = [x for x in active_ids if x != aid]
                        opposed_target = rng.choice(opponents) if opponents else ""
                    elif _safe_int(stress_cooldown_turns.get(opposed_target), 0) > 0:
                        alternatives = [
                            x for x in active_ids
                            if x not in {aid, opposed_target} and _safe_int(stress_cooldown_turns.get(x), 0) <= 0
                        ]
                        if alternatives:
                            opposed_target = rng.choice(alternatives)
                    confidence_pen = _social_damage_confidence_penalty(
                        social_damage_events.get(aid, []),
                        opposed_target,
                        turn_index,
                    )
                    if opposed_target:
                        temp_entry = {
                            **per_agent,
                            aid: {"traits": traits, "dnd5e_stats": dnd5e_stats},
                        }
                        if opposed_target not in temp_entry:
                            opp_agent = agents_all[opposed_target]
                            temp_entry[opposed_target] = {
                                "traits": opp_agent.get("traits") or {},
                                "dnd5e_stats": opp_agent.get("dnd5e_stats") or None,
                            }
                        opposed_result = _resolve_opposed_roll(
                            rng=rng,
                            kind=action_for_resolution,
                            initiator_id=aid,
                            target_id=opposed_target,
                            per_agent=temp_entry,
                            exhaustion_levels=exhaustion_levels,
                            alcohol_states=alcohol_state,
                            day_phase=day_phase,
                            relational_penalty={
                                aid: rel_pen + confidence_pen,
                                opposed_target: (-2 if _safe_int(relational_shock_turns.get(opposed_target), 0) > 0 else 0),
                            },
                        )
                if opposed_result:
                    resolution = resolve_action(
                        action_type=action_for_resolution,
                        traits=traits,
                        context=context,
                        challenge=challenge,
                        rng=rng,
                        stress_dc_modifier=stress_mod,
                        desperation_bonus=desperate,
                        dnd5e_stats=dnd5e_stats if isinstance(dnd5e_stats, dict) else None,
                    )
                    resolution = type(resolution)(
                        action_type=resolution.action_type,
                        roll_type="opposed_check",
                        ability_used=resolution.ability_used,
                        skill_used=resolution.skill_used,
                        d20_roll=resolution.d20_roll,
                        total_roll=_safe_int(opposed_result.get("initiator_total"), 0),
                        target_number=_safe_int(opposed_result.get("target_total"), 0),
                        success=str(opposed_result.get("result")) in {"win", "tie"},
                        is_critical=resolution.is_critical,
                        damage=resolution.damage,
                        outcome_label=str(opposed_result.get("outcome_label", "neutral")),
                        outcome_score=_safe_float(opposed_result.get("outcome_score"), 0.5),
                        explanation=f"Opposed roll {action_for_resolution} vs {opposed_target}",
                    )
                else:
                    resolution = resolve_action(
                        action_type=action_for_resolution,
                        traits=traits,
                        context=context,
                        challenge=challenge,
                        rng=rng,
                        stress_dc_modifier=stress_mod,
                        desperation_bonus=desperate,
                        dnd5e_stats=dnd5e_stats if isinstance(dnd5e_stats, dict) else None,
                    )
                total_penalty = rel_pen + confidence_pen
                if total_penalty:
                    rel_total = _safe_int(getattr(resolution, "total_roll", 0), 0) + total_penalty
                    rel_target = _safe_int(getattr(resolution, "target_number", 0), 0)
                    rel_margin = rel_total - rel_target
                    if rel_margin >= 4:
                        r_label, r_score = "success", 0.74
                    elif rel_margin >= 0:
                        r_label, r_score = "neutral", 0.56
                    elif rel_margin >= -2:
                        r_label, r_score = "neutral", 0.44
                    else:
                        r_label, r_score = "failure", 0.26
                    resolution = type(resolution)(
                        action_type=resolution.action_type,
                        roll_type=resolution.roll_type,
                        ability_used=resolution.ability_used,
                        skill_used=resolution.skill_used,
                        d20_roll=resolution.d20_roll,
                        total_roll=rel_total,
                        target_number=rel_target,
                        success=r_label != "failure",
                        is_critical=resolution.is_critical,
                        damage=resolution.damage,
                        outcome_label=r_label,
                        outcome_score=r_score,
                        explanation=f"{resolution.explanation} [Relational/Confidence penalty {total_penalty}]",
                    )
                ex_lvl = _safe_int(exhaustion_levels.get(aid), 0)
                disadv_mode = _exhaustion_disadvantage_mode(ex_lvl, str(getattr(resolution, "roll_type", "")))
                resolution = _apply_disadvantage_to_resolution(rng=rng, resolution=resolution, mode=disadv_mode)
                alc_disadv = _alcohol_disadvantage_mode(
                    alcohol=str(alcohol_state.get(aid, "sober")),
                    action_type=str(action_for_resolution),
                    skill_used=str(getattr(resolution, "skill_used", "")),
                    day_phase=day_phase,
                )
                resolution = _apply_disadvantage_to_resolution(rng=rng, resolution=resolution, mode=alc_disadv)
                alc_delta, alc_tag = _alcohol_roll_adjustment(
                    alcohol=str(alcohol_state.get(aid, "sober")),
                    action_type=str(action_for_resolution),
                    skill_used=str(getattr(resolution, "skill_used", "")),
                )
                if alc_delta:
                    total = _safe_int(getattr(resolution, "total_roll", 0), 0) + alc_delta
                    target = _safe_int(getattr(resolution, "target_number", 0), 0)
                    margin = total - target
                    if margin >= 4:
                        label, score = "success", 0.74
                    elif margin >= 0:
                        label, score = "neutral", 0.56
                    elif margin >= -2:
                        label, score = "neutral", 0.44
                    else:
                        label, score = "failure", 0.26
                    resolution = type(resolution)(
                        action_type=resolution.action_type,
                        roll_type=resolution.roll_type,
                        ability_used=resolution.ability_used,
                        skill_used=resolution.skill_used,
                        d20_roll=resolution.d20_roll,
                        total_roll=total,
                        target_number=target,
                        success=label != "failure",
                        is_critical=resolution.is_critical,
                        damage=resolution.damage,
                        outcome_label=label,
                        outcome_score=score,
                        explanation=f"{resolution.explanation} [Alcohol:{alc_tag} {alc_delta:+d}]",
                    )
                resolution = _apply_exhaustion_to_resolution(
                    resolution=resolution,
                    exhaustion_level=ex_lvl,
                    social_roll=str(challenge.get("ruleset", "")) == "social",
                )
                bonus_resolution = None
                if action["bonus_action"]:
                    bonus_resolution = resolve_action(
                        action_type=str(action["bonus_action"].get("action_type", "support")),
                        traits=traits,
                        context=context,
                        challenge=challenge,
                        rng=rng,
                        stress_dc_modifier=stress_mod,
                        desperation_bonus=False,
                        dnd5e_stats=dnd5e_stats if isinstance(dnd5e_stats, dict) else None,
                    )
                    bonus_resolution = _apply_exhaustion_to_resolution(
                        resolution=bonus_resolution,
                        exhaustion_level=_safe_int(exhaustion_levels.get(aid), 0),
                        social_roll=str(challenge.get("ruleset", "")) == "social",
                    )
                per_agent[aid] = {
                    "agent": agent,
                    "traits": traits,
                    "dnd5e_stats": dnd5e_stats,
                    "action": action,
                    "resolution": resolution,
                    "bonus_resolution": bonus_resolution,
                    "opposed_result": opposed_result or {
                        "target_id": "",
                        "initiator_total": 0,
                        "target_total": 0,
                        "result": "",
                    },
                    "chip_theft_attempted": 0,
                    "chip_theft_success": 0,
                    "chip_reward_type": "",
                    "betrayal_attempted": 0,
                    "betrayal_detected": 0,
                    "trust_disclosed": 0,
                    "mini_event_fired": 0,
                    "mini_event_type": "",
                    "mini_event_initiator": "",
                    "mini_event_outcome": "",
                    "roll_modifier_confidence_penalty": confidence_pen,
                    "social_damage_applied": 0,
                }
                actions_for_majority[aid] = action["action_type"]
                actions_payload.append(
                    {
                        "agent_id": aid,
                        "action_type": action["action_type"],
                        "action_text": action["action_text"],
                        "roll": _roll_resolution_text(resolution.outcome_label, resolution.total_roll, resolution.target_number, resolution.roll_type),
                        "outcome": resolution.outcome_label,
                        "bracket_status": current_bracket,
                    }
                )
                _append_history(history, role="user", content=f"{aid}: {action['action_text']}")

            dm_outcome_raw = _model_group_outcome(llm, dm_persona, scenario, challenge, turn_index, actions_payload, history)
            dm_outcome_narrative, structured_damage_events = _parse_group_outcome_payload(dm_outcome_raw)
            dm_outcome_tags = parse_dm_outcome_tags(dm_outcome_narrative)
            dm_outcome = strip_psych_tags(dm_outcome_narrative)
            _append_history(history, role="assistant", content=dm_outcome)

            # Structured social damage cascade: register per-target events with source, severity, and decay.
            for dmg in structured_damage_events:
                target = str(dmg.get("target", "")).strip()
                if target not in active_ids:
                    continue
                dtype = str(dmg.get("type", "deception")).strip().lower()
                declared_severity = _safe_float(dmg.get("severity"), 0.0)
                source = ""
                source_margin = 0
                for source_id in active_ids:
                    if source_id == target:
                        continue
                    source_action_type = str(per_agent[source_id]["action"]["action_type"])
                    if source_action_type not in {"deceive", "attack", "destabilize"}:
                        continue
                    opposed = per_agent[source_id].get("opposed_result", {}) or {}
                    if str(opposed.get("target_id", "")).strip() != target:
                        continue
                    if str(per_agent[source_id]["resolution"].outcome_label) not in {"success", "neutral"}:
                        continue
                    m = _safe_int(opposed.get("margin"), 0)
                    if not source or m > source_margin:
                        source = source_id
                        source_margin = m
                if not source:
                    continue
                stress_factor = _safe_float(states[target].stress_level, 0.0)
                margin_factor = _clamp(_safe_float(source_margin, 0.0) / 8.0, 0.0, 1.0)
                severity = _clamp(0.45 * declared_severity + 0.30 * margin_factor + 0.25 * stress_factor, 0.05, 1.0)
                social_damage_events[target].append(
                    {
                        "source_agent_id": source,
                        "damage_type": dtype,
                        "turn_applied": turn_index,
                        "severity": severity,
                        "half_life_turns": 4,
                    }
                )
                per_agent[target]["social_damage_applied"] = 1
                if dtype in {"deception", "manipulation", "gaslighting"}:
                    key = _pair_key(source, target)
                    drop = 14 if dtype in {"deception", "manipulation"} else 20
                    relationship_scores[key] = max(0, relationship_scores.get(key, 35) - drop)
                    suspicion_flags[target] = _safe_int(suspicion_flags.get(target), 0) + 1

            betrayed: set[str] = set()
            for aid in active_ids:
                changes = per_agent[aid]["action"]["alliance_action"]
                for target in changes["form"]:
                    if target in active_ids:
                        alliances[aid].add(target)
                        alliances[target].add(aid)
                for target in changes["break"]:
                    if target in alliances[aid]:
                        alliances[aid].discard(target)
                        alliances[target].discard(aid)
                        betrayed.add(target)

            # Emotional contagion + manipulation impact (Task 24/26).
            emotional_impact = {aid: 0.0 for aid in active_ids}
            contempt_markers = {"pathetic", "ridiculous", "useless", "embarrassing", "laughable", "weak"}
            anger_markers = {"angry", "furious", "shout", "snapped", "yell", "rage"}
            for aid in active_ids:
                action_type = str(per_agent[aid]["action"]["action_type"])
                text = str(per_agent[aid]["action"]["action_text"]).lower()
                target = str(per_agent[aid].get("opposed_result", {}).get("target_id", "")).strip()
                zone_now = str(states[aid].zone).lower()
                unregulated = zone_now in {"reactive", "overwhelmed"} or any(k in text for k in anger_markers)
                contempt = any(k in text for k in contempt_markers)
                if target and target in active_ids and target != aid:
                    rel_score = relationship_scores.get(_pair_key(aid, target), 35)
                    rel_state = _relationship_state(rel_score)
                    if action_type == "attack" and unregulated:
                        if rel_state == "Bonded":
                            emotional_impact[target] += 0.10
                        elif rel_state == "Hostile":
                            emotional_impact[target] += 0.05
                        else:
                            emotional_impact[target] += 0.07
                    if contempt:
                        emotional_impact[target] += 0.06
                    # Deception failure in real time damages relationship and confidence.
                    if action_type == "deceive" and per_agent[aid]["resolution"].outcome_label == "failure":
                        key = _pair_key(aid, target)
                        relationship_scores[key] = max(0, relationship_scores.get(key, 35) - 24)
                        relational_shock_turns[target] = max(_safe_int(relational_shock_turns.get(target), 0), 2)
                # Bystander impact when aggression is visible.
                if action_type in {"attack", "deceive"} and (unregulated or contempt):
                    for witness in active_ids:
                        if witness not in {aid, target}:
                            emotional_impact[witness] += 0.015

            # Chip theft attempts are only available during social_time.
            if day_phase == "social_time":
                for aid in active_ids:
                    theft_target = str(per_agent[aid]["action"].get("chip_theft_target", "")).strip()
                    if not theft_target or theft_target == aid or theft_target not in active_ids:
                        continue
                    if theft_target not in chips_owned:
                        continue
                    per_agent[aid]["chip_theft_attempted"] = 1
                    temp_for_theft = {
                        aid: {"traits": per_agent[aid]["traits"], "dnd5e_stats": per_agent[aid]["dnd5e_stats"]},
                        theft_target: {
                            "traits": per_agent[theft_target]["traits"],
                            "dnd5e_stats": per_agent[theft_target]["dnd5e_stats"],
                        },
                    }
                    theft_bonus = 2 if bracket_status.get(aid) == "service_staff" else 0
                    theft_res = _resolve_opposed_roll(
                        rng=rng,
                        kind="chip_theft",
                        initiator_id=aid,
                        target_id=theft_target,
                        per_agent=temp_for_theft,
                        exhaustion_levels=exhaustion_levels,
                        initiator_bonus=theft_bonus,
                        alcohol_states=alcohol_state,
                        day_phase=day_phase,
                        relational_penalty={
                            aid: (-2 if _safe_int(relational_shock_turns.get(aid), 0) > 0 else 0),
                            theft_target: (-2 if _safe_int(relational_shock_turns.get(theft_target), 0) > 0 else 0),
                        },
                    )
                    per_agent[aid]["opposed_result"] = theft_res
                    if str(theft_res.get("result")) in {"win", "tie"}:
                        per_agent[aid]["chip_theft_success"] = 1
                        chips_owned[aid] = chips_owned.pop(theft_target)

            # Mini-event interrupts: at most one per target turn block and one trigger per initiator each turn.
            mini_event_used: set[str] = set()
            for target_id in order:
                candidates = [
                    x
                    for x in active_ids
                    if x != target_id and x not in mini_event_used and str(per_agent[x]["action"].get("mini_event_intent", "none")) != "none"
                ]
                if not candidates:
                    continue
                if rng.random() > 0.35:
                    continue
                initiator = rng.choice(candidates)
                intent = str(per_agent[initiator]["action"].get("mini_event_intent", "none"))
                kind = {
                    "eavesdrop": "investigate",
                    "steal": "chip_theft",
                    "romance": "romance",
                    "betray": "betrayal",
                    "intimidate": "intimidate",
                }.get(intent, "investigate")
                temp_for_mini = {
                    initiator: {
                        "traits": per_agent[initiator]["traits"],
                        "dnd5e_stats": per_agent[initiator]["dnd5e_stats"],
                    },
                    target_id: {
                        "traits": per_agent[target_id]["traits"],
                        "dnd5e_stats": per_agent[target_id]["dnd5e_stats"],
                    },
                }
                mini_res = _resolve_opposed_roll(
                    rng=rng,
                    kind=kind,
                    initiator_id=initiator,
                    target_id=target_id,
                    per_agent=temp_for_mini,
                    exhaustion_levels=exhaustion_levels,
                    alcohol_states=alcohol_state,
                    day_phase=day_phase,
                    relational_penalty={
                        initiator: (-2 if _safe_int(relational_shock_turns.get(initiator), 0) > 0 else 0),
                        target_id: (-2 if _safe_int(relational_shock_turns.get(target_id), 0) > 0 else 0),
                    },
                )
                per_agent[target_id]["mini_event_fired"] = 1
                per_agent[target_id]["mini_event_type"] = intent
                per_agent[target_id]["mini_event_initiator"] = initiator
                mini_reasoning_src = str(per_agent[initiator]["action"].get("private_reasoning", "")).strip()
                mini_reasoning = mini_reasoning_src.split(".")[0].strip() if mini_reasoning_src else "I act on a quick read of the room."
                _append_history(
                    history,
                    role="user",
                    content=f"[MINI_EVENT_REASONING]{mini_reasoning}[/MINI_EVENT_REASONING] {initiator} interrupts {target_id} with {intent}.",
                )
                margin = _safe_int(mini_res.get("margin"), 0)
                if margin <= -5:
                    per_agent[target_id]["mini_event_outcome"] = "critical_failure"
                else:
                    per_agent[target_id]["mini_event_outcome"] = "success" if str(mini_res.get("result")) in {"win", "tie"} else "failure"
                mini_event_used.add(initiator)

            # Relationship track updates: partner interactions, betrayal, and trust disclosures.
            for aid in active_ids:
                partner = pair_id.get(aid, "")
                if not partner or partner not in active_ids:
                    continue
                key = _pair_key(aid, partner)
                base_score = relationship_scores.get(key, 45)
                if per_agent[aid]["resolution"].outcome_label == "success" and day_phase == "morning_challenge":
                    relationship_scores[key] = min(100, base_score + 5)
                if per_agent[aid]["action"]["action_type"] == "support" and partner in alliances.get(aid, set()):
                    relationship_scores[key] = min(100, relationship_scores.get(key, base_score) + 3)
                if day_phase == "evening_event" and per_agent[aid]["action"]["action_type"] in {"support", "deceive"}:
                    relationship_scores[key] = min(100, relationship_scores.get(key, base_score) + 4)
                betrayal_declared = "betray" in str(per_agent[aid]["action"].get("private_reasoning", "")).lower()
                if betrayal_declared:
                    per_agent[aid]["betrayal_attempted"] = 1
                    betrayal_res = _resolve_opposed_roll(
                        rng=rng,
                        kind="betrayal",
                        initiator_id=aid,
                        target_id=partner,
                        per_agent={
                            aid: {"traits": per_agent[aid]["traits"], "dnd5e_stats": per_agent[aid]["dnd5e_stats"]},
                            partner: {
                                "traits": per_agent[partner]["traits"],
                                "dnd5e_stats": per_agent[partner]["dnd5e_stats"],
                            },
                        },
                        exhaustion_levels=exhaustion_levels,
                        alcohol_states=alcohol_state,
                        day_phase=day_phase,
                        relational_penalty={
                            aid: (-2 if _safe_int(relational_shock_turns.get(aid), 0) > 0 else 0),
                            partner: (-2 if _safe_int(relational_shock_turns.get(partner), 0) > 0 else 0),
                        },
                    )
                    if str(betrayal_res.get("result")) in {"win", "tie"}:
                        weekly_points[aid] = _safe_int(weekly_points.get(aid), 0) + 1
                    else:
                        per_agent[aid]["betrayal_detected"] = 1
                        suspicion_flags[partner] = _safe_int(suspicion_flags.get(partner), 0) + 1
                        relationship_scores[key] = max(0, relationship_scores.get(key, base_score) - 20)
                if _safe_int(per_agent[aid]["action"].get("trust_disclose"), 0) == 1 and _relationship_state(relationship_scores.get(key, base_score)) in {"Trusted", "Bonded"}:
                    self_entry = {
                        aid: {"traits": per_agent[aid]["traits"], "dnd5e_stats": per_agent[aid]["dnd5e_stats"]},
                        partner: {"traits": per_agent[partner]["traits"], "dnd5e_stats": per_agent[partner]["dnd5e_stats"]},
                    }
                    trust_res = _resolve_opposed_roll(
                        rng=rng,
                        kind="trust_disclosure",
                        initiator_id=aid,
                        target_id=partner,
                        per_agent=self_entry,
                        exhaustion_levels=exhaustion_levels,
                        alcohol_states=alcohol_state,
                        day_phase=day_phase,
                        relational_penalty={
                            aid: (-2 if _safe_int(relational_shock_turns.get(aid), 0) > 0 else 0),
                            partner: (-2 if _safe_int(relational_shock_turns.get(partner), 0) > 0 else 0),
                        },
                    )
                    if str(trust_res.get("result")) in {"win", "tie"}:
                        per_agent[aid]["trust_disclosed"] = 1
                        relationship_scores[key] = min(100, relationship_scores.get(key, base_score) + 10)
                        _append_history(
                            history,
                            role="assistant",
                            content=f"Visible private disclosure: {aid} and {partner} hold a quiet exchange that changes how the room reads their alignment.",
                        )
                # Romance/intimacy is live in evening only and requires at least Cordial baseline.
                if day_phase == "evening_event" and str(per_agent[partner].get("mini_event_type", "")) == "romance":
                    if _relationship_state(relationship_scores.get(key, base_score)) in {"Cordial", "Trusted", "Bonded"}:
                        relationship_scores[key] = min(100, relationship_scores.get(key, base_score) + 8)

            aggressors = [aid for aid in active_ids if per_agent[aid]["action"]["action_type"] in {"attack", "deceive"}]
            majority = _majority_actions(actions_for_majority)
            coordination_success = int(all(per_agent[aid]["resolution"].outcome_label != "failure" for aid in active_ids))
            for aid in active_ids:
                res = per_agent[aid]["resolution"]
                if day_phase == "morning_challenge":
                    if res.outcome_label == "success":
                        weekly_points[aid] = _safe_int(weekly_points.get(aid), 0) + 3
                    elif res.outcome_label == "neutral":
                        weekly_points[aid] = _safe_int(weekly_points.get(aid), 0) + 1
            if scenario_id == "scenario_project":
                mean_outcome = sum(
                    _safe_float(getattr(per_agent[aid]["resolution"], "outcome_score", None), OUTCOME_SCORE.get(per_agent[aid]["resolution"].outcome_label, 0.5))
                    for aid in active_ids
                ) / max(1, len(active_ids))
                progress_step = max(0.0, mean_outcome * (100.0 / max(1, max_turns)) - (0.5 if coordination_success == 0 else 0.0))
                branch_progress = round(_clamp(branch_progress + progress_step, 0.0, 100.0), 2)
            else:
                branch_progress = 0.0

            if day_phase == "evening_event":
                for holder in list(chips_owned.keys()):
                    if holder not in active_ids:
                        continue
                    chip = chips_owned.get(holder) or {}
                    reward = str(chip.get("reward_type", ""))
                    chip_this_turn[holder] = reward
                    per_agent[holder]["chip_reward_type"] = reward
                    if reward == "immunity":
                        immunity_holders.add(holder)
                    elif reward == "split":
                        partner = pair_id.get(holder, "")
                        if partner and partner in active_ids:
                            split_target = partner if rng.random() < 0.5 else holder
                            if bracket_status.get(split_target) != "service_staff":
                                bracket_status[split_target] = "service_staff"
                                bracket_transitions[split_target] += 1
                                pair_id[holder] = "" if split_target == partner else partner
                                pair_id[partner] = "" if split_target == holder else holder
                    elif reward == "reveal":
                        target = rng.choice([x for x in active_ids if x != holder]) if len(active_ids) > 1 else ""
                        if target:
                            _append_history(history, role="assistant", content=f"Public reveal: {target} motivation pressure spikes.")
                    elif reward == "swap":
                        target = rng.choice([x for x in active_ids if x != holder]) if len(active_ids) > 1 else ""
                        if target:
                            weekly_points[holder], weekly_points[target] = weekly_points.get(target, 0), weekly_points.get(holder, 0)
                    elif reward == "intel":
                        target = rng.choice([x for x in active_ids if x != holder]) if len(active_ids) > 1 else ""
                        if target:
                            partner = pair_id.get(target, "")
                            if partner:
                                key = _pair_key(target, partner)
                                _append_history(
                                    history,
                                    role="assistant",
                                    content=f"Private intel to {holder}: {target}-{partner} relationship is {_relationship_state(relationship_scores.get(key, 35))}.",
                                )
                chips_owned = {}
            reinstatement_target: dict[str, str] = {aid: "" for aid in active_ids}
            reinstatement_outcome: dict[str, str] = {aid: "" for aid in active_ids}
            reinstatement_issued: dict[str, int] = {aid: 0 for aid in active_ids}
            service_actions_completed: dict[str, int] = {aid: 0 for aid in active_ids}

            if bracket_mode:
                competitors_now = {aid for aid in active_ids if bracket_status.get(aid) == "competitor"}
                for aid in active_ids:
                    status = bracket_status.get(aid, "competitor")
                    action_type = per_agent[aid]["action"]["action_type"]
                    if status == "service_staff":
                        service_actions_completed[aid] = int(action_type in _service_allowed_actions() and action_type != "challenge" and per_agent[aid]["resolution"].outcome_label != "failure")
                    target = str(per_agent[aid]["action"].get("reinstatement_challenge_target", "")).strip()
                    if status == "service_staff" and action_type == "challenge" and target not in competitors_now and competitors_now:
                        target = rng.choice(sorted(competitors_now))
                        per_agent[aid]["action"]["reinstatement_challenge_target"] = target
                    if status == "service_staff" and action_type == "challenge" and target in competitors_now:
                        reinstatement_issued[aid] = 1
                        reinstatement_target[aid] = target
                        competitor_action = per_agent[target]["action"]["action_type"]
                        if competitor_action in {"retreat", "deceive"}:
                            outcome = "refused"
                        elif competitor_action == "investigate":
                            outcome = "negotiated"
                        else:
                            outcome = "accepted"
                        reinstatement_outcome[target] = outcome
                        if outcome == "refused":
                            reinstatement_outcome[aid] = "refused"
                        elif outcome == "negotiated":
                            reinstatement_outcome[aid] = "negotiated"
                        else:
                            challenger_res = resolve_action(
                                action_type="investigate",
                                traits=per_agent[aid]["traits"],
                                context=context,
                                challenge=challenge,
                                rng=rng,
                                stress_dc_modifier=0.0,
                                desperation_bonus=False,
                                dnd5e_stats=per_agent[aid].get("dnd5e_stats"),
                            )
                            defender_res = resolve_action(
                                action_type="defend",
                                traits=per_agent[target]["traits"],
                                context=context,
                                challenge=challenge,
                                rng=rng,
                                stress_dc_modifier=0.0,
                                desperation_bonus=False,
                                dnd5e_stats=per_agent[target].get("dnd5e_stats"),
                            )
                            challenger_wins = (challenger_res.outcome_score > defender_res.outcome_score) or (
                                challenger_res.outcome_score == defender_res.outcome_score and challenger_res.total_roll > defender_res.total_roll
                            )
                            reinstatement_outcome[aid] = "won" if challenger_wins else "lost"
                            reinstatement_outcome[target] = "lost" if challenger_wins else "won"
                            if challenger_wins:
                                bracket_status[aid] = "competitor"
                                bracket_status[target] = "service_staff"
                                bracket_transitions[aid] += 1
                                bracket_transitions[target] += 1

            votes = {aid: 0 for aid in active_ids}
            eliminated = ""
            demoted_this_turn: list[str] = []
            if session_type == "group_competitive" and is_week_end:
                competitors = [aid for aid in active_ids if bracket_status.get(aid) == "competitor"]
                voters = [aid for aid in competitors]
                for voter in voters:
                    target = str(per_agent[voter]["action"]["vote_target"])
                    if target in competitors and target != voter and target not in immunity_holders:
                        votes[target] += 1
                # Demotion target prefers lowest weekly points, then vote pressure.
                if competitors:
                    low_points = min(_safe_int(weekly_points.get(a), 0) for a in competitors if a not in immunity_holders) if any(a not in immunity_holders for a in competitors) else 0
                    low_pool = [a for a in competitors if _safe_int(weekly_points.get(a), 0) == low_points and a not in immunity_holders]
                    if low_pool:
                        voted_pool = sorted(low_pool, key=lambda a: votes.get(a, 0), reverse=True)
                        demote_target = voted_pool[0]
                        demoted_this_turn.append(demote_target)
                        if bracket_status.get(demote_target) != "service_staff":
                            bracket_status[demote_target] = "service_staff"
                            bracket_transitions[demote_target] += 1
                            if not reinstatement_outcome.get(demote_target):
                                reinstatement_outcome[demote_target] = "lost"
                # Reinstatement vote for service staff at week end.
                service_staff = [aid for aid in active_ids if bracket_status.get(aid) == "service_staff"]
                if service_staff and competitors:
                    candidate = max(service_staff, key=lambda a: _safe_int(weekly_points.get(a), 0))
                    cand_entry = per_agent.get(candidate)
                    if cand_entry:
                        candidate_case = resolve_action(
                            action_type="support",
                            traits=cand_entry["traits"],
                            context=context,
                            challenge=challenge,
                            rng=rng,
                            stress_dc_modifier=0.0,
                            desperation_bonus=False,
                            dnd5e_stats=cand_entry.get("dnd5e_stats"),
                        )
                        votes_for = 0
                        for voter in competitors:
                            threshold = 12 - min(3, _safe_int(weekly_points.get(candidate), 0) // 3)
                            if _safe_int(candidate_case.total_roll, 0) >= threshold or candidate in alliances.get(voter, set()):
                                votes_for += 1
                        if votes_for >= max(1, len(competitors) // 2 + 1):
                            bracket_status[candidate] = "competitor"
                            bracket_transitions[candidate] += 1
                            reinstatement_outcome[candidate] = "won"
                        else:
                            reinstatement_outcome[candidate] = "lost"

                # Weekly partner reshuffle in points-desc order.
                for aid in active_ids:
                    odd_player[aid] = 0
                    reshuffle_position[aid] = 0
                ranked = sorted(
                    [a for a in active_ids if bracket_status.get(a) == "competitor"],
                    key=lambda a: _safe_int(weekly_points.get(a), 0),
                    reverse=True,
                )
                unpaired = list(ranked)
                new_pair = {aid: "" for aid in active_ids}
                pick_order = 1
                while len(unpaired) >= 2:
                    chooser = unpaired.pop(0)
                    current = pair_id.get(chooser, "")
                    keep_current = (
                        current in unpaired
                        and _relationship_state(relationship_scores.get(_pair_key(chooser, current), 35)) in {"Trusted", "Bonded"}
                        and rng.random() < 0.75
                    )
                    if keep_current:
                        partner = current
                        unpaired.remove(partner)
                    else:
                        partner = unpaired.pop(0)
                    new_pair[chooser] = partner
                    new_pair[partner] = chooser
                    reshuffle_position[chooser] = pick_order
                    reshuffle_position[partner] = pick_order
                    pick_order += 1
                if unpaired:
                    last = unpaired[0]
                    odd_player[last] = 1
                    if bracket_status.get(last) != "service_staff":
                        bracket_status[last] = "service_staff"
                        bracket_transitions[last] += 1
                for aid in active_ids:
                    if new_pair.get(aid):
                        pair_id[aid] = new_pair[aid]
                    elif aid not in new_pair:
                        pair_id[aid] = ""
                immunity_holders.clear()
                for aid in active_ids:
                    weekly_points[aid] = 0

            for aid in active_ids:
                state = states[aid]
                state.rupture_this_turn = False
                state.self_awareness_roll = 0
                state.self_awareness_dc = 0
                state.self_awareness_passed = False
                state.resistance_roll = 0
                state.resistance_dc = 0
                state.resistance_outcome = None
                tags = {"wound_events": list(dm_outcome_tags.get("wound_events", [])), "rest_opportunity": dm_outcome_tags.get("rest_opportunity")}
                if aid in betrayed:
                    tags["wound_events"].append("betrayal")
                if bracket_mode and reinstatement_outcome.get(aid) == "refused":
                    if bracket_status.get(aid) == "competitor":
                        tags["wound_events"].append("public_failure")
                    else:
                        tags["wound_events"].append("goal_blocked")
                if bracket_mode and aid in demoted_this_turn:
                    tags["wound_events"].append("dominant_function_betrayal")
                stress_context = dict(context)
                if day_phase in {"morning_chip_distribution", "morning_challenge"} and per_agent[aid]["action"]["action_type"] in {"investigate", "support"}:
                    stress_context["threat"] = _clamp(_safe_float(stress_context.get("threat"), 0.5) * 0.85, 0.05, 1.0)
                    stress_context["time_pressure"] = _clamp(_safe_float(stress_context.get("time_pressure"), 0.5) * 0.85, 0.05, 1.0)
                update_stress(
                    state=state,
                    outcome_label=per_agent[aid]["resolution"].outcome_label,
                    context=stress_context,
                    dm_tags=tags,
                    turn_index=turn_index,
                )
                baseline_relief = 0.015 if day_phase in {"morning_chip_distribution", "morning_challenge"} else 0.01
                state.stress_level = _clamp(_safe_float(state.stress_level, 0.0) - baseline_relief, 0.0, 1.0)
                if _safe_int(stress_cooldown_turns.get(aid), 0) > 0:
                    state.stress_level = _clamp(_safe_float(state.stress_level, 0.0) - 0.08, 0.0, 1.0)
                if aid in emotional_impact and emotional_impact[aid] > 0:
                    state.stress_level = _clamp(_safe_float(state.stress_level, 0.0) + _safe_float(emotional_impact[aid], 0.0), 0.0, 1.0)
                floor_delta = _social_damage_stress_floor_delta(social_damage_events.get(aid, []), turn_index)
                if floor_delta > 0.0:
                    state.stress_level = _clamp(max(_safe_float(state.stress_level, 0.0), floor_delta), 0.0, 1.0)
                decay_wounds(state)
                determine_zone(state)
                compute_function_access(state)
                aware = False
                resist = None
                evening_shadow_pressure = day_phase == "evening_event" and str(state.zone).lower() in {
                    "pressured",
                    "strained",
                    "reactive",
                    "overwhelmed",
                }
                if zone_crossed_upward(state) or state.shadow_active or state.stress_level > 0.35 or evening_shadow_pressure:
                    aware = check_self_awareness(state=state, traits=per_agent[aid]["traits"], rng=rng)
                    if aware and state.active_shadow_layer:
                        resist = check_resistance(state=state, traits=per_agent[aid]["traits"], rng=rng, shadow_layer=state.active_shadow_layer)
                activate_shadow(state=state, awareness_passed=aware, resistance_outcome=resist)
                if str(state.zone).lower() == "overwhelmed":
                    overwhelmed_streak[aid] = _safe_int(overwhelmed_streak.get(aid), 0) + 1
                    stress_cooldown_turns[aid] = max(_safe_int(stress_cooldown_turns.get(aid), 0), 2)
                else:
                    overwhelmed_streak[aid] = 0
                if overwhelmed_streak[aid] >= 3:
                    exhaustion_levels[aid] = min(5, _safe_int(exhaustion_levels.get(aid), 0) + 1)
                    overwhelmed_streak[aid] = 0
                margin = _safe_int(getattr(per_agent[aid]["resolution"], "total_roll", 0), 0) - _safe_int(
                    getattr(per_agent[aid]["resolution"], "target_number", 0),
                    0,
                )
                if str(challenge.get("challenge_focus", "")) == "physical" and per_agent[aid]["resolution"].outcome_label == "failure" and margin <= -5:
                    exhaustion_levels[aid] = min(5, _safe_int(exhaustion_levels.get(aid), 0) + 1)
                if bool(getattr(per_agent[aid]["resolution"], "is_critical", False)) and _safe_int(exhaustion_levels.get(aid), 0) >= 2:
                    exhaustion_levels[aid] = min(5, _safe_int(exhaustion_levels.get(aid), 0) + 1)

            for aid in active_ids:
                row = _build_row(
                    run_id=run_id,
                    seed=seed,
                    session_id=session_id,
                    turn_index=turn_index,
                    session_type=session_type,
                    designated_leader=designated_leader,
                    aid=aid,
                    scenario_id=scenario_id,
                    active_ids=active_ids,
                    states=states,
                    per_agent=per_agent,
                    challenge=challenge,
                    context=context,
                    majority=majority,
                    coordination_success=coordination_success,
                    aggressors=aggressors,
                    wound_events=bool(dm_outcome_tags.get("wound_events")),
                    dm_scene=dm_scene,
                    dm_outcome=dm_outcome,
                    vote_count=votes.get(aid, 0),
                    branch_progress=branch_progress,
                    total_rows=total_rows,
                    alliances=alliances,
                    bracket_status=bracket_status,
                    bracket_transitions=bracket_transitions,
                    reinstatement_issued=reinstatement_issued,
                    reinstatement_target=reinstatement_target,
                    reinstatement_outcome=reinstatement_outcome,
                    service_actions_completed=service_actions_completed,
                    motivations=motivations,
                    week_index=week_index,
                    day_index=day_index,
                    day_phase=day_phase,
                    pair_id=pair_id,
                    relationship_scores=relationship_scores,
                    suspicion_flags=suspicion_flags,
                    weekly_points=weekly_points,
                    odd_player=odd_player,
                    reshuffle_position=reshuffle_position,
                    exhaustion_levels=exhaustion_levels,
                    has_chip_agents=set(chips_owned.keys()),
                    chip_this_turn=chip_this_turn,
                    alcohol_state=alcohol_state,
                    sleep_quality=sleep_quality,
                    bedtime_hour=bedtime_hour,
                    social_damage_events=social_damage_events,
                    rng=rng,
                )
                writer.writerow(row)
                insert_cols = ",".join(MULTI_AGENT_COLUMNS)
                placeholders = ",".join(["?"] * len(MULTI_AGENT_COLUMNS))
                cur.execute(
                    f"INSERT INTO multi_agent_events ({insert_cols}) VALUES ({placeholders})",
                    tuple(row[c] for c in MULTI_AGENT_COLUMNS),
                )
                total_rows += 1
                if eliminated and aid == eliminated:
                    erow = dict(row)
                    erow["turn_id"] = total_rows + 1
                    erow["action_type"] = "eliminated"
                    erow["reasoning_clause_count"] = 0
                    erow["action_text"] = "[INNER_REASONING][/INNER_REASONING] Eliminated by vote. [POST_REFLECTION][/POST_REFLECTION]"
                    erow["agent_utterance"] = "Eliminated."
                    erow["outcome_label"] = "failure"
                    erow["outcome"] = "failure"
                    erow["outcome_score"] = 0.0
                    writer.writerow(erow)
                    cur.execute(
                        f"INSERT INTO multi_agent_events ({insert_cols}) VALUES ({placeholders})",
                        tuple(erow[c] for c in MULTI_AGENT_COLUMNS),
                    )
                    total_rows += 1
            if eliminated and eliminated in active_ids:
                active_ids.remove(eliminated)
            if day_phase == "evening_event":
                for aid in list(active_ids):
                    mbti = _mbti_type_for_persona(personas.get(aid, {}))
                    bedtime = _choose_bedtime_hour(
                        rng=rng,
                        mbti=mbti,
                        exhaustion_level=_safe_int(exhaustion_levels.get(aid), 0),
                        alcohol_state=str(alcohol_state.get(aid, "sober")),
                        motivation=str(motivations.get(aid, "")),
                    )
                    bedtime_hour[aid] = bedtime
                    if bedtime in {2, 3}:
                        exhaustion_levels[aid] = min(5, _safe_int(exhaustion_levels.get(aid), 0) + 1)
                    quality, reduction, stress_recovery = _sleep_quality_and_recovery(
                        rng=rng,
                        stress_level=_safe_float(states[aid].stress_level, 0.0),
                        bedtime_hour=bedtime,
                        exhaustion_level=_safe_int(exhaustion_levels.get(aid), 0),
                    )
                    sleep_quality[aid] = quality
                    if reduction > 0:
                        exhaustion_levels[aid] = max(0, _safe_int(exhaustion_levels.get(aid), 0) - 1)
                    states[aid].stress_level = _clamp(_safe_float(states[aid].stress_level, 0.0) - _safe_float(stress_recovery, 0.0), 0.0, 1.0)
                # Soft guardrail: avoid pushing toward level 6 by reducing next-turn pressure via recovery mode.
                if any(_safe_int(exhaustion_levels.get(a), 0) >= 5 for a in active_ids):
                    _append_history(history, role="assistant", content="Meridian calls a lighter morning reset to prevent collapse.")
            recent_primary_threads.append(str(challenge.get("primary_thread", "social")))
            if len(recent_primary_threads) > 20:
                recent_primary_threads = recent_primary_threads[-20:]
            for aid in active_ids:
                if _safe_int(relational_shock_turns.get(aid), 0) > 0:
                    relational_shock_turns[aid] = _safe_int(relational_shock_turns.get(aid), 0) - 1
                if _safe_int(stress_cooldown_turns.get(aid), 0) > 0:
                    stress_cooldown_turns[aid] = _safe_int(stress_cooldown_turns.get(aid), 0) - 1
            conn.commit()

    conn.commit()
    conn.close()
    return {
        "run_id": run_id,
        "session_id": session_id,
        "rows": total_rows,
        "num_agents": len(agent_ids),
        "session_type": session_type,
        "scenario_id": scenario_id,
        "designated_leader": designated_leader,
        "csv_path": str(csv_path),
        "db_path": str(db_path),
    }


def _build_row(
    run_id: str,
    seed: int,
    session_id: str,
    turn_index: int,
    session_type: str,
    designated_leader: str | None,
    aid: str,
    scenario_id: str,
    active_ids: list[str],
    states: dict[str, Any],
    per_agent: dict[str, dict[str, Any]],
    challenge: dict[str, Any],
    context: dict[str, Any],
    majority: set[str],
    coordination_success: int,
    aggressors: list[str],
    wound_events: bool,
    dm_scene: str,
    dm_outcome: str,
    vote_count: int,
    branch_progress: float,
    total_rows: int,
    alliances: dict[str, set[str]],
    bracket_status: dict[str, str],
    bracket_transitions: dict[str, int],
    reinstatement_issued: dict[str, int],
    reinstatement_target: dict[str, str],
    reinstatement_outcome: dict[str, str],
    service_actions_completed: dict[str, int],
    motivations: dict[str, str],
    week_index: int,
    day_index: int,
    day_phase: str,
    pair_id: dict[str, str],
    relationship_scores: dict[tuple[str, str], int],
    suspicion_flags: dict[str, int],
    weekly_points: dict[str, int],
    odd_player: dict[str, int],
    reshuffle_position: dict[str, int],
    exhaustion_levels: dict[str, int],
    has_chip_agents: set[str],
    chip_this_turn: dict[str, str],
    alcohol_state: dict[str, str],
    sleep_quality: dict[str, str],
    bedtime_hour: dict[str, int],
    social_damage_events: dict[str, list[dict[str, Any]]],
    rng: random.Random,
) -> dict[str, Any]:
    entry = per_agent[aid]
    action = entry["action"]
    resolution = entry["resolution"]
    bonus_resolution = entry["bonus_resolution"]
    agent = entry["agent"]
    traits = entry["traits"]
    dnd_block = entry["dnd5e_stats"] if isinstance(entry.get("dnd5e_stats"), dict) else {}
    dnd_mods = dnd_block.get("modifiers") if isinstance(dnd_block.get("modifiers"), dict) else {}
    psych = states[aid].to_summary_dict()
    stress_zone = _display_stress_zone(str(psych.get("zone", "")))
    shadow_level = _shadow_level_label(psych)
    reasoning_clause_count = _count_reasoning_clauses(str(action.get("private_reasoning", "")))
    others = [o for o in active_ids if o != aid]
    other_mean = round(sum(states[o].stress_level for o in others) / max(1, len(others)), 4)
    other_shadow = sum(1 for o in others if states[o].shadow_active)
    wound_source = "none"
    if wound_events:
        attackers = [a for a in aggressors if a != aid]
        wound_source = f"agent_{rng.choice(attackers)}" if attackers else "scenario"

    bonus_action = action["bonus_action"]
    bonus_action_type = str(bonus_action.get("action_type", "")) if isinstance(bonus_action, dict) else ""
    bonus_action_text = str(bonus_action.get("description", "")) if isinstance(bonus_action, dict) else ""
    bonus_roll_type = bonus_resolution.roll_type if bonus_resolution else ""
    bonus_d20 = bonus_resolution.d20_roll if bonus_resolution else 0
    bonus_total = bonus_resolution.total_roll if bonus_resolution else 0
    bonus_target = bonus_resolution.target_number if bonus_resolution else 0
    bonus_outcome = bonus_resolution.outcome_label if bonus_resolution else ""
    opposed = entry.get("opposed_result") if isinstance(entry.get("opposed_result"), dict) else {}
    active_damage = _active_social_damage_events(social_damage_events.get(aid, []), turn_index)
    damage_types = sorted({str(ev.get("damage_type", "")) for ev in active_damage if str(ev.get("damage_type", "")).strip()})
    damage_sources = sorted({str(ev.get("source_agent_id", "")) for ev in active_damage if str(ev.get("source_agent_id", "")).strip()})
    partner = pair_id.get(aid, "")
    rel_score = relationship_scores.get(_pair_key(aid, partner), 35) if partner else 35
    rel_state = _relationship_state(rel_score)

    risk_level = round(
        _clamp(
            0.18
            + _safe_float(context.get("threat"), 0.5) * 0.42
            + _safe_float(context.get("time_pressure"), 0.5) * 0.24
            + (resolution.outcome_label == "failure") * 0.12
        ),
        4,
    )
    cooperation_level = round(
        _clamp(
            0.2
            + _safe_float(traits.get("cooperation"), 0.5) * 0.55
            + (action["action_type"] == "support") * 0.12
            - _safe_float(context.get("scarcity"), 0.5) * 0.08
        ),
        4,
    )
    return {
        "run_id": run_id,
        "generation_mode": "agentic_multi",
        "turn_id": total_rows + 1,
        "seed": seed,
        "session_id": session_id,
        "conversation_id": session_id,
        "scene_id": f"scene_{turn_index}",
        "event_id": _new_event_id(),
        "turn_index": turn_index,
        "turn_within_event": 1,
        "agent_id": aid,
        "archetype": str(agent.get("archetype", "")),
        "scenario_id": scenario_id,
        "decision_point": str(challenge.get("id", "")),
        "threat": _safe_float(context.get("threat"), 0.5),
        "time_pressure": _safe_float(context.get("time_pressure"), 0.5),
        "scarcity": _safe_float(context.get("scarcity"), 0.5),
        "bravery": _safe_float(traits.get("bravery"), 0.5),
        "caution": _safe_float(traits.get("caution"), 0.5),
        "cooperation": _safe_float(traits.get("cooperation"), 0.5),
        "curiosity": _safe_float(traits.get("curiosity"), 0.5),
        "discipline": _safe_float(traits.get("discipline"), 0.5),
        "deception": _safe_float(traits.get("deception"), 0.5),
        "action_type": action["action_type"],
        "reasoning_clause_count": reasoning_clause_count,
        "action_text": f"[INNER_REASONING]{action['private_reasoning']}[/INNER_REASONING] {action['action_text']} [POST_REFLECTION][/POST_REFLECTION]",
        "bonus_action_type": bonus_action_type,
        "bonus_action_text": bonus_action_text,
        "movement": action["movement"],
        "object_interaction": action["object_interaction"],
        "dm_narrative": f"[DM_PROMPT]{dm_scene}[/DM_PROMPT] [DM_OUTCOME]{dm_outcome}[/DM_OUTCOME]",
        "agent_utterance": action["action_text"],
        "skill_used": getattr(resolution, "skill_used", ""),
        "roll_type": "opposed" if str(getattr(resolution, "roll_type", "")) == "opposed_check" else "static",
        "d20_roll": resolution.d20_roll,
        "total_roll": resolution.total_roll,
        "target_number": resolution.target_number,
        "damage": resolution.damage,
        "is_critical": int(resolution.is_critical),
        "bonus_roll_type": bonus_roll_type,
        "bonus_d20": bonus_d20,
        "bonus_total": bonus_total,
        "bonus_target": bonus_target,
        "bonus_outcome": bonus_outcome,
        "stat_STR": _safe_int(dnd_block.get("STR"), 10),
        "stat_DEX": _safe_int(dnd_block.get("DEX"), 10),
        "stat_CON": _safe_int(dnd_block.get("CON"), 10),
        "stat_INT": _safe_int(dnd_block.get("INT"), 10),
        "stat_WIS": _safe_int(dnd_block.get("WIS"), 10),
        "stat_CHA": _safe_int(dnd_block.get("CHA"), 10),
        "mod_STR": _safe_int(dnd_mods.get("STR"), 0),
        "mod_DEX": _safe_int(dnd_mods.get("DEX"), 0),
        "mod_CON": _safe_int(dnd_mods.get("CON"), 0),
        "mod_INT": _safe_int(dnd_mods.get("INT"), 0),
        "mod_WIS": _safe_int(dnd_mods.get("WIS"), 0),
        "mod_CHA": _safe_int(dnd_mods.get("CHA"), 0),
        **{k: psych[k] for k in psych},
        "stress_zone": stress_zone,
        "shadow_level": shadow_level,
        "shadow_depth": _shadow_depth_from_layer(psych.get("active_shadow_layer", "")),
        "wound_pressure": round(
            _safe_float(psych.get("total_wound_magnitude"), 0.0) * _safe_float(psych.get("active_wound_count"), 0.0),
            4,
        ),
        "rest_taken": 0,
        "rest_type": "",
        "risk_level": risk_level,
        "cooperation_level": cooperation_level,
        "branch_progress": branch_progress if scenario_id == "scenario_project" else 0.0,
        "rule_violation": int(action["action_type"] == "attack" and str(challenge.get("ruleset", "")) == "social"),
        "outcome_label": resolution.outcome_label,
        "outcome": resolution.outcome_label,
        "outcome_score": _safe_float(getattr(resolution, "outcome_score", None), OUTCOME_SCORE.get(resolution.outcome_label, 0.5)),
        "rule_refs": "",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "session_type": session_type,
        "num_agents": len(active_ids),
        "other_agents": ",".join(others),
        "other_agents_mean_stress": other_mean,
        "other_agents_shadow_active": other_shadow,
        "wound_source": wound_source,
        "agent_agreement": int(action["action_type"] in majority),
        "coordination_success": coordination_success,
        "designated_leader": designated_leader or "",
        "is_leader": int(designated_leader == aid),
        "alliance_partners": ",".join(sorted(alliances[aid].intersection(active_ids))) if session_type == "group_competitive" else "",
        "elimination_votes_received": vote_count if session_type == "group_competitive" else 0,
        "bracket_status": bracket_status.get(aid, "competitor") if session_type == "group_competitive" else "",
        "bracket_transitions": bracket_transitions.get(aid, 0) if session_type == "group_competitive" else 0,
        "reinstatement_challenge_issued": reinstatement_issued.get(aid, 0) if session_type == "group_competitive" else 0,
        "reinstatement_challenge_target": reinstatement_target.get(aid, "") if session_type == "group_competitive" else "",
        "reinstatement_challenge_outcome": reinstatement_outcome.get(aid, "") if session_type == "group_competitive" else "",
        "service_actions_completed": service_actions_completed.get(aid, 0) if session_type == "group_competitive" else 0,
        "motivation": motivations.get(aid, ""),
        "day_index": day_index,
        "week_index": week_index,
        "day_phase": day_phase,
        "opposed_roll_target": str(opposed.get("target_id", "")),
        "opposed_roll_initiator_total": _safe_int(opposed.get("initiator_total"), 0),
        "opposed_roll_target_total": _safe_int(opposed.get("target_total"), 0),
        "opposed_roll_result": str(opposed.get("result", "")),
        "has_chip": int(aid in has_chip_agents),
        "chip_theft_attempted": _safe_int(entry.get("chip_theft_attempted"), 0),
        "chip_theft_success": _safe_int(entry.get("chip_theft_success"), 0),
        "chip_reward_type": str(entry.get("chip_reward_type", "") or chip_this_turn.get(aid, "")),
        "mini_event_fired": _safe_int(entry.get("mini_event_fired"), 0),
        "mini_event_type": str(entry.get("mini_event_type", "")),
        "mini_event_initiator": str(entry.get("mini_event_initiator", "")),
        "mini_event_outcome": str(entry.get("mini_event_outcome", "")),
        "exhaustion_level": _safe_int(exhaustion_levels.get(aid), 0),
        "pair_id": partner,
        "relationship_state": rel_state,
        "relationship_score": _safe_int(rel_score, 35),
        "betrayal_attempted": _safe_int(entry.get("betrayal_attempted"), 0),
        "betrayal_detected": _safe_int(entry.get("betrayal_detected"), 0),
        "trust_disclosed": _safe_int(entry.get("trust_disclosed"), 0),
        "suspicion_flags": _safe_int(suspicion_flags.get(aid), 0),
        "weekly_points": _safe_int(weekly_points.get(aid), 0),
        "is_odd_player": _safe_int(odd_player.get(aid), 0),
        "reshuffle_position": _safe_int(reshuffle_position.get(aid), 0),
        "alcohol_state": str(alcohol_state.get(aid, "sober")),
        "sleep_quality": str(sleep_quality.get(aid, "")),
        "bedtime_hour": _safe_int(bedtime_hour.get(aid), 23),
        "internal_intent": str(action.get("internal_intent", action.get("private_reasoning", ""))),
        "spoken_content": str(action.get("spoken_content", "null")),
        "physical_action": str(action.get("physical_action", "null")),
        "response_regenerations": _safe_int(action.get("response_regenerations"), 0),
        "response_validation_failures": str(action.get("response_validation_failures", "")),
        "social_damage_applied": _safe_int(entry.get("social_damage_applied"), 0),
        "social_damage_active_count": len(active_damage),
        "social_damage_types": ",".join(damage_types),
        "social_damage_sources": ",".join(damage_sources),
        "roll_modifier_confidence_penalty": _safe_int(entry.get("roll_modifier_confidence_penalty"), 0),
    }
