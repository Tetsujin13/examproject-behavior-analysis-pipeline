from __future__ import annotations

import csv
import json
import re
import textwrap
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Tag extraction helpers
# ---------------------------------------------------------------------------

def _extract_tagged(blob: str, tag: str) -> str:
    pattern = re.compile(rf"\[{tag}\](.*?)\[/{tag}\]", re.DOTALL)
    m = pattern.search(blob or "")
    if not m:
        return ""
    return " ".join(m.group(1).split()).strip()


def _strip_all_tags(blob: str) -> str:
    clean = re.sub(r"\[INNER_REASONING\].*?\[/INNER_REASONING\]", "", blob or "", flags=re.DOTALL)
    clean = re.sub(r"\[POST_REFLECTION\].*?\[/POST_REFLECTION\]", "", clean, flags=re.DOTALL)
    return " ".join(clean.split()).strip()


def _extract_reasoning(action_text: str) -> str:
    return _extract_tagged(action_text, "INNER_REASONING")


def _extract_post_reflection(action_text: str) -> str:
    return _extract_tagged(action_text, "POST_REFLECTION")


def _render_dm_block(block_text: str, kind: str) -> str:
    """
    Render DM prompt/outcome blocks as readable prose.
    If the block is JSON, prefer narrative-style fields over raw object text.
    """
    raw = str(block_text or "").strip()
    if not raw:
        return ""
    try:
        payload = json.loads(raw)
    except Exception:
        return " ".join(raw.split()).strip()

    if not isinstance(payload, dict):
        return " ".join(raw.split()).strip()

    if kind == "prompt":
        primary_keys = ["narration", "scene_setup", "scene", "description"]
        secondary_keys = ["micro_conflict", "closing_question", "question", "forward_detail"]
    else:
        primary_keys = ["narrative", "outcome", "dm_outcome", "description"]
        secondary_keys = ["micro_conflict", "closing_question", "question"]

    parts: list[str] = []
    for key in primary_keys + secondary_keys:
        value = payload.get(key)
        if isinstance(value, str):
            cleaned = " ".join(value.split()).strip()
            if cleaned:
                parts.append(cleaned)

    if parts:
        return " ".join(parts)

    # Fallback if JSON lacks expected narrative keys.
    return " ".join(raw.split()).strip()


def _extract_dm_sections(dm_narrative: str) -> tuple[str, str]:
    blob = dm_narrative or ""
    prompt_m = re.search(r"\[DM_PROMPT\](.*?)\[/DM_PROMPT\]", blob, flags=re.DOTALL)
    outcome_m = re.search(r"\[DM_OUTCOME\](.*?)\[/DM_OUTCOME\]", blob, flags=re.DOTALL)
    if prompt_m or outcome_m:
        return (
            _render_dm_block((prompt_m.group(1) if prompt_m else ""), kind="prompt"),
            _render_dm_block((outcome_m.group(1) if outcome_m else ""), kind="outcome"),
        )
    # Untagged fallback: attempt to parse as prompt-style block.
    return (_render_dm_block(blob, kind="prompt"), "")


def _extract_decision(action_text: str) -> str:
    clean = _strip_all_tags(action_text)
    clean = re.sub(r"```(?:json)?\s*([\s\S]*?)\s*```", r"\1", clean, flags=re.IGNORECASE)
    parsed_action = _extract_action_from_json_blob(clean)
    if parsed_action:
        return parsed_action
    clean = re.sub(r"\{[\s\S]*?\}", " ", clean).strip()
    return _normalize(clean)


def _extract_action_from_json_blob(text: str) -> str:
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return ""
    try:
        payload = json.loads(m.group(0))
    except Exception:
        return ""
    if not isinstance(payload, dict):
        return ""
    action = payload.get("action")
    if isinstance(action, dict):
        desc = _normalize(str(action.get("description", "")))
        if desc:
            return desc
        action_type = _normalize(str(action.get("action_type", "")))
        if action_type:
            return action_type
    if isinstance(action, str):
        return _normalize(action)
    return ""


def _normalize(text: str) -> str:
    return " ".join((text or "").split()).strip()


def _wrap(text: str, width: int = 100) -> str:
    cleaned = _normalize(text)
    if not cleaned:
        return ""
    return textwrap.fill(cleaned, width=width)


# ---------------------------------------------------------------------------
# Zone display helpers
# ---------------------------------------------------------------------------

_ZONE_EMOJI: dict[str, str] = {
    "grounded": "🟢",
    "pressured": "🟡",
    "strained": "🟠",
    "reactive": "🔴",
    "overwhelmed": "⚫",
}

_ZONE_LABEL: dict[str, str] = {
    "grounded": "Grounded",
    "pressured": "Pressured",
    "strained": "Strained",
    "reactive": "Reactive",
    "overwhelmed": "Overwhelmed",
}

_SHADOW_LABEL: dict[str, str] = {
    "opposing_personality": "Opposing Personality",
    "senex_witch": "Senex / Witch",
    "trickster": "Trickster",
    "demon": "Demon",
}


def _psych_state_line(row: dict[str, str]) -> str:
    """
    Build a compact one-line psychological state indicator for the turn header.
    Example:
      State: 🟠 Strained (stress=0.52) | Shadow: Trickster [partial] | Wounds: 2
    """
    stress = row.get("stress_level", "")
    zone = row.get("zone", "")
    shadow_active = str(row.get("shadow_active", "0")) == "1"
    shadow_layer = row.get("active_shadow_layer", "")
    resistance = row.get("resistance_outcome", "")
    wound_count = row.get("active_wound_count", "0")
    rupture = str(row.get("rupture_this_turn", "0")) == "1"
    demon = str(row.get("demon_unlocked", "0")) == "1"
    turns_since_rest = row.get("turns_since_rest", "0")

    zone_display = f"{_ZONE_EMOJI.get(zone, '')} {_ZONE_LABEL.get(zone, zone)}"
    stress_display = f"stress={float(stress):.2f}" if stress else ""

    parts = [f"State: {zone_display} ({stress_display})"]

    if shadow_active and shadow_layer:
        shadow_display = _SHADOW_LABEL.get(shadow_layer, shadow_layer)
        resistance_display = f" [{resistance}]" if resistance else ""
        rupture_display = " ⚡RUPTURE" if rupture else ""
        parts.append(f"Shadow: {shadow_display}{resistance_display}{rupture_display}")
    elif shadow_layer and not shadow_active:
        # Shadow eligible but held back
        shadow_display = _SHADOW_LABEL.get(shadow_layer, shadow_layer)
        parts.append(f"Shadow: {shadow_display} [held]")

    if int(wound_count or 0) > 0:
        parts.append(f"Wounds: {wound_count}")

    if demon:
        parts.append("⚠️ Demon unlocked")

    if int(turns_since_rest or 0) >= 5:
        parts.append(f"No rest: {turns_since_rest} turns")

    return " | ".join(parts)


def _awareness_resistance_line(row: dict[str, str]) -> str:
    """
    Build the awareness/resistance mechanics line if checks occurred.
    """
    awareness_roll = row.get("self_awareness_roll", "0")
    awareness_dc = row.get("self_awareness_dc", "0")
    awareness_passed = str(row.get("self_awareness_passed", "0")) == "1"
    resistance_roll = row.get("resistance_roll", "0")
    resistance_dc = row.get("resistance_dc", "0")
    resistance_outcome = row.get("resistance_outcome", "")

    if not awareness_roll or awareness_roll == "0":
        return ""

    awareness_result = "passed" if awareness_passed else "failed"
    line = f"Self-awareness: d20={awareness_roll} vs DC {awareness_dc} → {awareness_result}"

    if resistance_roll and resistance_roll != "0":
        line += f" | Resistance: d20={resistance_roll} vs DC {resistance_dc} → {resistance_outcome}"

    return line


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_personas(personas_path: Path) -> dict[str, dict[str, Any]]:
    with personas_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return {str(item.get("agent_id", "")): item for item in data if isinstance(item, dict)}


def _to_int(value: str, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _load_rows(raw_csv: Path) -> list[dict[str, str]]:
    with raw_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]
    rows.sort(
        key=lambda r: (
            r.get("session_id", ""),
            _to_int(r.get("turn_index", "0")),
            _to_int(r.get("turn_id", "0")),
        )
    )
    return rows


# ---------------------------------------------------------------------------
# Session header and arc
# ---------------------------------------------------------------------------

def _session_title(
    session_rows: list[dict[str, str]],
    personas: dict[str, dict[str, Any]],
    scenario_title: str,
) -> list[str]:
    first = session_rows[0]
    agent_id = str(first.get("agent_id", ""))
    persona = personas.get(agent_id, {})
    name = persona.get("name", agent_id)
    class_role = persona.get("class_role", str(first.get("archetype", "")))
    drives = ", ".join((persona.get("drives") or [])[:3])
    fears = ", ".join((persona.get("fears") or [])[:3])
    return [
        f"## Session `{first.get('session_id', '')}`",
        f"Scenario: {scenario_title}",
        f"Agent: {name} ({class_role})",
        f"Core drives: {drives}",
        f"Core fears: {fears}",
        "",
    ]


def _session_arc(session_rows: list[dict[str, str]]) -> list[str]:
    outcomes = Counter(row.get("outcome_label", "") for row in session_rows)
    actions = Counter(row.get("action_type", "") for row in session_rows)
    outcome_line = ", ".join(f"{k}: {v}" for k, v in sorted(outcomes.items()) if k)
    action_line = ", ".join(f"{k}: {v}" for k, v in sorted(actions.items()) if k)

    bonus_actions = [r.get("bonus_action_type", "") for r in session_rows if r.get("bonus_action_type", "")]
    bonus_line = ""
    if bonus_actions:
        bonus_counts = Counter(bonus_actions)
        bonus_line = ", ".join(f"{k}: {v}" for k, v in sorted(bonus_counts.items()) if k)

    # Psychological arc summary
    stress_values = [float(r.get("stress_level", 0)) for r in session_rows if r.get("stress_level")]
    zone_counts = Counter(r.get("zone", "") for r in session_rows if r.get("zone"))
    shadow_turns = sum(1 for r in session_rows if str(r.get("shadow_active", "0")) == "1")
    shadow_unconscious = sum(
        1 for r in session_rows
        if str(r.get("shadow_active", "0")) == "1"
        and str(r.get("self_awareness_passed", "0")) == "0"
    )
    shadow_conscious = shadow_turns - shadow_unconscious
    rupture_count = sum(1 for r in session_rows if str(r.get("rupture_this_turn", "0")) == "1")
    rest_count = sum(1 for r in session_rows if str(r.get("rest_taken", "0")) == "1")

    stress_peak = f"{max(stress_values):.2f}" if stress_values else "n/a"
    stress_final = f"{stress_values[-1]:.2f}" if stress_values else "n/a"
    zone_line = ", ".join(f"{_ZONE_LABEL.get(k, k)}: {v}" for k, v in sorted(zone_counts.items()) if k)

    lines = [
        "### Arc Snapshot",
        f"- Actions used: {action_line}",
        f"- Outcomes: {outcome_line}",
    ]
    if bonus_line:
        lines.append(f"- Bonus actions: {bonus_line}")

    lines += [
        f"- Stress trajectory: peak={stress_peak}, final={stress_final}",
        f"- Zone distribution: {zone_line}",
        f"- Shadow expression turns: {shadow_turns} (unconscious drift: {shadow_unconscious}, conscious partial/rupture: {shadow_conscious})",
        f"- Ruptures: {rupture_count}",
        f"- Rests taken: {rest_count}",
        "",
    ]
    return lines


# ---------------------------------------------------------------------------
# Turn narrative
# ---------------------------------------------------------------------------

def _turn_narrative(row: dict[str, str]) -> list[str]:
    action_text_blob = row.get("action_text", "")

    dm_prompt, dm_outcome = _extract_dm_sections(row.get("dm_narrative", ""))
    dm_prompt_wrapped = _wrap(dm_prompt)
    dm_outcome_wrapped = _wrap(dm_outcome)

    reasoning = _extract_reasoning(action_text_blob)
    reasoning_wrapped = _wrap(reasoning)

    decision = _extract_decision(action_text_blob)
    if not decision:
        decision = _extract_decision(row.get("agent_utterance", "")) or _normalize(row.get("agent_utterance", ""))
    decision_wrapped = _wrap(decision)

    post_reflection = _extract_post_reflection(action_text_blob)
    post_reflection_wrapped = _wrap(post_reflection)

    movement = _wrap(row.get("movement", ""))
    object_interaction = _wrap(row.get("object_interaction", ""))
    bonus_action_type = row.get("bonus_action_type", "")
    bonus_action_text = _wrap(row.get("bonus_action_text", ""))
    bonus_outcome = row.get("bonus_outcome", "")

    turn_within_event = row.get("turn_within_event", "")
    event_id = row.get("event_id", "")

    # Psychological state
    psych_line = _psych_state_line(row)
    awareness_line = _awareness_resistance_line(row)

    # Rest this turn
    # rest_taken=1 means a successful uninterrupted rest occurred.
    # rest_type is empty if rest was attempted but interrupted (Constitution
    # check failed) — in that case rest_taken=0 but we can detect the attempt
    # from the JSONL; in the CSV we only have rest_taken and rest_type.
    # We display three possible states:
    #   rest_taken=1, rest_type set    → successful rest
    #   rest_taken=0, rest_type empty  → no rest this turn
    # (Interrupted rest is logged in narratives.jsonl but not in the CSV row,
    # so we cannot distinguish "interrupted" from "not attempted" in the summary.
    # The arc snapshot rest count reflects successful rests only.)
    rest_taken = str(row.get("rest_taken", "0")) == "1"
    rest_type = row.get("rest_type", "")

    lines: list[str] = [
        f"### Turn {_to_int(row.get('turn_index', '0'))}: {row.get('decision_point', '')}",
    ]

    if event_id or turn_within_event:
        lines.append(f"Event: `{event_id}` | Turn within event: {turn_within_event}")

    if psych_line:
        lines.append(psych_line)

    if awareness_line:
        lines.append(awareness_line)

    if rest_taken and rest_type:
        lines.append(f"✦ {rest_type.capitalize()} rest taken this turn (successful)")

    lines += [
        "",
        "DM setup (before action):",
        dm_prompt_wrapped,
        "",
        "Agent inner reasoning (pre-decision):",
        reasoning_wrapped,
        "",
        "Agent response (spoken decision):",
        decision_wrapped,
        "",
    ]

    if movement:
        lines += ["Movement:", movement, ""]

    if bonus_action_type or bonus_action_text:
        bonus_header = f"Bonus action ({bonus_action_type}):" if bonus_action_type else "Bonus action:"
        lines += [bonus_header, bonus_action_text, ""]

    if object_interaction:
        lines += ["Object interaction:", object_interaction, ""]

    lines += [
        "DM outcome (after roll):",
        dm_outcome_wrapped,
        "",
        "Agent inner thoughts (post-decision):",
        post_reflection_wrapped,
        "",
    ]

    # Primary mechanics
    mechanics = (
        f"Decision + mechanics: action={row.get('action_type', '')}, "
        f"outcome={row.get('outcome_label', '')}, roll={row.get('roll_type', '')}, "
        f"d20={row.get('d20_roll', '')}, total={row.get('total_roll', '')}, "
        f"target={row.get('target_number', '')}"
    )
    lines.append(mechanics)

    # Bonus mechanics
    if bonus_outcome:
        bonus_mechanics = (
            f"Bonus action mechanics: action={bonus_action_type}, "
            f"outcome={bonus_outcome}, roll={row.get('bonus_roll_type', '')}, "
            f"d20={row.get('bonus_d20', '')}, total={row.get('bonus_total', '')}, "
            f"target={row.get('bonus_target', '')}"
        )
        lines.append(bonus_mechanics)

    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def write_story_summary(
    raw_csv: Path,
    personas_path: Path,
    output_md: Path,
    scenario_id: str,
    scenario_title: str = "",
) -> dict[str, Any]:
    rows = _load_rows(raw_csv)
    if not rows:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text("# Story Summary\n\nNo narrative rows available.\n", encoding="utf-8")
        output_txt = output_md.with_suffix(".txt")
        output_txt.write_text("Story Summary\n\nNo narrative rows available.\n", encoding="utf-8")
        return {"sessions": 0, "rows": 0, "output": str(output_md), "output_txt": str(output_txt)}

    personas = _load_personas(personas_path)
    title = scenario_title or scenario_id

    by_session: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_session[row.get("session_id", "")].append(row)

    lines: list[str] = [
        "# Story Summary (Complete Dialogue)",
        "",
        f"Scenario ID: `{scenario_id}`",
        f"Scenario title: {title}",
        f"Total turns: {len(rows)}",
        f"Total sessions: {len(by_session)}",
        "",
        "This report is complete text, not abbreviated metadata.",
        "",
    ]

    for session_id in sorted(by_session.keys()):
        session_rows = by_session[session_id]
        lines.extend(_session_title(session_rows, personas, title))
        lines.extend(_session_arc(session_rows))
        lines.append("### Full Turn Transcript")
        lines.append("")
        for row in session_rows:
            lines.extend(_turn_narrative(row))
        lines.append("---")
        lines.append("")

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")

    output_txt = output_md.with_suffix(".txt")
    txt_lines = [line.lstrip("# ").strip() if line.startswith("#") else line for line in lines]
    output_txt.write_text("\n".join(txt_lines), encoding="utf-8")

    return {
        "sessions": len(by_session),
        "rows": len(rows),
        "output": str(output_md),
        "output_txt": str(output_txt),
    }


def write_multi_agent_story_summary(
    multi_csv: Path,
    personas_path: Path,
    output_md: Path,
    scenario_id: str,
    scenario_title: str = "",
) -> dict[str, Any]:
    rows = _load_rows(multi_csv)
    if not rows:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text("# Multi-Agent Story Summary\n\nNo narrative rows available.\n", encoding="utf-8")
        return {"sessions": 0, "rows": 0, "output": str(output_md)}

    personas = _load_personas(personas_path)
    title = scenario_title or scenario_id
    by_session: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_session[row.get("session_id", "")].append(row)

    lines = [
        "# Multi-Agent Story Summary (Complete Dialogue)",
        "",
        f"Scenario ID: `{scenario_id}`",
        f"Scenario title: {title}",
        f"Total rows: {len(rows)}",
        f"Total sessions: {len(by_session)}",
        "",
        "This report is complete text, not abbreviated metadata.",
        "",
    ]
    for session_id in sorted(by_session):
        session_rows = sorted(
            by_session[session_id],
            key=lambda r: (_to_int(r.get("turn_index", "0")), r.get("agent_id", "")),
        )
        lines += _multi_session_title(session_rows, personas, title)
        lines += _multi_session_arc(session_rows)
        lines += ["### Full Turn Transcript", ""]
        by_turn: dict[int, list[dict[str, str]]] = defaultdict(list)
        for row in session_rows:
            by_turn[_to_int(row.get("turn_index", "0"))].append(row)
        for turn in sorted(by_turn):
            lines += _multi_turn_narrative(by_turn[turn], personas)
        lines += ["---", ""]

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")
    return {"sessions": len(by_session), "rows": len(rows), "output": str(output_md)}


def _multi_session_title(
    session_rows: list[dict[str, str]],
    personas: dict[str, dict[str, Any]],
    scenario_title: str,
) -> list[str]:
    first = session_rows[0]
    agent_ids = sorted({str(r.get("agent_id", "")) for r in session_rows if r.get("agent_id")})
    roster_parts: list[str] = []
    for aid in agent_ids:
        persona = personas.get(aid, {})
        name = str(persona.get("name", aid))
        class_role = str(persona.get("class_role", aid))
        roster_parts.append(f"{name} ({class_role})")
    session_type = str(first.get("session_type", ""))
    num_agents = str(first.get("num_agents", ""))
    leader = str(first.get("designated_leader", "")).strip()
    leader_line = f"Designated leader: `{leader}`" if leader else "Designated leader: none"
    return [
        f"## Session `{first.get('session_id', '')}`",
        f"Scenario: {scenario_title}",
        f"Session type: {session_type} | Agents: {num_agents}",
        leader_line,
        f"Roster: {', '.join(roster_parts)}",
        "",
    ]


def _multi_session_arc(session_rows: list[dict[str, str]]) -> list[str]:
    outcomes = Counter(row.get("outcome_label", "") for row in session_rows)
    actions = Counter(row.get("action_type", "") for row in session_rows)
    outcome_line = ", ".join(f"{k}: {v}" for k, v in sorted(outcomes.items()) if k)
    action_line = ", ".join(f"{k}: {v}" for k, v in sorted(actions.items()) if k)

    stress_values = [float(r.get("stress_level", 0)) for r in session_rows if r.get("stress_level")]
    zone_counts = Counter(r.get("zone", "") for r in session_rows if r.get("zone"))
    shadow_turns = sum(1 for r in session_rows if str(r.get("shadow_active", "0")) == "1")
    rupture_count = sum(1 for r in session_rows if str(r.get("rupture_this_turn", "0")) == "1")
    stress_peak = f"{max(stress_values):.2f}" if stress_values else "n/a"
    stress_final = f"{stress_values[-1]:.2f}" if stress_values else "n/a"
    zone_line = ", ".join(f"{_ZONE_LABEL.get(k, k)}: {v}" for k, v in sorted(zone_counts.items()) if k)

    bracket_rows = [r for r in session_rows if str(r.get("bracket_status", "")).strip()]
    bracket_line = ""
    if bracket_rows:
        bracket_counts = Counter(r.get("bracket_status", "") for r in bracket_rows)
        transitions = max((_to_int(r.get("bracket_transitions", "0")) for r in bracket_rows), default=0)
        reinstates = sum(_to_int(r.get("reinstatement_challenge_issued", "0")) for r in bracket_rows)
        bracket_line = (
            f"- Bracket states: {', '.join(f'{k}: {v}' for k, v in sorted(bracket_counts.items()) if k)} | "
            f"max transitions per agent: {transitions} | reinstatement challenges issued: {reinstates}"
        )

    lines = [
        "### Arc Snapshot",
        f"- Actions used: {action_line}",
        f"- Outcomes: {outcome_line}",
        f"- Stress trajectory: peak={stress_peak}, final={stress_final}",
        f"- Zone distribution: {zone_line}",
        f"- Shadow expression turns: {shadow_turns}",
        f"- Ruptures: {rupture_count}",
    ]
    if bracket_line:
        lines.append(bracket_line)
    lines.append("")
    return lines


def _multi_turn_narrative(turn_rows: list[dict[str, str]], personas: dict[str, dict[str, Any]]) -> list[str]:
    rows_sorted = sorted(turn_rows, key=lambda r: r.get("agent_id", ""))
    sample = rows_sorted[0]
    turn_index = _to_int(sample.get("turn_index", "0"))
    decision_point = sample.get("decision_point", "")
    dm_prompt, dm_outcome = _extract_dm_sections(sample.get("dm_narrative", ""))
    lines: list[str] = [f"### Turn {turn_index}: {decision_point}", ""]
    lines += [
        "DM setup (before actions):",
        _wrap(dm_prompt),
        "",
    ]

    for row in rows_sorted:
        aid = str(row.get("agent_id", ""))
        persona = personas.get(aid, {})
        name = str(persona.get("name", aid))
        lines += [f"#### {name} (`{aid}`)"]
        psych_line = _psych_state_line(row)
        if psych_line:
            lines.append(psych_line)
        if str(row.get("bracket_status", "")).strip():
            bracket = row.get("bracket_status", "")
            transitions = row.get("bracket_transitions", "0")
            reinstatement = row.get("reinstatement_challenge_outcome", "")
            bracket_line = f"Bracket: {bracket} | Transitions: {transitions}"
            if reinstatement:
                bracket_line += f" | Reinstatement: {reinstatement}"
            lines.append(bracket_line)
        reasoning = _wrap(_extract_reasoning(row.get("action_text", "")))
        decision = _extract_decision(row.get("action_text", ""))
        if not decision:
            decision = _extract_decision(row.get("agent_utterance", "")) or _normalize(row.get("agent_utterance", ""))
        decision_wrapped = _wrap(decision)
        reflection = _wrap(_extract_post_reflection(row.get("action_text", "")))
        lines += [
            "",
            "Agent inner reasoning (pre-decision):",
            reasoning,
            "",
            "Agent response (spoken decision):",
            decision_wrapped,
            "",
        ]
        if _normalize(str(row.get("movement", ""))):
            lines += ["Movement:", _wrap(str(row.get("movement", ""))), ""]
        if _normalize(str(row.get("object_interaction", ""))):
            lines += ["Object interaction:", _wrap(str(row.get("object_interaction", ""))), ""]
        lines += [
            "Agent inner thoughts (post-decision):",
            reflection,
            "",
            (
                f"Decision + mechanics: action={row.get('action_type','')}, "
                f"outcome={row.get('outcome_label','')}, roll={row.get('roll_type','')}, "
                f"d20={row.get('d20_roll','')}, total={row.get('total_roll','')}, target={row.get('target_number','')}"
            ),
            "",
        ]

    lines += [
        "DM outcome (after actions):",
        _wrap(dm_outcome),
        "",
    ]
    return lines
