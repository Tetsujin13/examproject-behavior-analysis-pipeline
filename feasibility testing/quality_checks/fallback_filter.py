from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


REASONING_DEFAULT = "I cannot render a stable move under current pressure and default to withdrawal."

SPOKEN_BLOCKLIST = [
    "I pull out of the center, let others overcommit, and return with a narrower ask.",
    "I go quiet, reposition physically, and choose observation over immediate confrontation.",
    "I step out to the side terrace, stop talking for a minute, then re-enter with one short statement.",
    "I step away from the center and keep my posture closed.",
]

SERVICE_STAFF_BLOCKLIST = [
    "I deliver plates to the terrace and tell Rael exactly who changed the vote order story first.",
    "I refill Zara's glass, quietly tell Mira that Davan named two targets at the pantry door, and keep circulating.",
    "I clear the side table, pass Nessa one specific whisper about who is isolating whom, and move before eyes stay on me.",
]

COMPOUND_ACTION_BLOCKLIST = [
    "I mirror concern, offer partial truth, and conceal the move that actually matters.",
    "I present a harmless version of my intent and let the room infer the wrong priority.",
    "I claim I am undecided while quietly signaling commitment to a different alliance path.",
    "I say the room is calmer than it is, then redirect two competitors toward the wrong alliance read.",
    "I understate what I overheard and seed a softer version with someone likely to repeat it upward.",
    "I take one concrete step, ask one direct question, and hold my position.",
    "I keep my voice flat, correct each claim in sequence, and refuse to let framing drift.",
    "I restate the facts, challenge the premise, and force the conversation back onto evidence.",
    "I answer point-by-point, reject the accusation, and ask the room to verify the timeline.",
    "I back one ally in front of the room and offer one concrete action they can count on this turn.",
    "I ask who held control last, then track the one reaction that feels too fast and too defensive.",
    "I ask who was left out of the handoff conversation, then watch who checks their partner before answering.",
    "I ask for a minute-by-minute handoff timeline, then keep my eyes on the first person whose timeline drifts.",
]

FALLBACK_REASON_ORDER = [
    "reasoning_default",
    "spoken_blocklist",
    "compound_action_description",
    "service_staff_blocklist",
    "null_or_none",
]

_TRAILING_THREAD_TAG = re.compile(r"(?:\s*\[[a-z_]+\s+w\d+d\d+\s+t\d+\s+a_\w+\])+\s*$")
_INNER_REASONING_TAG = re.compile(r"\[INNER_REASONING\](.*?)\[/INNER_REASONING\]", re.DOTALL)


def _norm_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"none", "null", "nan"}:
        return ""
    return " ".join(text.split())


def _strip_trailing_thread_tags(text: str) -> str:
    cleaned = _TRAILING_THREAD_TAG.sub("", text).strip()
    return _norm_text(cleaned)


def _extract_reasoning_from_action_text(action_text: str) -> str:
    if not action_text:
        return ""
    m = _INNER_REASONING_TAG.search(action_text)
    if not m:
        return ""
    return _norm_text(m.group(1))


def _pick_first(row: dict[str, Any], keys: list[str]) -> Any:
    for key in keys:
        if key in row:
            return row.get(key)
    return None


def _resolve_reasoning(row: dict[str, Any]) -> str:
    value = _pick_first(
        row,
        [
            "agent_inner_reasoning",
            "internal_intent",
            "private_reasoning",
            "reasoning",
        ],
    )
    resolved = _norm_text(value)
    if resolved:
        return resolved
    return _extract_reasoning_from_action_text(_norm_text(row.get("action_text", "")))


def _resolve_spoken(row: dict[str, Any]) -> str:
    value = _pick_first(
        row,
        [
            "spoken_decision",
            "agent_utterance",
            "spoken_content",
            "action_text",
        ],
    )
    spoken = _norm_text(value)
    spoken = _strip_trailing_thread_tags(spoken)
    return spoken


def _resolve_movement(row: dict[str, Any]) -> str:
    return _norm_text(_pick_first(row, ["movement", "move", "locomotion"]))


def _classify_turn(row: dict[str, Any]) -> tuple[bool, str]:
    reasoning = _resolve_reasoning(row)
    spoken = _resolve_spoken(row)
    movement = _resolve_movement(row)

    if reasoning == REASONING_DEFAULT:
        return True, "reasoning_default"
    if spoken in SPOKEN_BLOCKLIST:
        return True, "spoken_blocklist"
    if spoken in COMPOUND_ACTION_BLOCKLIST:
        return True, "compound_action_description"
    if spoken in SERVICE_STAFF_BLOCKLIST:
        return True, "service_staff_blocklist"
    if (not spoken) and (not movement or movement == "I move to the edge of the room."):
        return True, "null_or_none"
    return False, ""


def apply_fallback_filter(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Classify each turn as fallback or authentic based on detection rules.

    Args:
        turns: list of turn records.

    Returns:
        New list with is_fallback and fallback_reason added per record.
        Original fields are preserved unchanged.
    """
    out: list[dict[str, Any]] = []
    for turn in turns:
        row = dict(turn)
        is_fb, reason = _classify_turn(row)
        row["is_fallback"] = bool(is_fb)
        row["fallback_reason"] = reason if is_fb else ""
        out.append(row)
    return out


def fallback_report(turns: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Produce summary statistics on fallback rate.
    """
    total = len(turns)
    fallback_rows = [t for t in turns if bool(t.get("is_fallback"))]
    fallback_count = len(fallback_rows)

    by_reason: dict[str, int] = {key: 0 for key in FALLBACK_REASON_ORDER}
    by_agent_counts: dict[str, dict[str, int]] = {}
    by_action_counts: dict[str, dict[str, int]] = {}

    for row in turns:
        agent_id = _norm_text(row.get("agent_id", "")) or "unknown"
        action_type = _norm_text(row.get("action_type", "")) or "unknown"
        is_fb = bool(row.get("is_fallback"))
        reason = _norm_text(row.get("fallback_reason", ""))

        by_agent_counts.setdefault(agent_id, {"total": 0, "fallback": 0})
        by_agent_counts[agent_id]["total"] += 1
        by_agent_counts[agent_id]["fallback"] += int(is_fb)

        by_action_counts.setdefault(action_type, {"total": 0, "fallback": 0})
        by_action_counts[action_type]["total"] += 1
        by_action_counts[action_type]["fallback"] += int(is_fb)

        if is_fb and reason:
            by_reason[reason] = by_reason.get(reason, 0) + 1

    by_agent = {
        aid: {
            "fallback_count": counts["fallback"],
            "total": counts["total"],
            "fallback_rate": (counts["fallback"] / counts["total"]) if counts["total"] else 0.0,
        }
        for aid, counts in sorted(by_agent_counts.items())
    }
    by_action = {
        action: {
            "fallback_count": counts["fallback"],
            "total": counts["total"],
            "fallback_rate": (counts["fallback"] / counts["total"]) if counts["total"] else 0.0,
        }
        for action, counts in sorted(by_action_counts.items())
    }

    return {
        "total_turns": total,
        "fallback_count": fallback_count,
        "fallback_rate": (fallback_count / total) if total else 0.0,
        "fallback_by_reason": by_reason,
        "fallback_by_agent": by_agent,
        "fallback_by_action_type": by_action,
    }


def apply_fallback_filter_df(df: pd.DataFrame) -> pd.DataFrame:
    rows = apply_fallback_filter(df.to_dict(orient="records"))
    return pd.DataFrame(rows)


def apply_fallback_filter_csv(
    input_csv: Path | str,
    output_csv: Path | str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = Path(input_csv)
    df = pd.read_csv(path)
    out_df = apply_fallback_filter_df(df)
    report = fallback_report(out_df.to_dict(orient="records"))
    if output_csv is not None:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(output_csv, index=False)
    return out_df, report


def save_fallback_report(report: dict[str, Any], output_json: Path | str) -> None:
    path = Path(output_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

